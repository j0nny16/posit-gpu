// posit.cl: posits and integers, for all kernels. The host defines N, ES and CODE, the type of an encoding in memory
#if defined(__OPENCL_C_VERSION__) && __OPENCL_C_VERSION__ >= 200
#define ALL __attribute__((opencl_unroll_hint(64)))          // unroll the loop that follows completely
#else
#define ALL
#endif
#define MASK (0xffffffffu >> (32 - N))
#define MAXPOS (0x7fffffffu >> (32 - N))
#define MAX_SCALE ((N - 2) << ES)
#define NAR (1u << (N - 1))

// The magnitude of an encoding, its sign bit at the top; NaR is 0x80000000. Not with abs(): some compilers take for
// granted that its result is less than that
static uint magnitude(uint c) {
	const uint y = c << (32 - N), minus = 0u - (y >> 31);
	return (y ^ minus) - minus;
}

// the scale of a magnitude that is neither zero nor NaR, and its significand with the hidden bit at the top
static int decode(uint x, uint* significand) {
	const uint y = x << 1;
	const bool ones = (int)y < 0;
	const int run = clz(ones ? ~y : y);
	const uint rest = (y << run) << 1;
	const int k = ones ? run - 1 : -run;
	*significand = 0x80000000u | ((rest << ES) >> 1);
#if ES == 0
	return k;
#else
	return k * (1 << ES) + (int)(rest >> (32 - ES));
#endif
}

// the encoding of m 2^(scale - 31): the highest bit of m is set, the lowest one stands for everything below
static uint encode(bool negative, uint m, int scale) {
	uint r;
	if (scale >= MAX_SCALE) r = MAXPOS;
	else if (scale < -MAX_SCALE) r = 1;
	else {
		const int k = scale >> ES;
		const int length = (k >= 0) ? k + 2 : 1 - k;                 // of the regime, 2 to N - 1
		const uint regime = (k >= 0) ? (1u << length) - 2u : 1u;
		const uint fraction = m << 1;
#if ES == 0
		const uint body = fraction;
#else
		const uint body = ((uint)scale << (32 - ES)) | (fraction >> ES) | (uint)((fraction & ((1u << ES) - 1u)) != 0);
#endif
		const int q = N - 1 - length;
		const uint rest = body << q;
		r = (regime << q) | ((body >> 1) >> (31 - q));
		r += (uint)(rest > 0x80000000u || (rest == 0x80000000u && (r & 1u) != 0));
	}
	return (negative ? 0u - r : r) & MASK;
}

// the encoding of s 2^unit
static uint encode_int(int s, int unit) {
	const uint u = abs(s);
	const int z = clz(u);
	return s == 0 ? 0u : encode(s < 0, u << z, 31 - z + unit);
}
static uint encode_long(long s, int unit) {
	const ulong u = abs(s);
	const int z = (int)clz(u);
	const ulong v = u << z;
	return s == 0 ? 0u : encode(s < 0, (uint)(v >> 32) | (uint)((uint)v != 0), 63 - z + unit);
}
// for hi 2^64 + lo
static uint encode_wide(long hi, ulong lo, int unit) {
	const bool negative = hi < 0;
	if (negative) { lo = 0ul - lo; hi = ~hi + (lo == 0); }
	if (hi == 0) {
		const int z = (int)clz(lo);
		const ulong v = lo << z;
		return lo == 0 ? 0u : encode(negative, (uint)(v >> 32) | (uint)((uint)v != 0), 63 - z + unit);
	}
	const int z = (int)clz((ulong)hi);
	const ulong v = z == 0 ? (ulong)hi : ((ulong)hi << z) | (lo >> (64 - z));
	return encode(negative, (uint)(v >> 32) | (uint)(((uint)v | (uint)((lo << z) != 0)) != 0), 127 - z + unit);
}

// ---------------------------------------------------------------------------------------------------------------
// Lines are the rows of one matrix or the columns of the other. Element k of line n is x[n line_step + k step].
//
// What the kernels find out about the lines is in one buffer, "info", so that one command clears it: HEADER words for the
// whole product, then INFO words for every line, those of the rows from word a_info on, those of the columns from b_info
#define HEADER 8
#define OPEN 0                                 // how many entries are in the list of those to compute anew
#define FULL 1                                 // how many groups met a list of large values that was full
#define INFO 8
#define TOP 0                                  // the largest magnitude of the line, NaR apart
#define CUT 1                                  // the others: see planes.cl and doubles.cl
#define SPREAD 2
#define WHOLE 3
#define TAIL 4
#define LISTED 5                               // in the first line of a panel: large values in its list

// An item looks at one element in "parts". The first index of an item runs in the direction in which the matrix is contiguous:
// along the lines if they are "whole"
kernel void largest(global const CODE* restrict x, int whole, int lines, int K, int line_step, int step, int parts, volatile global int* restrict info, int base) {
	const int line = get_global_id(whole ? 1 : 0), part = get_global_id(whole ? 0 : 1);
	if (line >= lines) return;
	uint m = 0;
	for (int k = part; k < K; k += parts) {
		const uint y = magnitude(x[(size_t)line * line_step + (size_t)k * step]);
		m = max(m, y == 0x80000000u ? 0u : y);
	}
	if (m != 0) atomic_max(info + base + line * INFO + TOP, (int)m);
}

// ---------------------------------------------------------------------------------------------------------------
// The exact sums of the entries that a bound leaves open, one group for each. As in the library a zero makes the product
// zero whatever the other factor is, and otherwise a NaR makes the entry NaR.
//
// Every product goes, in pieces of 16 bits, into sums of 32 bits, which hold those of 32768 products. Only the total is
// carried through and rounded. Every item has LIMBS sums of its own and one more that counts NaRs. With 16 bits a sum of
// integers in the units of the lines would do for nearly all, but it is no faster

#if N <= 16
#define POINT 30                               // the products are 16 x 16 bits
#define LIMBS (MAX_SCALE / 4 + 5)
#else
#define POINT 62
#define LIMBS (MAX_SCALE / 4 + 7)
#endif
#define LOWEST (2 * MAX_SCALE + POINT)         // the place of 2^0 in the sums

// the columns of b as rows, so that a group reads its factors in one piece
kernel void transpose(global const CODE* restrict b, int K, int columns, int line_step, int step, global CODE* restrict out) {
	const int column = get_global_id(0), k = get_global_id(1);
	if (column < columns) out[(size_t)column * K + k] = b[(size_t)column * line_step + (size_t)k * step];
}

kernel void settle(global const CODE* restrict a, int a_line, int a_step, global const CODE* restrict b, int b_line, int b_step, int K, int columns, global const int* restrict info, global const int2* restrict list, int first,
                   global CODE* restrict out, volatile local int* restrict sum, local uint* restrict digit) {
	const int number = first + (int)get_group_id(0), lane = get_local_id(0), lanes = get_local_size(0);
	if (number >= info[OPEN]) return;          // the host may run more groups than there are entries
	const int2 entry = list[number];
	const int row = entry.s0, column = entry.s1;
	a += (size_t)row * a_line;
	b += (size_t)column * b_line;
	out += (size_t)row * columns + column;
	for (int l = 0; l <= LIMBS; ++l) sum[l * lanes + lane] = 0;
	barrier(CLK_LOCAL_MEM_FENCE);
	for (int k = lane; k < K; k += lanes) {
		const uint x = a[(size_t)k * a_step], y = b[(size_t)k * b_step];
		if (x == 0 || y == 0) continue;
		const uint mx = magnitude(x), my = magnitude(y);
		if (mx == 0x80000000u || my == 0x80000000u) { atomic_inc(&sum[LIMBS * lanes + lane]); continue; }
		uint p, q;
		const int at = decode(mx, &p) + decode(my, &q) - POINT + LOWEST, shift = at & 15;
		const int minus = ((x ^ y) & NAR) != 0 ? -1 : 0;                                    // (v ^ minus) - minus = -v
		volatile local int* s = sum + (at >> 4) * lanes + lane;
		// an atomic operation needs no answer, so the item does not wait for the local memory
#define PUT(piece, value) atomic_add(s + (piece) * lanes, ((int)(value) ^ minus) - minus)
#if N <= 16
		const uint product = (p >> 16) * (q >> 16), low = product << shift;
		PUT(0, low & 0xffffu); PUT(1, low >> 16); PUT(2, (product >> 16) >> (16 - shift));
#else
		const uint product = p * q, top = mul_hi(p, q), low = product << shift, middle = (top << shift) | ((product >> 1) >> (31 - shift));
		PUT(0, low & 0xffffu); PUT(1, low >> 16); PUT(2, middle & 0xffffu); PUT(3, middle >> 16); PUT(4, (top >> 16) >> (16 - shift));
#endif
	}
	barrier(CLK_LOCAL_MEM_FENCE);
	// the totals of the limbs: 64 bits in two halves
	for (int l = lane; l <= LIMBS; l += lanes) {
		long t = 0;
		for (int n = 0; n < lanes; ++n) t += sum[l * lanes + n];
		digit[2 * l] = (uint)t;
		digit[2 * l + 1] = (uint)(t >> 32);
	}
	barrier(CLK_LOCAL_MEM_FENCE);
	if (lane == 0) {
		long carry = 0;
		for (int l = 0; l < LIMBS; ++l) {
			carry += (long)(((ulong)digit[2 * l + 1] << 32) | digit[2 * l]);
			digit[2 * l] = (uint)carry & 0xffffu;
			carry >>= 16;
		}
		const bool negative = carry < 0;
		ulong window = 0, leading = 0;             // the last four digits, and those at the highest digit that is not zero
		int place = -1;
		bool below = false, sticky = false;        // whether there is more below them
		uint c = 1;
		for (int l = 0; l < LIMBS; ++l) {
			uint d = digit[2 * l];
			if (negative) { c += d ^ 0xffffu; d = c & 0xffffu; c >>= 16; }
			sticky = sticky || (window & 0xffffu) != 0;
			window = (window >> 16) | ((ulong)d << 48);
			if (d != 0) { place = l; leading = window; below = sticky; }
		}
		uint r = 0;
		if (place >= 0) {
			const int z = (int)clz(leading);
			const ulong m = leading << z;
			r = encode(negative, (uint)(m >> 32) | (uint)((uint)m != 0 || below), place * 16 + 15 - z - LOWEST);
		}
		*out = (CODE)((digit[2 * LIMBS] | digit[2 * LIMBS + 1]) != 0 ? NAR : r);
	}
}
