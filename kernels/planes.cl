// planes.cl: products of posit matrices in integer arithmetic, every entry rounded once
//
// A posit x of a row is written as x = u (X + r): u is a power of two that belongs to the row, X an integer of
// 7 DIGITS bits and |r| <= 1/2 what is cut off, nearly always 0. X is a number of DIGITS digits to the base 128,
// from -64 to 63 (the first one up to 64), so that a digit, and the sum of two, is a signed byte. Likewise the
// columns of the other matrix. Sums of products of bytes are what a graphics device is good at: four products per
// instruction. Karatsuba's formula
//     d1 e2 + d2 e1 = (d1 + d2) (e1 + e2) - d1 e1 - d2 e2
// gets every entry from one such sum per digit and per pair of digits: a "plane". The planes are added with their
// weights in 64-bit parts, exactly. What the r contribute, and the pairs of low digits that get no plane, is bounded:
// a sum of products is at most the sum of one factor times the largest of the other, and at most the product of the
// lengths (Cauchy, Schwarz). An entry that rounds the same way at both ends of the interval is correct. The others go
// to a list, for the kernel "settle".
//
// The host puts posit.cl and dot.cl in front and defines
//   DIGITS, PLANES, PARTS, FIRST_DIGITS, SECOND_DIGITS, WEIGHTS   the splitting, see plane_definitions() in matmul.hpp
//   FIXED_TOP                     where the units are fixed, the scale of the largest values
//   LANES, ROWS, WIDTH            a group of LANES items computes ROWS x (LANES WIDTH) entries
//   QUADS, AHEAD                  groups of four products per step; whether the next step is loaded before this one is computed
//   ROW_SPACE                     constant or global, where the rows are read from: in constant memory every compiler knows that
//                                 the items of a group can share what they read
//   BLOCKS                        1 reads with Intel's subgroup functions (LANES 16, ROWS 16)
//   SIMD                          an attribute of the kernels, or nothing
#define COLUMNS (LANES * WIDTH)
#define BITS (7 * DIGITS)
#define NAR_IN_LINE (1 << 30)         // set in CUT when a line holds a NaR
#define SPARSE 32                     // large values that a panel can list, where DIGITS is 1

// What the bound needs to know of a line, see INFO in posit.cl. Whole numbers, rounded up, in units that keep a sum of
// 131071 terms below 2^30:
//   CUT     the sum of |r|, in units of 1 / 8192
//   SPREAD  the sum of r^2, in the same units
//   WHOLE   the sum of X^2, in units of 2^(2 BITS - 2) / 2048
//   TAIL    the sum of the squares of the digits from number TAIL_FROM on: only where some pairs have no plane

constant int first_digit[PLANES] = { FIRST_DIGITS };
constant int second_digit[PLANES] = { SECOND_DIGITS };
constant long weight[PLANES * PARTS] = { WEIGHTS };

#if DIGITS <= 4
typedef int fixed_t;
#else
typedef long fixed_t;
#endif

// an encoding as a multiple of the unit 2^(top + 2 - BITS), for a value below 2^(top + 1): rounded, |r| <= 1/2.
// Adds |r| to cut and r^2 to spread
static fixed_t to_fixed(uint c, int top, float* cut, float* spread, bool* nar) {
	const uint x = magnitude(c);
	if (x == 0) return 0;
	if (x == 0x80000000u) { *nar = true; return 0; }
	uint m;
	const int shift = 31 - decode(x, &m) + top + 2 - BITS;
	if (shift > 63) { *cut += 0x1p-30f; *spread += 0x1p-60f; return 0; }
	fixed_t r;
#if DIGITS > 4
	if (shift <= 0) r = (long)((ulong)m << -shift);
	else
#endif
	{
		const ulong wide = (ulong)m << 1, doubled = wide >> shift;                 // twice the quotient, rounded down
		r = (fixed_t)((doubled + 1u) >> 1);
		const float rest = (float)((long)wide - (long)((ulong)r << (shift + 1))) * as_float((uint)(126 - shift) << 23);
		*cut += fabs(rest);
		*spread += rest * rest;
	}
	return (int)(c << (32 - N)) < 0 ? -r : r;
}

// the digits of x, the most significant one first; digit p goes to byte t of word p
static void split(fixed_t x, int t, uint* words) {
	ALL for (int p = DIGITS - 1; p > 0; --p) {
		const int d = (int)((x + 64) & 127) - 64;
		words[p] |= (uint)(d & 255) << (8 * t);
		x = (x - d) >> 7;
	}
	words[0] |= (uint)((int)x & 255) << (8 * t);
}

static int scale_of(uint largest) {
#ifdef FIXED_TOP
	return FIXED_TOP;
#else
	uint m;
	return largest == 0 ? 0 : decode(largest, &m);
#endif
}

// The digits, in the order in which the products need them: four consecutive k in the bytes of a word, then the lines
// of a panel, then k, then the panels, then the planes. An item does one word of every plane. A group takes a square of
// PACK lines and as many words: that suits the caches however the matrix lies in memory, and the items add up what they
// find out about a line before they touch the global sums
#define PACK 16
kernel __attribute__((reqd_work_group_size(PACK, PACK, 1))) void pack(global const CODE* restrict x, int rows, int lines, int K, int line_step, int step, volatile global int* restrict info, int base,
                 global int4* restrict list, global uint* restrict out, int quads, int plane_size, local int4* restrict found) {
	const int line = get_global_id(0), q = get_global_id(1), mine = get_local_id(1) * PACK + get_local_id(0);
	int4 facts = 0;                                                                // CUT, SPREAD, WHOLE, TAIL
	const int panel = rows ? line / ROWS : line / COLUMNS, height = rows ? ROWS : COLUMNS, place = line - panel * height;
	uint words[DIGITS];
	ALL for (int p = 0; p < DIGITS; ++p) words[p] = 0;
	volatile global int* const known = info + base + line * INFO;
	bool nar = false;
	if (line < lines && q < quads) {
		const int highest = scale_of((uint)known[TOP]);
		float parts = 0.0f, part_squares = 0.0f, squares = 0.0f;
		ALL for (int t = 0; t < 4; ++t) {
			const int k = 4 * q + t;
			if (k >= K) continue;
			fixed_t v = to_fixed(x[(size_t)line * line_step + (size_t)k * step], highest, &parts, &part_squares, &nar);
#if DIGITS == 1
			// a value beyond a signed byte is stored as 0 and listed: (place in the panel, k, value)
			if (v < -127 || v > 127) {
				const int at = atomic_inc(info + base + panel * height * INFO + LISTED);
				if (at < SPARSE) list[panel * SPARSE + at] = (int4)(place, k, v, 0);
				v = 0;
			}
#endif
			squares += (float)v * (float)v;
			split(v, t, words);
		}
#if DIGITS > 1
		if (squares != 0.0f) facts.s2 = (int)(squares * (2048.0f / ((float)(1ul << (BITS - 1)) * (float)(1ul << (BITS - 1))))) + 2;
		if (parts != 0.0f) { facts.s0 = (int)(parts * 8192.0f) + 2; facts.s1 = (int)(part_squares * 8192.0f) + 2; }
#endif
#if PARTS > 1
		int digits = 0;
		ALL for (int p = TAIL_FROM - 1; p < DIGITS; ++p) { const int4 d = convert_int4(as_char4(words[p])); digits += d.s0 * d.s0 + d.s1 * d.s1 + d.s2 * d.s2 + d.s3 * d.s3; }
		facts.s3 = digits;
#endif
	}
	if (nar) atomic_or(known + CUT, NAR_IN_LINE);
	// the lines go on to a multiple of PACK. With fewer lines in a panel there can be a panel that is none, behind the last
	// one: its place belongs to the next plane
	if (q < quads && panel * height < lines) {
		out += (size_t)(panel * quads + q) * height + place;
		ALL for (int plane = 0; plane < PLANES; ++plane) {
			const int p = first_digit[plane], s = second_digit[plane];
			out[(size_t)plane * plane_size] = p == s ? words[p] : as_uint(as_char4(words[p]) + as_char4(words[s]));
		}
	}
#if DIGITS > 1
	found[mine] = facts;
	barrier(CLK_LOCAL_MEM_FENCE);
	if (mine < PACK && line < lines) {
		int4 all = found[mine];
		for (int n = 1; n < PACK; ++n) all += found[mine + n * PACK];
		if (all.s0 != 0) { atomic_add(known + CUT, all.s0); atomic_add(known + SPREAD, all.s1); }
		if (all.s2 != 0) atomic_add(known + WHOLE, all.s2);
		if (all.s3 != 0) atomic_add(known + TAIL, all.s3);
	}
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// the products

SIMD kernel __attribute__((reqd_work_group_size(LANES, 1, 1)))
void multiply(ROW_SPACE const uint* restrict a, global const uint* restrict b, int a_plane, int b_plane, int quads, int first_panel, int panels
#if DIGITS == 1
              , volatile global int* restrict info, int a_info, int b_info, global const int4* restrict a_list, global const int4* restrict b_list,
              int rows, int columns, global CODE* restrict out, global int2* restrict open_list) {
#else
              , global int* restrict raw, int splits, int split_quads) {
#endif
	const int plane = get_group_id(2), j = get_group_id(0), lane = get_local_id(0);
#if DIGITS == 1
	const int i = first_panel + (int)get_group_id(1);
#else
	// "splits" groups share a sum, each has "split_quads" words of it
	const int part = (int)get_group_id(1) % splits, panel = (int)get_group_id(1) / splits, i = first_panel + panel;
	const int all_quads = quads;
#endif
	ROW_SPACE const uint* x = a + (size_t)plane * a_plane + (size_t)(i * quads) * ROWS;
	global const uint* y = b + (size_t)plane * b_plane + (size_t)(j * quads) * COLUMNS;
#if DIGITS > 1
	x += (size_t)(part * split_quads) * ROWS;
	y += (size_t)(part * split_quads) * COLUMNS;
	quads = min(split_quads, all_quads - part * split_quads);
#endif
	int s[ROWS][WIDTH];
	ALL for (int r = 0; r < ROWS; ++r) ALL for (int c = 0; c < WIDTH; ++c) s[r][c] = 0;
#if BLOCKS
	// Intel: an item owns every sixteenth column, one block read serves all, and the rows come in one register
	#define PLACE(c) ((c) * LANES + lane)
	#define ROW_WORDS uint
	#define READ(u, v) \
		ALL for (int t = 0; t < QUADS; ++t) { u[t] = intel_sub_group_block_read(x + t * ROWS); \
			ALL for (int c = 0; c < WIDTH; ++c) v[t][c] = intel_sub_group_block_read(y + (t * WIDTH + c) * LANES); }
	#define ROW(u, t, r) sub_group_broadcast(u[t], r)
#else
	// elsewhere: an item owns adjacent columns, and the words of the rows are the same for the whole group
	#define PLACE(c) (lane * WIDTH + (c))
	#define READ(u, v) \
		ALL for (int t = 0; t < QUADS; ++t) { ALL for (int r = 0; r < ROWS; ++r) u[t][r] = x[t * ROWS + r]; \
			ALL for (int c = 0; c < WIDTH; ++c) v[t][c] = y[t * COLUMNS + PLACE(c)]; }
	#define ROW(u, t, r) u[t][r]
#endif
#if BLOCKS
	uint u[QUADS];
#else
	uint u[QUADS][ROWS];
#endif
	uint v[QUADS][WIDTH];
#if AHEAD
	READ(u, v)
#endif
	for (int q = 0; q < quads; q += QUADS) {
#if AHEAD
		// the next words are on their way while these are multiplied; behind the last panel there is room for a step
#if BLOCKS
		uint u2[QUADS];
#else
		uint u2[QUADS][ROWS];
#endif
		uint v2[QUADS][WIDTH];
		x += QUADS * ROWS;
		y += QUADS * COLUMNS;
		READ(u2, v2)
#else
		READ(u, v)
		x += QUADS * ROWS;
		y += QUADS * COLUMNS;
#endif
		ALL for (int t = 0; t < QUADS; ++t) ALL for (int r = 0; r < ROWS; ++r) {
			const uint four = ROW(u, t, r);
			ALL for (int c = 0; c < WIDTH; ++c) s[r][c] = DOT4(v[t][c], four, s[r][c]);
		}
#if AHEAD
		ALL for (int t = 0; t < QUADS; ++t) {
#if BLOCKS
			u[t] = u2[t];
#else
			ALL for (int r = 0; r < ROWS; ++r) u[t][r] = u2[t][r];
#endif
			ALL for (int c = 0; c < WIDTH; ++c) v[t][c] = v2[t][c];
		}
#endif
	}
#if DIGITS == 1
	// the large values, which the bytes do not hold: S = (X + large x) (Y + large y)
	const int all_x = info[a_info + i * ROWS * INFO + LISTED], all_y = info[b_info + j * COLUMNS * INFO + LISTED], large_x = min(all_x, SPARSE), large_y = min(all_y, SPARSE);
	if (lane == 0 && (all_x > SPARSE || all_y > SPARSE)) atomic_inc(info + FULL);
	// Mesa's compiler for processors loads the entry behind the last one, too, and what it points to. So there is room for
	// one more in the lists, and no k points beyond the line
	#define WITHIN_LINE(k) min((uint)(k), (uint)quads * 4 - 1)
	for (int n = 0; n < large_x; ++n) {
		const int4 e = a_list[i * SPARSE + n];
		const uint k = WITHIN_LINE(e.s1);
		ALL for (int c = 0; c < WIDTH; ++c) {
			const uint four = b[(size_t)(j * quads + (k >> 2)) * COLUMNS + PLACE(c)];
			int z = as_int(four << (24 - 8 * (k & 3))) >> 24;
			for (int m = 0; m < large_y; ++m) {
				const int4 f = b_list[j * SPARSE + m];
				if (f.s1 == e.s1 && f.s0 == PLACE(c)) z = f.s2;
			}
			ALL for (int r = 0; r < ROWS; ++r) if (r == e.s0) s[r][c] += e.s2 * z;
		}
	}
	for (int m = 0; m < large_y; ++m) {
		const int4 f = b_list[j * SPARSE + m];
		const uint k = WITHIN_LINE(f.s1);
		ALL for (int r = 0; r < ROWS; ++r) {
			const uint four = a[(size_t)(i * quads + (k >> 2)) * ROWS + r];
			const int d = (as_int(four << (24 - 8 * (k & 3))) >> 24) * f.s2;
			ALL for (int c = 0; c < WIDTH; ++c) if (f.s0 == PLACE(c)) s[r][c] += d;
		}
	}
	ALL for (int c = 0; c < WIDTH; ++c) {
		const int column = j * COLUMNS + PLACE(c);
		if (column >= columns) continue;
		const int column_cut = info[b_info + column * INFO + CUT];
		ALL for (int r = 0; r < ROWS; ++r) {
			const int row = i * ROWS + r;
			if (row >= rows) continue;
			out[(size_t)row * columns + column] = (CODE)encode_int(s[r][c], 2 * FIXED_TOP + 4 - 2 * BITS);
			if ((column_cut | info[a_info + row * INFO + CUT]) != 0) open_list[atomic_inc(info + OPEN)] = (int2)(row, column);       // a NaR
		}
	}
#else
	raw += ((((size_t)plane * panels + panel) * splits + part) * get_num_groups(0) + j) * (ROWS * COLUMNS);
	ALL for (int r = 0; r < ROWS; ++r)
#if BLOCKS
		ALL for (int c = 0; c < WIDTH; ++c) intel_sub_group_block_write((global uint*)raw + (r * WIDTH + c) * LANES, as_uint(s[r][c]));
#else
		ALL for (int c = 0; c < WIDTH; ++c) raw[r * COLUMNS + PLACE(c)] = s[r][c];
#endif
#endif
}

#if DIGITS > 1
// the largest |X| of a line, and a bound for the sum of the r of one line times the X of another
static float largest_of(uint top) { uint m = 0; if (top != 0) decode(top, &m); return (float)m * ((float)(1ul << (BITS - 1)) * 0x1p-32f); }
static float bound(int cut, int spread, uint top, int whole) {
	return min((float)(cut & (NAR_IN_LINE - 1)) * largest_of(top) / 8192.0f, sqrt((float)spread * whole) * ((float)(1ul << (BITS - 1)) / 4096.0f));       // 4096^2 = 8192 * 2048
}

// adds the planes of an entry and rounds
kernel void finish(global const int* restrict raw, int splits, int first_panel, int panels, int b_panels, int rows, int columns, volatile global int* restrict info, int a_info, int b_info,
                   global CODE* restrict out, global int2* restrict open_list) {
	const int column = get_global_id(0), place = get_global_id(1), row = first_panel * ROWS + place;
	if (row >= rows || column >= columns) return;
	const int i = place / ROWS, j = column / COLUMNS;
	raw += (((size_t)i * splits * b_panels + j) * ROWS + (place - i * ROWS)) * COLUMNS + (column - j * COLUMNS);
	const size_t part_size = (size_t)b_panels * (ROWS * COLUMNS), plane_size = (size_t)panels * splits * part_size;
	long sum[PARTS];
	ALL for (int part = 0; part < PARTS; ++part) sum[part] = 0;
	ALL for (int plane = 0; plane < PLANES; ++plane) {
		int s = 0;
		for (int part = 0; part < splits; ++part) s += raw[plane * plane_size + part * part_size];
		ALL for (int part = 0; part < PARTS; ++part) sum[part] += s * weight[plane * PARTS + part];
	}
	volatile global int *const a = info + a_info + row * INFO, *const b = info + b_info + column * INFO;
	const uint a_top = (uint)a[TOP], b_top = (uint)b[TOP];
	const int a_cut = a[CUT], b_cut = b[CUT];
	const int unit = scale_of(a_top) + scale_of(b_top) + 4 - 2 * BITS;
	const bool nar = ((a_cut | b_cut) & NAR_IN_LINE) != 0;
	// |sum of X r' + r Y + r r'|, in floats whose errors the factor covers; |r| <= 1/2 in the last term
	float error = 0.0f;
	if ((a_cut | b_cut) != 0)
		error = 1.001f * (bound(a_cut, a[SPREAD], b_top, b[WHOLE]) + bound(b_cut, b[SPREAD], a_top, a[WHOLE])
		                  + (float)min(a_cut & (NAR_IN_LINE - 1), b_cut & (NAR_IN_LINE - 1)) / 16384.0f) + 1.0f;
	uint low, high;
#if PARTS == 1
	const long wrong = (long)error;
	low = high = encode_long(sum[0] - wrong, unit);
	if (wrong != 0) high = encode_long(sum[0] + wrong, unit);
#else
	// three parts, 28 bits apart, and the pairs of digits that have no plane
	ulong lo = (ulong)sum[0], l = (ulong)sum[1] << 28;
	long hi = sum[0] >> 63;
	lo += l; hi += (sum[1] >> 36) + (lo < l);
	l = (ulong)sum[2] << 56;
	lo += l; hi += (sum[2] >> 8) + (lo < l);
	const ulong wrong = (ulong)(error + 1.001f * sqrt((float)a[TAIL] * b[TAIL]) * TAIL_WEIGHT);
	low = high = encode_wide(hi - (lo < wrong), lo - wrong, unit);
	const ulong up = lo + wrong;
	if (wrong != 0) high = encode_wide(hi + (up < wrong), up, unit);
#endif
	out[(size_t)row * columns + column] = (CODE)low;
	if (low != high || nar) open_list[atomic_inc(info + OPEN)] = (int2)(row, column);
}
#endif
