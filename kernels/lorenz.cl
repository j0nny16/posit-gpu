// lorenz.cl: many independent trajectories of the Lorenz system in posits, every operation rounded like the operators
// of the library. No division, so no NaR can appear.
//
// A trajectory stays unpacked while it is integrated: only the rounding of the posit is done after every operation, not
// its encoding. There are two ways. FLOATS 1, up to 16 bits: every value is a float, and s being a float next to the exact
// result, (s + M) - M rounds it to the posit, where M is an even number between 2^23 and 2^24 of the last places that a
// posit has at the size of s. The product takes one fma, so it is rounded once. A sum is rounded twice, which never matters:
// this was tried for all pairs of posit<8, 0..2>, posit<16, 1> and posit<16, 2>. FLOATS 0: integers, for up to 32 bits.
//
// Zero, and results so far from 1 that the posit has no bit after the point, need more care. The quick operations do not
// branch for them, they only note the longest regime they met; a step that met too long a one is computed again.
//
// The host puts posit.cl in front and defines FLOATS
#pragma OPENCL FP_CONTRACT OFF
#define FRACTION (N - 3 - ES)                 // bits after the point near 1; every step away from 1 in the regime takes one

#if FLOATS
typedef float number;

static number unpack(uint c) {
	const uint x = magnitude(c);
	if (x == 0) return 0.0f;
	uint m;
	const int scale = decode(x, &m);
	return as_float((((c >> (N - 1)) & 1u) << 31) | ((uint)(127 + scale) << 23) | ((m & 0x7fffffffu) >> 8));
}
// a float to the encoding that is nearest
static uint pack(number v) {
	const uint b = as_uint(v);
	return v == 0.0f ? 0u : encode((b >> 31) != 0, 0x80000000u | (b << 8), (int)((b >> 23) & 255u) - 127);
}
// M for a result of the size of s. With 2^E <= |s| < 2^(E + 1), the regime takes floor(|E + 1/2| / 2^ES) bits from the
// fraction. That quotient is computed where the exponent of a float is, and what is left of it becomes the fraction of M
#define FAR (FRACTION << 23)
static float grid(float s, int* far) {
	const uint e = as_uint(s) & 0x7f800000u;
	const int taken = abs((int)(e - 0x3f400000u) >> ES);
	*far = max(*far, taken);
	return as_float(e + (uint)taken + ((23u - FRACTION) << 23));
}
static number quick_add(number x, number y, int* far) {
	const float s = x + y, M = grid(s, far);
	return (s + M) - M;
}
static number quick_mul(number x, number y, int* far) {
	const float M = grid(x * y, far);
	return fma(x, y, M) - M;
}
// sums and products that are far from 1 are exact floats
static number add(number x, number y) {
	int far = 0;
	const number r = quick_add(x, y, &far);
	return far < FAR ? r : unpack(pack(x + y));
}
static number mul(number x, number y) {
	int far = 0;
	const number r = quick_mul(x, y, &far);
	return far < FAR ? r : unpack(pack(x * y));
}
static number negated(number x) { return -x; }

#else
// (-1)^negative m 2^(s - 31), the top bit of m set, or m = 0 and s = NOTHING. "negative" is 0 or 1
typedef struct { uint m; int s; uint negative; } number;
#define NOTHING (-4096)
#define FAR FRACTION
#if N - ES > 30
#error "a significand must leave four bits of its word free"
#endif

static number unpack(uint c) {
	number r;
	const uint x = magnitude(c);
	r.m = 0; r.s = NOTHING; r.negative = 0;
	if (x != 0) { r.s = decode(x, &r.m); r.negative = (c >> (N - 1)) & 1u; }
	return r;
}
static uint pack(number v) { return v.m == 0 ? 0u : encode(v.negative != 0, v.m, v.s); }

// v with the bits rounded away that the posit has no room for; the lowest bit of v.m stands for everything below
static number fitted(number v, int* far) {
	const int k = v.s >> ES, taken = k ^ (k >> 31), drop = 31 - FRACTION + taken;
	*far = max(*far, taken);
	const uint last = 1u << (drop & 31), t = v.m + ((last >> 1) - 1u) + ((v.m >> (drop & 31)) & 1u);
	const bool carry = t < v.m;
	v.m = carry ? 0x80000000u : t & (0u - last);
	v.s += carry ? 1 : 0;
	return v;
}
static number product(number x, number y) {
#if N <= 16
	const uint high = (x.m >> 16) * (y.m >> 16), low = 0;
#else
	const uint high = mul_hi(x.m, y.m), low = x.m * y.m;
#endif
	const uint two = high >> 31;                                              // whether the product of the significands is 2 or more
	number r;
	r.m = (high << (1u - two)) | (uint)(low != 0);
	r.s = x.s + y.s + (int)two;
	r.negative = x.negative ^ y.negative;
	return r;
}
static number sum(number x, number y) {
	const bool swap = y.s > x.s || (y.s == x.s && y.m > x.m);
	const uint am = swap ? y.m : x.m, bm = (swap ? x.m : y.m) >> 1;
	const int as = swap ? y.s : x.s, d = abs(x.s - y.s);
	// the smaller one moves down by d places; what falls off leaves a one in the lowest place
	const uint moved = d < 31 ? (bm >> d) | (uint)(((bm << (31 - d)) << 1) != 0) : (uint)(bm != 0);
	const uint total = (am >> 1) + (x.negative == y.negative ? moved : 0u - moved);
	const int z = clz(total);
	number r;
	r.m = total << (z & 31);
	r.s = total == 0 ? NOTHING : as + 1 - z;
	r.negative = swap ? y.negative : x.negative;
	return r;
}
static number quick_add(number x, number y, int* far) { return fitted(sum(x, y), far); }
static number quick_mul(number x, number y, int* far) { return fitted(product(x, y), far); }
static number careful(number v) {
	int far = 0;
	const number r = fitted(v, &far);
	return far < FAR ? r : unpack(pack(v));
}
static number add(number x, number y) { return careful(sum(x, y)); }
static number mul(number x, number y) { return careful(product(x, y)); }
static number negated(number x) { x.negative ^= 1u; return x; }
#endif

// A step of bench/lorenz/lorenz.hpp in the project, operation by operation, from x, y, z to nx, ny, nz
#define RATES(ADD, MUL, k, X, Y, Z) \
	const number k##x = MUL(a, ADD(Y, negated(X))), k##y = ADD(MUL(X, ADD(one, negated(Z))), negated(MUL(b, Y))), k##z = ADD(MUL(X, Y), negated(MUL(c, Z)));
#define MOVED(ADD, MUL, p, w, k) const number p##x = ADD(x, MUL(w, k##x)), p##y = ADD(y, MUL(w, k##y)), p##z = ADD(z, MUL(w, k##z));
#define STEP(ADD, MUL, nx, ny, nz) { \
	RATES(ADD, MUL, k1, x, y, z)       MOVED(ADD, MUL, p1, h2, k1) \
	RATES(ADD, MUL, k2, p1x, p1y, p1z) MOVED(ADD, MUL, p2, h2, k2) \
	RATES(ADD, MUL, k3, p2x, p2y, p2z) MOVED(ADD, MUL, p3, h, k3) \
	RATES(ADD, MUL, k4, p3x, p3y, p3z) \
	nx = ADD(x, MUL(h6, ADD(ADD(k1x, k4x), MUL(two, ADD(k2x, k3x))))); \
	ny = ADD(y, MUL(h6, ADD(ADD(k1y, k4y), MUL(two, ADD(k2y, k3y))))); \
	nz = ADD(z, MUL(h6, ADD(ADD(k1z, k4z), MUL(two, ADD(k2z, k3z))))); }
#define QUICK_ADD(x, y) quick_add(x, y, &far)
#define QUICK_MUL(x, y) quick_mul(x, y, &far)

// the constants of the system: a, b, c, 1, 2, h, h / 2, h / 6
kernel void trajectories(global CODE* restrict xs, global CODE* restrict ys, global CODE* restrict zs, int count, int steps,
                         uint a_, uint b_, uint c_, uint one_, uint two_, uint h_, uint h2_, uint h6_) {
	const int i = get_global_id(0);
	if (i >= count) return;
	const number a = unpack(a_), b = unpack(b_), c = unpack(c_), one = unpack(one_), two = unpack(two_), h = unpack(h_), h2 = unpack(h2_), h6 = unpack(h6_);
	number x = unpack(xs[i]), y = unpack(ys[i]), z = unpack(zs[i]);
	for (int n = 0; n < steps; ++n) {
		number u, v, w;
		int far = 0;
		STEP(QUICK_ADD, QUICK_MUL, u, v, w)
		if (far >= FAR) STEP(add, mul, u, v, w)
		x = u; y = v; z = w;
	}
	xs[i] = (CODE)pack(x);
	ys[i] = (CODE)pack(y);
	zs[i] = (CODE)pack(z);
}

// one operation for many pairs, for the checks: 0 adds, 1 multiplies; 2 and 3 the same with the quick ones where they may be used
kernel void operation(global const CODE* restrict x, global const CODE* restrict y, global CODE* restrict r, int which) {
	const int i = get_global_id(0);
	const number p = unpack(x[i]), q = unpack(y[i]);
	int far = 0;
	number t = (which & 1) == 0 ? quick_add(p, q, &far) : quick_mul(p, q, &far);
	if (which < 2 || far >= FAR) t = (which & 1) == 0 ? add(p, q) : mul(p, q);
	r[i] = (CODE)pack(t);
}
