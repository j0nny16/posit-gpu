// probe.cl: whether a way to multiply bytes is right, and how fast the arithmetic of the device is at best. The host
// defines PROBE: 0 for the bytes, with dot.cl in front, 1 for floats, 2 for doubles. Each is a program of its own, since a
// device may lack one of them
#pragma OPENCL FP_CONTRACT ON

// eight chains of dependent operations per item, unrolled by hand because not every compiler does it
#define EIGHT(F) F(s0) F(s1) F(s2) F(s3) F(s4) F(s5) F(s6) F(s7)
#define RATE(name, type, result, first, next) \
	kernel void name(global result* restrict r, int rounds, result a, result b) { \
		const int i = get_global_id(0); \
		const type y = (type)a, z = (type)b; \
		type s0 = first(0), s1 = first(1), s2 = first(2), s3 = first(3), s4 = first(4), s5 = first(5), s6 = first(6), s7 = first(7); \
		for (int n = 0; n < rounds; ++n) { EIGHT(next) EIGHT(next) } \
		r[i] = (result)(s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7); \
	}

#define NEXT_FMA(s) s = s * y + z;                  // compilers fuse it where that is fast
#if PROBE == 0
kernel void dots(global const uint* restrict x, global const uint* restrict y, global const int* restrict s, global int* restrict r) {
	const int i = get_global_id(0);
	r[i] = DOT4(x[i], y[i], s[i]);
}
#define FIRST_INT(k) (i * 8 + k)
#define NEXT_DOT(s) s = DOT4((uint)s, (uint)y, s);
RATE(rate, int, int, FIRST_INT, NEXT_DOT)
#elif PROBE == 1
#define FIRST_FLOAT(k) (float)((i & 1023) + k)
RATE(rate, float, float, FIRST_FLOAT, NEXT_FMA)
#else
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#define FIRST_DOUBLE(k) (double)((i & 1023) + k)
RATE(rate, double, float, FIRST_DOUBLE, NEXT_FMA)
#endif
