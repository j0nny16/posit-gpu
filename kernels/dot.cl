// dot.cl: s plus the sum of four products of signed bytes. DOT says how, and the host sets it only after a small program
// with it has compiled on the device and computed the right results, see probe.hpp:
//   1  the functions that Khronos defines, for devices with cl_khr_integer_dot_product
//   2  the instruction of AMD's RDNA3 and RDNA4, by the name that AMD's compiler gives it
//   3  that of RDNA2, CDNA and late Vega
//   4  that of NVIDIA since Pascal, in the language of its assembler: OpenCL has no name for it there
//   0  plain C, everywhere
#if DOT == 1
#define DOT4(x, y, s) ((s) + dot_4x8packed_ss_int(x, y))
#elif DOT == 2
#define DOT4(x, y, s) __builtin_amdgcn_sudot4(1, (int)(x), 1, (int)(y), s, 0)
#elif DOT == 3
#define DOT4(x, y, s) __builtin_amdgcn_sdot4((int)(x), (int)(y), s, 0)
#elif DOT == 4
static int DOT4(uint x, uint y, int s) {
	int r;
	__asm__("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(x), "r"(y), "r"(s));
	return r;
}
#else
static int DOT4(uint x, uint y, int s) {
	const char4 a = as_char4(x), b = as_char4(y);
	return s + (a.s0 * b.s0 + a.s1 * b.s1 + a.s2 * b.s2 + a.s3 * b.s3);
}
#endif
