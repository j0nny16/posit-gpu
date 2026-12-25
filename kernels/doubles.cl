// doubles.cl: products of posit matrices in double arithmetic, every entry rounded once
//
// Every value of a posit of up to 32 bits is a double. A sum of K products is off by at most about K 2^-53 times the sum
// of their magnitudes, whether products are rounded before they are added or not: the compiler may fuse the two. The sum of
// the magnitudes is at most the length of the row times the length of the column (Cauchy, Schwarz). An entry that rounds
// the same way at both ends of this interval is correct. The others, and those that met a NaR, go to a list, for the
// kernel "settle".
//
// The host puts posit.cl in front and defines LANES, ROWS, WIDTH, QUADS (products per step), AHEAD, ROW_SPACE and SIMD, as
// for planes.cl
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT ON
#define COLUMNS (LANES * WIDTH)
#define LENGTH_UNIT 8192.0f

static double to_double(uint c) {
	const uint x = magnitude(c);
	if (x == 0) return 0.0;
	if (x == 0x80000000u) return as_double(0x7ff8000000000000ul);
	uint m;
	const int scale = decode(x, &m);
	return as_double(((ulong)((c >> (N - 1)) & 1u) << 63) | ((ulong)(1023 + scale) << 52) | ((ulong)(m & 0x7fffffffu) << 21));
}
// the double must be finite
static uint from_double(double v) {
	const ulong bits = as_ulong(v);
	const ulong fraction = bits & 0xffffffffffffful;
	const int scale = (int)((bits >> 52) & 0x7fful) - 1023;
	return v == 0.0 ? 0u : encode((bits >> 63) != 0, 0x80000000u | (uint)(fraction >> 21) | (uint)((fraction & 0x1ffffful) != 0), scale);
}

// The values in the order in which the products need them: the lines of a panel, then k, then the panels. An item does
// eight k of a line, and adds their squares, in units of the largest scale, to WHOLE, the squared length of the line
kernel void pack_doubles(global const CODE* restrict x, int rows, int lines, int K, int line_step, int step, volatile global int* restrict info, int base,
                         global double* restrict out, int padded) {
	const int line = get_global_id(0), first = (int)get_global_id(1) * 8;
	const int panel = rows ? line / ROWS : line / COLUMNS, height = rows ? ROWS : COLUMNS;
	out += (size_t)(panel * padded) * height + (line - panel * height);
	uint m;
	const uint top = line < lines ? (uint)info[base + line * INFO + TOP] : 0u;
	const int highest = top != 0 ? decode(top, &m) : 0;
	const double unit = as_double((ulong)(1023 - highest) << 52);
	float squares = 0.0f;
	for (int k = first; k < first + 8; ++k) {
		const double v = line < lines && k < K ? to_double(x[(size_t)line * line_step + (size_t)k * step]) : 0.0;
		const float f = (float)(v * unit);
		if (f == f) squares += f * f;
		out[(size_t)k * height] = v;
	}
	if (squares != 0.0f) atomic_add(info + base + line * INFO + WHOLE, (int)(squares * LENGTH_UNIT) + 2);
}

SIMD kernel __attribute__((reqd_work_group_size(LANES, 1, 1)))
void multiply_doubles(ROW_SPACE const double* restrict a, global const double* restrict b, int padded, int first_panel, volatile global int* restrict info, int a_info, int b_info,
                      int rows, int columns, int K, global CODE* restrict out, global int2* restrict open_list) {
	const int i = first_panel + (int)get_group_id(1), j = get_group_id(0), lane = get_local_id(0);
	ROW_SPACE const double* x = a + (size_t)(i * padded) * ROWS;
	global const double* y = b + (size_t)(j * padded) * COLUMNS + lane * WIDTH;
	double s[ROWS][WIDTH];
	ALL for (int r = 0; r < ROWS; ++r) ALL for (int c = 0; c < WIDTH; ++c) s[r][c] = 0.0;
	#define READ(u, v) \
		ALL for (int t = 0; t < QUADS; ++t) { ALL for (int r = 0; r < ROWS; ++r) u[t][r] = x[t * ROWS + r]; \
			ALL for (int c = 0; c < WIDTH; ++c) v[t][c] = y[t * COLUMNS + c]; }
	double u[QUADS][ROWS], v[QUADS][WIDTH];
#if AHEAD
	READ(u, v)
#endif
	for (int k = 0; k < padded; k += QUADS) {
#if AHEAD
		double u2[QUADS][ROWS], v2[QUADS][WIDTH];
		x += QUADS * ROWS;
		y += QUADS * COLUMNS;
		READ(u2, v2)
#else
		READ(u, v)
		x += QUADS * ROWS;
		y += QUADS * COLUMNS;
#endif
		ALL for (int t = 0; t < QUADS; ++t) ALL for (int r = 0; r < ROWS; ++r) ALL for (int c = 0; c < WIDTH; ++c) s[r][c] = v[t][c] * u[t][r] + s[r][c];
#if AHEAD
		ALL for (int t = 0; t < QUADS; ++t) {
			ALL for (int r = 0; r < ROWS; ++r) u[t][r] = u2[t][r];
			ALL for (int c = 0; c < WIDTH; ++c) v[t][c] = v2[t][c];
		}
#endif
	}
	// (K + 8) 2^-53 for the products, their sums and the bound itself; the lengths are in units of 2^(2 top) / LENGTH_UNIT
	const double unit = ((double)K + 8.0) * 1.0001 * 0x1p-53 / LENGTH_UNIT;
	ALL for (int c = 0; c < WIDTH; ++c) {
		const int column = j * COLUMNS + lane * WIDTH + c;
		if (column >= columns) continue;
		uint m;
		const uint b_top = (uint)info[b_info + column * INFO + TOP];
		const int b_scale = b_top == 0 ? 0 : decode(b_top, &m);
		const double b_squares = (uint)info[b_info + column * INFO + WHOLE];
		ALL for (int r = 0; r < ROWS; ++r) {
			const int row = i * ROWS + r;
			if (row >= rows) continue;
			const uint a_top = (uint)info[a_info + row * INFO + TOP];
			const int a_scale = a_top == 0 ? 0 : decode(a_top, &m);
			const double bound = unit * sqrt(b_squares * (uint)info[a_info + row * INFO + WHOLE]) * as_double((ulong)(1023 + a_scale + b_scale) << 52);
			const bool known = fabs(s[r][c]) < 0x1p900;                    // not a NaR
			const uint low = known ? from_double(s[r][c] - bound) : 0u, high = known ? from_double(s[r][c] + bound) : 0u;
			out[(size_t)row * columns + column] = (CODE)low;
			if (low != high || !known) open_list[atomic_inc(info + OPEN)] = (int2)(row, column);
		}
	}
}
