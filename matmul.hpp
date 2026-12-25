#pragma once
// matmul.hpp: products of posit matrices on an OpenCL device, every entry the exact sum rounded once
//
// Two engines compute the entries with a bound for their error: "planes" in integers (kernels/planes.cl) and "doubles"
// where the device has them (kernels/doubles.cl). What the bound does not decide is computed anew, exactly, by the kernel
// "settle". So the results have the bits of sw::universal::posit_batch::matmul, whatever the operands.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <universal/number/posit/batch.hpp>
#include "common/cl.hpp"
#include "kernels.hpp"
#include "settings.hpp"

namespace posit_cl {

using namespace sw::universal;

constexpr int no_top = 1000;                     // the units of the lines follow their largest values

// how the values of a configuration are split: digits to the base 128, and the largest sum of the places of two digits whose product counts
struct Splitting { int digits, limit; };
template<unsigned nbits, unsigned es>
constexpr Splitting splitting() {
	if constexpr (nbits <= 8 && es == 0) return { 1, 2 };
	else if constexpr (nbits <= 8) return { 2, 4 };
	else if constexpr (nbits <= 16) return { 3, 6 };
	else return { 6, 8 };
}
// one digit more, for products whose sums are much smaller than their terms: there the bound leaves too many entries open
template<unsigned nbits, unsigned es>
constexpr Splitting finer_splitting() {
	if constexpr (nbits <= 8 && es != 0) return { 3, 6 };
	else if constexpr (nbits > 8 && nbits <= 16) return { 4, 8 };
	else return { 0, 0 };
}
constexpr int planes_of(Splitting s) {
	int n = s.digits;
	for (int p = 1; p <= s.digits; ++p) for (int q = p + 1; q <= s.digits; ++q) n += p + q <= s.limit;
	return n;
}

inline std::string define(const std::string& name, const std::string& value) { return "#define " + name + " " + value + "\n"; }
inline std::string define(const std::string& name, int value) { return define(name, std::to_string(value)); }

inline std::string configuration_definitions(unsigned nbits, unsigned es) {
	return define("N", int(nbits)) + define("ES", int(es)) + define("CODE", nbits <= 8 ? "uchar" : nbits <= 16 ? "ushort" : "uint");
}
inline std::string shape_definitions(const Settings& set, const Shape& s) {
	std::string t = define("LANES", s.lanes) + define("ROWS", s.rows) + define("WIDTH", s.width) + define("QUADS", s.quads) + define("AHEAD", s.ahead) + define("BLOCKS", s.blocks) + define("ROW_SPACE", s.constants ? "constant" : "global");
	if (s.blocks) t += "#pragma OPENCL EXTENSION cl_intel_subgroups : enable\n";
	if (set.subgroups_of_16 && s.lanes == 16) return t + define("SIMD", "__attribute__((intel_reqd_sub_group_size(16)))");
	return t + define("SIMD", "");
}
// the planes: those of single digits first, then the pairs, with the weights that Karatsuba's formula gives them
inline std::string plane_definitions(Splitting split, int fixed_top, int dot) {
	const int n = split.digits, parts = n <= 3 ? 1 : 3;
	struct Plane { int p, q; std::vector<long long> w; };
	std::vector<Plane> planes;
	const auto add = [&](Plane& plane, int exponent, int sign) {          // sign 128^exponent; a part has four places
		const int part = parts == 1 ? 0 : exponent / 4;
		plane.w[std::size_t(part)] += sign * (1ll << (7 * (exponent - 4 * part)));
	};
	long long tail = 0;                                                   // the weights of the sums p + q without planes
	for (int p = 1; p <= n; ++p) {
		Plane plane{ p, p, std::vector<long long>(std::size_t(parts)) };
		add(plane, 2 * (n - p), 1);
		for (int q = 1; q <= n; ++q) {
			if (q == p) continue;
			if (p + q <= split.limit) add(plane, 2 * n - p - q, -1);
		}
		planes.push_back(plane);
	}
	for (int p = 1; p <= n; ++p) for (int q = p + 1; q <= n; ++q) {
		if (p + q > split.limit) continue;
		Plane plane{ p, q, std::vector<long long>(std::size_t(parts)) };
		add(plane, 2 * n - p - q, 1);
		planes.push_back(plane);
	}
	for (int sum = split.limit + 1; sum < 2 * n; ++sum) tail += 1ll << (7 * (2 * n - sum));
	std::string first, second, weights;
	for (const Plane& x : planes) {
		first += std::to_string(x.p - 1) + ", ";
		second += std::to_string(x.q - 1) + ", ";
		for (long long w : x.w) weights += std::to_string(w) + "L, ";
	}
	return define("DIGITS", n) + define("PLANES", int(planes.size())) + define("PARTS", parts) + define("FIRST_DIGITS", first) + define("SECOND_DIGITS", second)
		+ define("WEIGHTS", weights) + define("TAIL_FROM", split.limit + 1 - n) + define("TAIL_WEIGHT", std::to_string(tail) + ".0f") + define("DOT", dot) + (fixed_top != no_top ? define("FIXED_TOP", "(" + std::to_string(fixed_top) + ")") : "");
}

// The lines of a matrix on the device: number k of line n is x[n line_step + k step]. Lines are the rows of the first
// factor and the columns of the second one, so swapping the steps transposes
struct View {
	cl_mem x;
	std::size_t line_step, step;
	template<class Array> View(const Array& a, std::size_t line, std::size_t k) : x(a.get()), line_step(line), step(k) {}
};

// What a product that is computed again and again with similar matrices learned from the last time
struct Outlook {
	std::size_t expected = 64, open = 0;         // entries to compute anew before their number is known, and how many it were
	bool finer = false;                          // with one digit more
};

template<unsigned nbits, unsigned es>
class Matmul {
public:
	using Posit = posit<nbits, es>;
	static_assert(sizeof(Posit) * 8u == nbits, "a posit fills its bytes");
	static constexpr std::size_t largest_K = nbits <= 16 ? 131071 : 65536;       // beyond that the sums of 32 bits could overflow

	static constexpr bool has_finer = finer_splitting<nbits, es>().digits != 0;

	Matmul(const cl::Device& d, const Settings& s, Engine e = Engine::planes)
		: device(d), set(s), engine(e), info(d), raw(d), list_a(d), list_b(d), open_list(d), digits_a(d), digits_b(d), doubles_a(d), doubles_b(d), columns_b(d) {
		if (e == Engine::doubles) plans.push_back(std::make_unique<Plan>(d, s));
		else plans.push_back(std::make_unique<Plan>(d, s, splitting<nbits, es>(), nbits == 8 && es == 0 ? -1 : no_top));
	}

	// out = a b for matrices stored row by row without gaps: a is rows x K, b K x columns. 0 < K <= largest_K
	// by_stages: whether to wait after every stage for its time, if the clock of the device is of no use
	void operator()(std::size_t rows, std::size_t columns, std::size_t K, const cl::Shared<Posit>& a, const cl::Shared<Posit>& b, const cl::Shared<Posit>& out, Times* times = nullptr, bool by_stages = false, Outlook* own = nullptr) {
		(*this)(rows, columns, K, View(a, K, 1), View(b, 1, columns), out.get(), times, by_stages, own);
	}
	// The same for lines that lie anywhere: out(i, j) = sum over k of line i of a times line j of b, stored row by row.
	// With an outlook of its own, a product that leaves many entries open is computed with a digit more from the next time on
	void operator()(std::size_t rows, std::size_t columns, std::size_t K, const View& a, const View& b, cl_mem out, Times* times = nullptr, bool by_stages = false, Outlook* own = nullptr) {
		if (rows == 0 || columns == 0) return;
		if (K == 0 || K > largest_K) cl::fail("too many products per entry, or none");
		for (int s = 0; s < stages; ++s) { events[s].clear(); laps[s] = 0; }
		waits = by_stages && !device.events;
		if (waits) lap();
		outlook = own ? own : &common;
		if (outlook->finer && !finer) finer = std::make_unique<Plan>(device, set, finer_splitting<nbits, es>(), no_top);
		Plan* plan = outlook->finer ? finer.get() : plans[0].get();
		run(*plan, rows, columns, K, a, b, out);
		const bool again = header[full] != 0;
		if (again) {                                             // two digits hold every value of posit<8, 0>
			if (plans.size() == 1) plans.push_back(std::make_unique<Plan>(device, set, Splitting{ 2, 4 }, 6));
			plan = plans[1].get();
			run(*plan, rows, columns, K, a, b, out);
		}
		const std::size_t open = std::size_t(header[count]);
		for (std::size_t first = settled; first < open; first += portion(K)) settle(*plan, columns, K, a, b, out, first, std::min(portion(K), open - first));
		if (open > settled) { device.finish(); done(settling); }
		if (own && has_finer && open > rows * columns / 64) own->finer = true;       // an exact sum takes some 100 times as long
		outlook->open = open;
		outlook->expected = open + open / 4 + 64;                         // most likely the next product is much like this one
		if (times) *times = seconds(open, again);
	}

private:
	enum Stage { preparing, multiplying, finishing, settling, stages };
	enum Header { count, full, header_words = 8, line_words = 8 };       // as in posit.cl
	static constexpr std::size_t pack_group = 16;                        // PACK in planes.cl
	static std::size_t up(std::size_t n, std::size_t m) { return (n + m - 1) / m * m; }
	// entries to compute anew at a time, so that a kernel stays short
	static std::size_t portion(std::size_t K) { return std::max<std::size_t>((std::size_t(1) << 26) / K, 64); }

	// the kernels for one way to compute
	struct Plan {
		Plan(const cl::Device& d, const Settings& s, Splitting split, int fixed_top)
			: digits(split.digits), planes(std::size_t(planes_of(split))), fixed(fixed_top != no_top), shape(planes == 1 ? s.one_plane : s.planes),
			  program(d, configuration_definitions(nbits, es) + shape_definitions(s, shape) + plane_definitions(split, fixed_top, s.dot) + kernels::posit + kernels::dot + kernels::planes),
			  largest(program["largest"]), pack(program["pack"]), multiply(program["multiply"]), transpose(program["transpose"]), settle(program["settle"]) { if (planes > 1) finish = program["finish"]; }
		Plan(const cl::Device& d, const Settings& s)
			: digits(0), planes(1), fixed(false), shape(s.doubles), program(d, configuration_definitions(nbits, es) + shape_definitions(s, shape) + kernels::posit + kernels::doubles),
			  largest(program["largest"]), pack(program["pack_doubles"]), multiply(program["multiply_doubles"]), transpose(program["transpose"]), settle(program["settle"]) {}
		int digits;
		std::size_t planes;
		bool fixed;
		Shape shape;
		cl::Program program;
		cl::Kernel largest, pack, multiply, transpose, settle, finish;
	};

	// Everything up to the header. The device never waits for the processor: as many entries as last time are computed
	// anew before anybody knows how many there are
	void run(Plan& p, std::size_t rows, std::size_t columns, std::size_t K, const View& a, const View& b, cl_mem out) {
		const std::size_t height = std::size_t(p.shape.rows), width = std::size_t(p.shape.columns()), lanes = std::size_t(p.shape.lanes), steps = std::size_t(p.shape.quads);
		const std::size_t panels_a = up(rows, height) / height, panels_b = up(columns, width) / width, lines_a = panels_a * height, lines_b = panels_b * width;
		info_a = header_words;
		info_b = info_a + lines_a * line_words;
		info.grow(info_b + lines_b * line_words);
		info.zero(info_b + lines_b * line_words);
		open_list.grow(rows * columns);
		transposed = false;
		settled = 0;
		if (!p.fixed) {
			constexpr std::size_t parts = 16;                    // items that share a line
			// the first items of a group walk along the memory
			const auto find = [&](const View& v, std::size_t lines, std::size_t to) {
				const bool whole = v.step == 1;
				p.largest.set(v.x, int(whole), lines, K, v.line_step, v.step, parts, info, to);
				launch(preparing, p.largest, whole ? std::vector<std::size_t>{ parts, up(lines, 16) } : std::vector<std::size_t>{ up(lines, 64), parts });
			};
			find(a, rows, info_a);
			find(b, columns, info_b);
		}
		if (engine == Engine::doubles) {
			const std::size_t padded = up(K, 8);
			doubles_a.grow(lines_a * padded + steps * height);
			doubles_b.grow(lines_b * padded + steps * width);
			p.pack.set(a.x, 1, rows, K, a.line_step, a.step, info, info_a, doubles_a, padded);
			launch(preparing, p.pack, { lines_a, padded / 8 });
			p.pack.set(b.x, 0, columns, K, b.line_step, b.step, info, info_b, doubles_b, padded);
			launch(preparing, p.pack, { lines_b, padded / 8 });
			done(preparing);
			p.multiply.set(doubles_a, doubles_b, padded, 0, info, info_a, info_b, rows, columns, K, out, open_list);
			launch(multiplying, p.multiply, { panels_b * lanes, panels_a }, { lanes, 1 });
			done(multiplying);
		}
		else {
			const std::size_t quads = up(K, 16) / 4, plane_a = lines_a * quads, plane_b = lines_b * quads;
			list_a.grow(p.digits == 1 ? panels_a * 32 + 1 : 1);
			list_b.grow(p.digits == 1 ? panels_b * 32 + 1 : 1);
			digits_a.grow(p.planes * plane_a + steps * height);
			digits_b.grow(p.planes * plane_b + steps * width);
			p.pack.set(a.x, 1, rows, K, a.line_step, a.step, info, info_a, list_a, digits_a, quads, plane_a, cl::Local{ pack_group * pack_group * 16 });
			launch(preparing, p.pack, { up(lines_a, pack_group), up(quads, pack_group) }, { pack_group, pack_group });
			p.pack.set(b.x, 0, columns, K, b.line_step, b.step, info, info_b, list_b, digits_b, quads, plane_b, cl::Local{ pack_group * pack_group * 16 });
			launch(preparing, p.pack, { up(lines_b, pack_group), up(quads, pack_group) }, { pack_group, pack_group });
			done(preparing);
			if (p.planes == 1) {
				p.multiply.set(digits_a, digits_b, plane_a, plane_b, quads, 0, panels_a, info, info_a, info_b, list_a, list_b, rows, columns, out, open_list);
				launch(multiplying, p.multiply, { panels_b * lanes, panels_a, 1 }, { lanes, 1, 1 });
				done(multiplying);
			}
			else {
				// A few long sums would keep only a few groups busy. So several share a sum, if there are not enough entries
				const std::size_t steps_of_all = quads / 4, wanted = 2048 / (panels_a * panels_b * p.planes) + 1;
				const std::size_t most = std::min(wanted, std::max<std::size_t>(steps_of_all / 16, 1)), split_quads = up(quads, 4 * most) / most, splits = up(quads, split_quads) / split_quads;
				const std::size_t panel_sums = p.planes * panels_b * height * width * splits, at_once = std::min(panels_a, std::max<std::size_t>(set.memory / 4 / panel_sums, 1));
				raw.grow(at_once * panel_sums);
				for (std::size_t first = 0; first < panels_a; first += at_once) {
					const std::size_t panels = std::min(at_once, panels_a - first);
					p.multiply.set(digits_a, digits_b, plane_a, plane_b, quads, first, panels, raw, splits, split_quads);
					launch(multiplying, p.multiply, { panels_b * lanes, panels * splits, p.planes }, { lanes, 1, 1 });
					done(multiplying);
					p.finish.set(raw, splits, first, panels, panels_b, rows, columns, info, info_a, info_b, out, open_list);
					launch(finishing, p.finish, { lines_b, panels * height });
					done(finishing);
				}
			}
		}
		// one plane has no error, so only a NaR leaves something open there
		if (p.planes > 1 || engine == Engine::doubles) {
			settled = std::min({ outlook->expected, portion(K), rows * columns });
			settle(p, columns, K, a, b, out, 0, settled);
		}
		info.read(header, 2);
		done(settling);
	}

	// computes the entries first .. first + n - 1 of the list anew
	void settle(Plan& p, std::size_t columns, std::size_t K, const View& a, const View& b, cl_mem out, std::size_t first, std::size_t n) {
		const std::size_t lanes = std::size_t(set.settle_lanes), limbs = std::size_t(((int(nbits) - 2) << es) / 4 + (nbits <= 16 ? 6 : 8));
		// the columns of b in one piece each, if that is worth it
		if (!transposed && b.step != 1 && std::max(outlook->open, first) >= columns) {
			columns_b.grow(K * columns);
			p.transpose.set(b.x, K, columns, b.line_step, b.step, columns_b);
			launch(settling, p.transpose, { up(columns, 64), K });
			transposed = true;
		}
		const View y = transposed ? View(columns_b, K, 1) : b;
		p.settle.set(a.x, a.line_step, a.step, y.x, y.line_step, y.step, K, columns, info, open_list, first, out, cl::Local{ limbs * lanes * 4 }, cl::Local{ limbs * 8 });
		launch(settling, p.settle, { n * lanes }, { lanes });
	}

	void launch(Stage s, const cl::Kernel& k, const std::vector<std::size_t>& global, const std::vector<std::size_t>& local = {}) { events[s].push_back(k.run(device, global, local)); }
	// the end of a stage, where the program has to measure itself
	void done(Stage s) { if (waits) laps[s] += lap(); }
	double lap() {
		device.finish();
		const auto now = std::chrono::steady_clock::now(), before = std::exchange(last_lap, now);
		return std::chrono::duration<double>(now - before).count();
	}
	Times seconds(std::size_t open, bool again) const {
		Times t;
		t.open = open;
		t.again = again;
		double* const each[stages] = { &t.prepare, &t.multiply, &t.finish, &t.settle };
		double first = std::numeric_limits<double>::infinity(), last = 0.0;
		for (int s = 0; s < stages; ++s) {
			if (!device.events) { *each[s] = waits ? laps[s] : std::numeric_limits<double>::quiet_NaN(); t.device += *each[s]; continue; }
			for (const cl::Event& e : events[s]) { first = std::min(first, e.start()); last = std::max(last, e.end()); *each[s] += e.seconds(); }
		}
		if (device.events) t.device = last - first;
		return t;
	}

	const cl::Device& device;
	Settings set;
	Engine engine;
	std::vector<std::unique_ptr<Plan>> plans;
	std::unique_ptr<Plan> finer;
	cl::Buffer<cl_int> info, raw;
	cl::Buffer<cl_int4> list_a, list_b;
	cl::Buffer<cl_int2> open_list;
	cl::Buffer<cl_uint> digits_a, digits_b;
	cl::Buffer<cl_double> doubles_a, doubles_b;
	cl::Buffer<Posit> columns_b;
	std::size_t info_a = 0, info_b = 0, settled = 0;
	Outlook common, *outlook = &common;
	int header[2] = {};
	bool transposed = false, waits = false;
	std::vector<cl::Event> events[stages];
	double laps[stages] = {};
	std::chrono::steady_clock::time_point last_lap;
};

} // namespace posit_cl
