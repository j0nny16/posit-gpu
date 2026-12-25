#pragma once
// probe.hpp: what the device is, which way to multiply bytes works on it, and what its arithmetic and its bus do at best
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include "common/cl.hpp"
#include "kernels.hpp"
#include "report.hpp"
#include "settings.hpp"

namespace posit_cl {

inline void describe(const cl::Device& d, const cl::Candidate& c, Report& report) {
	const cl_ulong memory = d.info<cl_ulong>(CL_DEVICE_GLOBAL_MEM_SIZE), one = d.info<cl_ulong>(CL_DEVICE_MAX_MEM_ALLOC_SIZE), local = d.info<cl_ulong>(CL_DEVICE_LOCAL_MEM_SIZE);
	const std::size_t group = d.info<std::size_t>(CL_DEVICE_MAX_WORK_GROUP_SIZE);
	const unsigned units = d.info<cl_uint>(CL_DEVICE_MAX_COMPUTE_UNITS), clock = d.info<cl_uint>(CL_DEVICE_MAX_CLOCK_FREQUENCY);
	const std::string driver = d.text(CL_DRIVER_VERSION), version = d.text(CL_DEVICE_VERSION), language = d.text(CL_DEVICE_OPENCL_C_VERSION);
	std::string subgroups;
	if (d.has("cl_intel_required_subgroup_size")) {
		std::size_t s[16] = {}, n = 0;
		cl::api().clGetDeviceInfo(d.id, 0x4108, sizeof s, s, &n);
		for (std::size_t i = 0; i < n / sizeof(std::size_t); ++i) subgroups += (i ? " " : "") + std::to_string(s[i]);
	}
	report.line("Device     " + c.name);
	report.line("Platform   " + c.platform_name + ", driver " + driver);
	report.line("Language   " + version + ", " + language);
	report.line(format_text("Units      %u at up to %u MHz, groups of up to %zu items, %u kB local memory%s", units, clock, group, unsigned(local / 1024), subgroups.empty() ? "" : (", subgroups of " + subgroups).c_str()));
	report.line(format_text("Memory     %.1f GB, %.1f GB at most in one piece, %s", double(memory) * 0x1p-30, double(one) * 0x1p-30, d.shared ? "shared with the processor" : "of its own"));
	std::string can;
	for (const char* e : { "cl_khr_integer_dot_product", "cl_khr_fp64", "cl_khr_fp16", "cl_khr_subgroups", "cl_intel_subgroups", "cl_amd_device_attribute_query", "cl_nv_device_attribute_query" }) if (d.has(e)) can += (can.empty() ? "" : " ") + std::string(e);
	report.line("Extensions " + can);
	report.add(Json("device").add("name", c.name).add("platform", c.platform_name).add("driver", driver).add("version", version).add("language", language).add("units", units).add("mhz", clock).add("group", group)
		.add("local_memory", local).add("memory", memory).add("largest_buffer", one).add("shared_memory", d.shared).add("subgroups", subgroups).add("extensions", can));
}

inline std::string dot_name(int dot) {
	static const char* const names[] = { "plain C", "dot_4x8packed_ss_int", "__builtin_amdgcn_sudot4", "__builtin_amdgcn_sdot4", "dp4a" };
	return names[dot];
}

// Operations per second of the kernel "rate", with so many rounds that it runs for milliseconds, by the clock of the
// processor. *event becomes the time that the device claims, as a part of that
inline double rate_of(const cl::Device& d, const cl::Program& p, bool integers, double per_round, double* event = nullptr) {
	const std::size_t items = std::max<std::size_t>(std::size_t(d.info<cl_uint>(CL_DEVICE_MAX_COMPUTE_UNITS)) * 1024, 65536);
	cl::Buffer<cl_int> r(d, items);
	cl::Kernel k = p["rate"];
	int rounds = 16;
	double best = 0.0;
	for (int n = 0; n < 12; ++n) {
		if (integers) k.set(r, rounds, cl_int(0x01020304), cl_int(1));
		else k.set(r, rounds, cl_float(0.5f), cl_float(1.0f));
		const auto start = std::chrono::steady_clock::now();
		const cl::Event e = k.run(d, { items });
		d.finish();
		const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
		if (t < 5e-3 && rounds < (1 << 16)) { rounds *= t < 5e-4 ? 8 : 2; n = -1; continue; }
		const double rate = double(items) * rounds * per_round / t;
		if (rate <= best) continue;
		best = rate;
		if (event) *event = e.seconds() / t;                     // of the best run: in others the processor may have been busy elsewhere
	}
	return best;
}

// Tries the ways to multiply bytes: each has to compile, to be right for random operands, and is timed. The fastest
// right one is taken, unless "wanted" names one
inline int probe_dots(cl::Device& d, Report& report, int wanted) {
	constexpr std::size_t n = 1 << 16;
	std::mt19937_64 g(1);
	std::vector<cl_uint> x(n), y(n);
	std::vector<cl_int> s(n), r(n), expected(n);
	const auto digit = [](cl_uint v, int t) { return int(std::int8_t(std::uint8_t(v >> (8 * t)))); };
	for (std::size_t i = 0; i < n; ++i) {
		x[i] = cl_uint(g()); y[i] = cl_uint(g()); s[i] = cl_int(g() >> 34) - (1 << 29);
		if (i % 7 == 0) x[i] |= 0x80808080u;
		if (i < 16) { x[i] = i & 1 ? 0x80808080u : 0x7f7f7f7fu; y[i] = i & 2 ? 0x80808080u : 0x7f7f7f7fu; }
		expected[i] = s[i];
		for (int t = 0; t < 4; ++t) expected[i] += digit(x[i], t) * digit(y[i], t);
	}
	cl::Buffer<cl_uint> bx(d, n), by(d, n);
	cl::Buffer<cl_int> bs(d, n), br(d, n);
	bx.write(x.data(), n); by.write(y.data(), n); bs.write(s.data(), n);
	int best = -1;
	double fastest = 0.0;
	const bool nvidia = d.has("cl_nv_device_attribute_query") || d.text(CL_DEVICE_VENDOR).find("NVIDIA") != std::string::npos;
	for (const int dot : { 1, 2, 3, 4, 0 }) {
		if (dot >= 2 && dot != 0 && (dot == 4) != nvidia) continue;               // other makers' instructions
		const cl::Program p(d, "#define DOT " + std::to_string(dot) + "\n#define PROBE 0\n" + kernels::dot + kernels::probe, true);
		if (!p) { report.line("Bytes      " + dot_name(dot) + ": not on this device"); report.add(Json("dot").add("way", dot_name(dot)).add("compiles", false)); continue; }
		cl::Kernel k = p["dots"];
		k.set(bx, by, bs, br);
		k.run(d, { n });
		br.read(r.data(), n);
		std::size_t wrong = 0;
		for (std::size_t i = 0; i < n; ++i) wrong += r[i] != expected[i];
		double event = 1.0;
		const double rate = wrong ? 0.0 : rate_of(d, p, true, 16.0 * 4.0, &event);
		if (event < 0.7 || event > 1.1) d.events = false;
		report.line("Bytes      " + dot_name(dot) + (wrong ? format_text(": %zu of %zu results are wrong, not used", wrong, n) : format_text(": right, %.2f T products per second", rate * 1e-12)));
		report.add(Json("dot").add("way", dot_name(dot)).add("compiles", true).add("wrong", wrong).add("products_per_second", rate));
		if (wrong) continue;
		if (dot == wanted) { best = dot; break; }
		if (rate > 1.02 * fastest) { best = dot; fastest = rate; }
	}
	if (best < 0) cl::fail("no way to multiply bytes gives the right results");
	report.line(d.events ? "Clock      kernels and transfers are timed by the device" : "Clock      the times that the driver reports make no sense: all times are by the clock of the processor");
	report.add(Json("clock").add("events", d.events));
	if (wanted >= 0 && best != wanted) report.line("Bytes      the wanted way does not work, taken instead: " + dot_name(best));
	return best;
}

inline void probe_rates(const cl::Device& d, Report& report) {
	double rate[2] = {};
	for (const bool doubles : { false, true }) {
		if (doubles && !d.has("cl_khr_fp64")) continue;
		const cl::Program p(d, std::string("#define PROBE ") + (doubles ? "2\n" : "1\n") + kernels::probe, true);
		if (p) rate[doubles] = rate_of(d, p, false, 16.0);
	}
	const auto text = [](double r) { return r > 0.0 ? format_text("%.3f T", r * 1e-12) : std::string("none"); };
	report.line("Floats     " + text(rate[0]) + " fused multiply-adds per second, doubles " + text(rate[1]));
	report.add(Json("rates").add("float_fma_per_second", rate[0]).add("double_fma_per_second", rate[1]));
}

// Copies between the processor and the device, both ways. On cards with memory of their own the measurements use pinned
// memory, unless that is slower than ordinary memory, which is what a library gets from its callers
inline void probe_transfers(cl::Device& d, Report& report) {
	double pinned = 0.0, usual = 0.0;
	const auto seconds = [](auto f) {
		double best = 1e9;
		for (int r = 0; r < 8; ++r) {
			const auto t = std::chrono::steady_clock::now();
			f();
			best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count());
		}
		return best;
	};
	for (const std::size_t bytes : { std::size_t(64) << 10, std::size_t(1) << 20, std::size_t(32) << 20 }) {
		std::vector<cl_uint> ordinary(bytes / 4, 1u), back(bytes / 4);
		cl::Buffer<cl_uint> b(d, bytes / 4);
		cl::Shared<cl_uint> s(d, bytes / 4);
		b.write(ordinary.data(), bytes / 4);
		std::memcpy(s.fill(), ordinary.data(), bytes);
		s.give();
		d.finish();
		const double up = seconds([&] { b.write(ordinary.data(), bytes / 4); }), down = seconds([&] { b.read(back.data(), bytes / 4); }), copy = seconds([&] { std::memcpy(back.data(), ordinary.data(), bytes); });
		const double give = seconds([&] { s.fill(); s.give(); d.finish(); }), take = seconds([&] { s.take(); s.done(); d.finish(); });
		const auto rate = [&](double t) { return double(bytes) / t * 1e-9; };
		if (bytes >= (1u << 20)) { pinned += (give + take) / double(bytes); usual += (up + down) / double(bytes); }       // the size of matrices
		const std::string size = bytes >= (1u << 20) ? format_text("%2zu MB", bytes >> 20) : format_text("%2zu kB", bytes >> 10);
		if (d.shared) report.line(format_text("Transfer   %s: handing over %.1f us, back %.1f us; copies %.1f and %.1f GB/s, by the processor alone %.1f GB/s", size.c_str(), give * 1e6, take * 1e6, rate(up), rate(down), rate(copy)));
		else report.line(format_text("Transfer   %s: pinned %.1f GB/s up, %.1f GB/s down; ordinary memory %.1f and %.1f GB/s; by the processor alone %.1f GB/s", size.c_str(), rate(give), rate(take), rate(up), rate(down), rate(copy)));
		report.add(Json("transfer").add("bytes", bytes).add("shared_memory", d.shared).add("up_seconds", give).add("down_seconds", take).add("ordinary_up_seconds", up).add("ordinary_down_seconds", down).add("memcpy_seconds", copy));
	}
	if (d.shared) return;
	d.pinned = pinned < usual;
	report.line(std::string("Transfer   the measurements use ") + (d.pinned ? "pinned" : "ordinary") + " memory");
	report.add(Json("transfer_from").add("pinned", d.pinned));
}

} // namespace posit_cl
