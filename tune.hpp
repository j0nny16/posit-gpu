#pragma once
// tune.hpp: finds good shapes for the kernels by trying. Every trial is compared with the processor as well
#include <algorithm>
#include <chrono>
#include <limits>
#include <map>
#include <string>
#include <vector>
#include "format.hpp"
#include "report.hpp"

namespace posit_cl {

inline double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// Computes as many rows on the processor as it can in about the given time: all of them where the library has fast
// code, a few where every entry goes through the quire. Returns the seconds that all rows take
inline double expect(Format& f, Team& team, int threads, std::size_t rows, double seconds) {
	std::size_t before = 0, n = std::min(rows, std::max<std::size_t>(std::size_t(threads), 8));
	double until_then = 0.0;
	for (;;) {
		const double t = f.on_processor(team, threads, n);
		// a part of the time, such as that for packing the other matrix, belongs to the product and not to its rows
		if (n == rows || t > seconds) return t + double(rows - n) * (t - until_then) / double(n - before);
		until_then = t;
		before = n;
		n = std::min(rows, n * 4);
	}
}

class Search {
public:
	Search(const cl::Device& d, Settings& s, Team& t, Report& r, std::size_t preferred_lanes)
		: device(d), set(s), team(t), report(r), most_lanes(d.info<std::size_t>(CL_DEVICE_MAX_WORK_GROUP_SIZE)), lanes(int(std::clamp<std::size_t>(preferred_lanes, 8, 64))),
		  large_constants(d.info<cl_ulong>(CL_DEVICE_MAX_CONSTANT_BUFFER_SIZE) >= (cl_ulong(1) << 30)) {}

	// a shape to start with
	Shape first(Engine e) const {
		Shape s;
		if (set.subgroups_of_16) { s.lanes = 16; s.rows = 16; s.width = 2; s.quads = 2; s.blocks = e == Engine::planes; }
		else { s.lanes = lanes; s.rows = 16; s.width = 4; s.quads = 2; }
		if (e == Engine::doubles) s.rows = 8;
		return s;
	}

	// Changes one property after the other by a factor of two, as long as that helps, until nothing does or the time is
	// up. The result is in set.*which
	void shape(Format& f, Engine e, Shape Settings::* which, double seconds) {
		const double end = now() + seconds;
		set.*which = first(e);
		const std::size_t n = operands(f, e);
		std::map<std::string, double> tried;
		Shape best = first(e);
		const auto time_of = [&](const Shape& s) {
			const auto known = tried.find(s.text());
			if (known != tried.end()) return known->second;
			double t = std::numeric_limits<double>::infinity();
			if (std::size_t(s.lanes) <= most_lanes && s.rows * s.width <= (e == Engine::doubles ? 64 : 128)) {
				set.*which = s;
				f.open(set, e);
				double spent = 0;
				for (int r = 0; r < 4 || (r < 12 && spent < 0.05); ++r) {
					const Run x = f.on_device(e);
					spent += x.whole;
					if (x.wrong) { report.failure(f.name() + " " + name_of(e) + " with the shape " + s.text() + format_text(": %zu of %zu entries are wrong", x.wrong, x.compared)); t = std::numeric_limits<double>::infinity(); break; }
					t = std::min(t, device.events ? x.kernels.device : x.whole);
				}
				report.progress(f.name() + " " + name_of(e) + " " + s.text() + format_text(" %.3f ms", t * 1e3));
			}
			return tried[s.text()] = t;
		};
		double fastest = time_of(best);
		const auto better = [&](Shape s) {
			if (now() > end) return false;
			const double t = time_of(s);
			if (!(t < 0.985 * fastest)) return false;
			fastest = t;
			best = s;
			return true;
		};
		for (bool again = true; again && now() < end;) {
			again = false;
			for (int Shape::* p : { &Shape::lanes, &Shape::rows, &Shape::width, &Shape::quads }) for (const bool up : { true, false }) {
				for (;;) {
					Shape s = best;
					s.*p = up ? s.*p * 2 : s.*p / 2;
					if (s.*p < 1 || (p == &Shape::quads && s.quads > 4) || (p == &Shape::rows && s.rows > 64) || (p == &Shape::width && s.width > 8) || (p == &Shape::lanes && (s.lanes < 8 || s.lanes > 256))) break;
					if (s.blocks && (p == &Shape::lanes || p == &Shape::rows)) break;
					if (!better(s)) break;
					again = true;
				}
			}
			Shape s = best;
			s.ahead = !s.ahead;
			again = better(s) || again;
			if (set.subgroups_of_16 && e == Engine::planes) {
				s = best;
				s.blocks = !s.blocks;
				if (s.blocks) { s.lanes = 16; s.rows = 16; s.constants = false; }
				again = better(s) || again;
			}
			if (large_constants && !best.blocks) {
				s = best;
				s.constants = !s.constants;
				again = better(s) || again;
			}
		}
		set.*which = best;
		f.close();
		report.line("Shape      " + std::string(e == Engine::doubles ? "doubles" : which == &Settings::one_plane ? "one plane" : "planes") + ": " + best.text()
			+ format_text(", %.3f ms for %s with N = %zu, after %zu trials", fastest * 1e3, f.name().c_str(), n, tried.size()));
		report.add(Json("shape").add("engine", name_of(e)).add("format", f.name()).add("n", n).add("shape", best.text()).add("seconds", fastest).add("trials", tried.size()));
	}

	// the items per group for the entries that are computed anew
	void settling(Format& f) {
		const std::size_t local = std::size_t(device.info<cl_ulong>(CL_DEVICE_LOCAL_MEM_SIZE));
		operands(f, Engine::planes);
		int best = 0;
		double fastest = std::numeric_limits<double>::infinity();
		for (const int l : { 8, 16, 32, 64, 128 }) {
			if (std::size_t(l) > most_lanes || 40u * 4u * std::size_t(l) + 40u * 8u > local) continue;
			set.settle_lanes = l;
			f.open(set, Engine::planes);
			double t = std::numeric_limits<double>::infinity();
			for (int r = 0; r < 6; ++r) {
				const Run x = f.on_device(Engine::planes);
				if (x.wrong) { report.failure(f.name() + format_text(" with %d items for open entries: %zu of %zu entries are wrong", l, x.wrong, x.compared)); t = std::numeric_limits<double>::infinity(); break; }
				t = std::min(t, device.events ? x.kernels.settle : x.whole);
			}
			report.progress(format_text("open entries with %d items per group: %.3f ms", l, t * 1e3));
			if (t < 0.985 * fastest) { fastest = t; best = l; }
		}
		if (best == 0) best = 1;
		set.settle_lanes = best;
		f.close();
		report.line(format_text("Shape      open entries: %d items per group", best));
		report.add(Json("shape").add("engine", "settle").add("lanes", best).add("seconds", fastest));
	}

	// the items per group for the trajectories
	void trajectories(Format& f, std::size_t count) {
		double fastest = std::numeric_limits<double>::infinity();
		std::size_t best = 0;
		f.starts(count);
		f.integrate_on_processor(team, team.size(), std::min<std::size_t>(count, 4096), 50);
		for (const std::size_t g : { 0, 16, 32, 64, 128, 256 }) {
			if (g > most_lanes) continue;
			set.group = g;
			f.open_trajectories(set);
			double t = std::numeric_limits<double>::infinity();
			for (int r = 0; r < 8; ++r) {
				const Run x = f.integrate_on_device(50, 50);
				if (x.wrong) { report.failure(f.name() + format_text(" trajectories with %zu items per group: %zu of %zu are wrong", g, x.wrong, x.compared)); t = std::numeric_limits<double>::infinity(); break; }
				t = std::min(t, x.kernels.device);
			}
			report.progress(format_text("trajectories with %zu items per group: %.3f ms", g, t * 1e3));
			if (t < 0.985 * fastest) { fastest = t; best = g; }
		}
		set.group = best;
		f.close_trajectories();
		report.line("Shape      trajectories: " + (best ? std::to_string(best) + " items per group" : std::string("the driver chooses the groups")));
		report.add(Json("shape").add("engine", "trajectories").add("lanes", best).add("seconds", fastest));
	}

private:
	// operands of a size that keeps the device busy for more than a millisecond, or of the largest one; returns N
	std::size_t operands(Format& f, Engine e) {
		f.open(set, e);
		for (std::size_t n = 256;; n *= 2) {
			f.operands(n, n, n, "normal", 5);
			double t = 1.0;
			for (int r = 0; r < 4; ++r) { const Run x = f.on_device(e); t = std::min(t, device.events ? x.kernels.device : x.whole); }
			if (t < 1.5e-3 && n < 2048) continue;
			expect(f, team, team.size(), n, 1.0);
			return n;
		}
	}
	const cl::Device& device;
	Settings& set;
	Team& team;
	Report& report;
	std::size_t most_lanes;
	int lanes;
	bool large_constants;                        // whether the rows of large matrices fit in constant memory
};

} // namespace posit_cl
