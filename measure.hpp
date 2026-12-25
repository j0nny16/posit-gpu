#pragma once
// measure.hpp: how long products and trajectories take on the device and on the processor, with the same bits
#include <algorithm>
#include <cmath>
#include <map>
#include <string>
#include <utility>
#include <vector>
#include "format.hpp"
#include "report.hpp"
#include "tune.hpp"

namespace posit_cl {

struct Plan {
	std::vector<std::size_t> sizes, counts;      // N of the products, numbers of trajectories
	std::vector<int> threads;                    // how many threads the processor uses, one measurement for each
	double seconds = 0.4;                        // per measurement
	int steps = 200;
};

// the run with the shortest whole time; wrong results of any run count
template<class F> Run best_run(double seconds, int at_least, std::size_t& wrong, F f) {
	Run best;
	double spent = 0.0;
	for (int r = 0; r < at_least || (spent < seconds && r < 200); ++r) {
		const Run x = f();
		if (r == 0 || x.whole < best.whole) best = x;
		wrong += x.wrong;
		spent += x.whole;
	}
	return best;
}

inline std::string thread_names(const Plan& plan) {
	std::string s;
	for (const int t : plan.threads) s += format_text(" %4d thr", t);
	return s;
}
inline std::string in_columns(const std::vector<double>& v, const char* format) {
	std::string s;
	for (const double x : v) s += format_text(format, x);
	return s;
}

inline void product_header(const Plan& plan, Report& report) {
	report.line();
	report.line("Products of N x N matrices, normally distributed, every entry rounded once. The whole is from operands in the memory");
	report.line("of the processor to the result there. Rates in 10^9 products of two posits per second, best of several runs");
	report.line(format_text("%-12s %5s %-8s %37s %9s", "", "", "", "device, milliseconds", "GMAC/s:") + format_text(" %*s", int(9 * plan.threads.size()), "processor") + format_text("  %*s", int(9 * plan.threads.size()), "device / processor"));
	report.line(format_text("%-12s %5s %-8s %8s %9s %9s %8s %9s", "posit", "N", "engine", "upload", "kernels", "download", "whole", "device") + thread_names(plan) + " " + thread_names(plan) + "    anew");
}

// how long the processor took for a product, for every number of threads: by configuration and N
using Known = std::map<std::pair<std::string, std::size_t>, std::vector<double>>;

inline void measure_products(Format& f, Engine e, const Settings& set, const Plan& plan, Team& team, Report& report, Known& known) {
	std::vector<bool> wins;
	f.open(set, e);
	for (const std::size_t n : plan.sizes) {
		const double macs = double(n) * double(n) * double(n);
		f.operands(n, n, n, "normal", n);
		std::vector<double>& processor = known[{ f.name(), n }];
		if (!processor.empty()) expect(f, team, team.size(), n, plan.seconds);          // only the results, for the comparison
		else for (const int t : plan.threads) {
			double best = expect(f, team, t, n, plan.seconds), spent = best;
			for (int r = 1; r < 50 && spent < plan.seconds; ++r) { const double s = f.on_processor(team, t, n); best = std::min(best, s); spent += s; }
			processor.push_back(best);
		}
		std::size_t wrong = 0;
		Run r = best_run(plan.seconds, 5, wrong, [&] { return f.on_device(e); });
		if (std::isnan(r.kernels.device)) {                     // the device has no clock: the stages come from runs of their own
			const double whole = r.whole;
			r = best_run(0.0, 5, wrong, [&] { return f.on_device(e, true); });
			r.whole = whole;
		}
		if (wrong) report.failure(f.name() + " " + name_of(e) + format_text(" N = %zu: %zu entries are wrong", n, wrong));
		std::vector<double> rates, ratios;
		for (const double p : processor) { rates.push_back(macs / p * 1e-9); ratios.push_back(p / r.whole); }
		report.line(format_text("%-12s %5zu %-8s %8.3f %9.3f %9.3f %8.3f %9.1f", f.name().c_str(), n, name_of(e), r.upload * 1e3, r.kernels.device * 1e3, r.download * 1e3, r.whole * 1e3, macs / r.whole * 1e-9)
			+ in_columns(rates, " %8.1f") + " " + in_columns(ratios, " %8.2f") + format_text(" %7zu", r.kernels.open));
		Json j("product");
		j.add("format", f.name()).add("n", n).add("engine", name_of(e)).add("upload_ms", r.upload * 1e3).add("kernels_ms", r.kernels.device * 1e3).add("download_ms", r.download * 1e3).add("whole_ms", r.whole * 1e3)
			.add("prepare_ms", r.kernels.prepare * 1e3).add("multiply_ms", r.kernels.multiply * 1e3).add("finish_ms", r.kernels.finish * 1e3).add("settle_ms", r.kernels.settle * 1e3)
			.add("open", r.kernels.open).add("compared", r.compared).add("wrong", wrong).add("processor", f.processor_code());
		for (std::size_t t = 0; t < processor.size(); ++t) j.add("threads_" + std::to_string(plan.threads[t]) + "_ms", processor[t] * 1e3);
		report.add(j);
		wins.push_back(r.whole < *std::min_element(processor.begin(), processor.end()));
	}
	f.close();
	// the size from which on the device wins at every size that was measured
	std::size_t from = wins.size();
	while (from > 0 && wins[from - 1]) --from;
	const std::string who = f.name() + ": the device, transfers included, ";
	report.line(from == wins.size() ? who + "does not beat the processor at the largest size" : who + format_text("beats the processor with all measured numbers of threads from N = %zu on", plan.sizes[from]));
	Json j("crossover");
	j.add("format", f.name()).add("engine", name_of(e)).add("from_n", from == wins.size() ? std::size_t(0) : plan.sizes[from]);
	report.add(j);
}

inline void measure_trajectories(const std::vector<Format*>& with, const Settings& set, const Plan& plan, Team& team, Report& report) {
	report.line();
	report.line(format_text("Trajectories of the Lorenz system, %d Runge-Kutta steps of %d rounded operations. Rates in 10^6 steps per second", plan.steps, 72));
	report.line(format_text("%-12s %9s %-8s %37s %9s", "", "", "", "device, milliseconds", "M steps/s") + format_text(" %*s", int(9 * plan.threads.size()), "processor") + format_text("  %*s", int(9 * plan.threads.size()), "device / processor"));
	report.line(format_text("%-12s %9s %-8s %8s %9s %9s %8s %9s", "posit", "number", "in", "upload", "kernels", "download", "whole", "device") + thread_names(plan) + " " + thread_names(plan));
	for (Format* f : with) {
		f->open_trajectories(set);
		for (const std::size_t count : plan.counts) {
			const double steps = double(count) * plan.steps;
			f->starts(count);
			std::vector<double> processor;
			for (const int t : plan.threads) {
				double best = 1e30;
				for (std::size_t n = std::min<std::size_t>(count, 2048 * std::size_t(t));; n = std::min(count, n * 4)) {
					const double s = f->integrate_on_processor(team, t, n, plan.steps);
					best = std::min(best, s * double(count) / double(n));
					if (n == count || s > plan.seconds / 4) break;
				}
				processor.push_back(best);
			}
			std::size_t wrong = 0;
			const Run r = best_run(plan.seconds, 5, wrong, [&] { return f->integrate_on_device(plan.steps, 50); });
			if (wrong) report.failure(f->name() + format_text(", %zu trajectories: %zu are wrong", count, wrong));
			std::vector<double> rates, ratios;
			for (const double p : processor) { rates.push_back(steps / p * 1e-6); ratios.push_back(p / r.whole); }
			report.line(format_text("%-12s %9zu %-8s %8.3f %9.3f %9.3f %8.3f %9.1f", f->name().c_str(), count, f->arithmetic().c_str(), r.upload * 1e3, r.kernels.device * 1e3, r.download * 1e3, r.whole * 1e3, steps / r.whole * 1e-6)
				+ in_columns(rates, " %8.1f") + " " + in_columns(ratios, " %8.2f"));
			Json j("trajectories");
			j.add("format", f->name()).add("count", count).add("arithmetic", f->arithmetic()).add("steps", plan.steps).add("upload_ms", r.upload * 1e3).add("kernels_ms", r.kernels.device * 1e3).add("download_ms", r.download * 1e3).add("whole_ms", r.whole * 1e3)
				.add("compared", r.compared).add("wrong", wrong).add("processor", f->processor_code());
			for (std::size_t t = 0; t < processor.size(); ++t) j.add("threads_" + std::to_string(plan.threads[t]) + "_ms", processor[t] * 1e3);
			report.add(j);
		}
		f->close_trajectories();
	}
}

} // namespace posit_cl
