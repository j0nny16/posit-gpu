#pragma once
// checks.hpp: whether every result has the bits of the library
#include <string>
#include <vector>
#include "format.hpp"
#include "operands.hpp"
#include "report.hpp"

namespace posit_cl {

// Products of all kinds of operands and of odd sizes, against the quire, entry by entry. The fast code for the
// processor, which the measurements compare with, is checked along the way
inline void check_products(Format& f, Engine e, Team& team, Report& report, bool quick) {
	struct Size { std::size_t rows, columns, K; };
	struct Case { Size size; std::string kind; };
	std::vector<Case> cases;
	for (const std::string& kind : operand_kinds()) {
		for (const Size& s : quick ? std::vector<Size>{ { 37, 71, 129 } } : std::vector<Size>{ { 37, 71, 129 }, { 130, 66, 64 }, { 17, 40, 1000 } }) cases.push_back({ s, kind });
	}
	for (const std::string kind : { "normal", "all", "edges" }) for (const Size& s : { Size{ 1, 1, 1 }, Size{ 1, 1, 5000 }, Size{ 1, 300, 3 }, Size{ 300, 1, 2 }, Size{ 64, 64, 16 } }) cases.push_back({ s, kind });
	for (const std::string kind : { "normal", "same", "edges", "nars" }) cases.push_back({ { 3, 5, quick ? 16384u : f.bits() <= 16 ? 131071u : 65536u }, kind });          // the largest K, the largest sums
	std::size_t entries = 0, wrong = 0, open = 0, again = 0, wrong_processor = 0, finer_open = 0, finer_wrong = 0;
	const bool finer = e == Engine::planes && f.has_finer();
	std::uint64_t seed = 100;
	for (const Case& c : cases) {
		f.operands(c.size.rows, c.size.columns, c.size.K, c.kind, ++seed);
		f.on_processor(team, int(seed % 2) * (team.size() - 1) + 1, c.size.rows);
		const std::string what = f.name() + " " + c.kind + format_text(" %zu x %zu x %zu", c.size.rows, c.size.columns, c.size.K);
		if (const std::size_t n = f.by_quire(team)) { wrong_processor += n; report.failure(what + format_text(": %zu entries of the processor's fast code are wrong", n)); }
		entries += c.size.rows * c.size.columns;
		if (finer) {
			const Run r = f.on_device(e, false, true);
			finer_open += r.kernels.open;
			finer_wrong += r.wrong;
			if (r.wrong) report.failure(what + " " + name_of(e) + format_text(" with one digit more: %zu of %zu entries are wrong", r.wrong, r.compared));
		}
		const Run r = f.on_device(e);
		wrong += r.wrong;
		open += r.kernels.open;
		again += r.kernels.again;
		if (r.wrong) report.failure(what + " " + name_of(e) + format_text(": %zu of %zu entries are wrong", r.wrong, r.compared));
	}
	report.line(format_text("%-12s %-8s %3zu products, %7zu entries, %6zu computed anew, %2zu products twice: ", f.name().c_str(), name_of(e), cases.size(), entries, open, again) + (wrong ? format_text("%zu WRONG", wrong) : "all right"));
	report.add(Json("check").add("what", "product").add("format", f.name()).add("engine", name_of(e)).add("products", cases.size()).add("entries", entries).add("open", open).add("wrong", wrong).add("wrong_processor", wrong_processor));
	if (finer) {
		report.line(format_text("%-12s %-8s the same with one digit more, %6zu computed anew: ", f.name().c_str(), name_of(e), finer_open) + (finer_wrong ? format_text("%zu WRONG", finer_wrong) : "all right"));
		report.add(Json("check").add("what", "product with one digit more").add("format", f.name()).add("engine", name_of(e)).add("products", cases.size()).add("entries", entries).add("open", finer_open).add("wrong", finer_wrong));
	}
}

inline void check_trajectories(Format& f, Team& team, Report& report, bool quick) {
	const std::size_t pairs = std::size_t(1) << (quick ? 18 : 21), count = quick ? 5000 : 20000;
	const int steps = quick ? 100 : 500;
	const std::size_t wrong = f.wrong_operations(team, pairs, 7);
	if (wrong) report.failure(f.name() + format_text(": %zu of %zu single operations are wrong", wrong, 4 * pairs));
	f.starts(count);
	f.integrate_on_processor(team, team.size(), count, steps);
	const Run r = f.integrate_on_device(steps, 100);
	if (r.wrong) report.failure(f.name() + format_text(": %zu of %zu trajectories are wrong", r.wrong, r.compared));
	report.line(format_text("%-12s %-8s %zu additions and products, %zu trajectories of %d steps: ", f.name().c_str(), f.arithmetic().c_str(), 4 * pairs, count, steps) + (wrong + r.wrong ? "WRONG" : "all right"));
	report.add(Json("check").add("what", "trajectories").add("format", f.name()).add("arithmetic", f.arithmetic()).add("operations", 4 * pairs).add("wrong_operations", wrong).add("trajectories", count).add("steps", steps).add("wrong", r.wrong));
}

} // namespace posit_cl
