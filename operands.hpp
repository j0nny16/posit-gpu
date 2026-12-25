#pragma once
// operands.hpp: matrices for the checks and the measurements
#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>
#include <universal/number/posit/posit.hpp>

// normal   what networks hold: normally distributed, standard deviation 1/2
// small    the same, a tenth as large
// wide     every encoding equally often, without NaR
// all      every encoding equally often
// lines    normal, but every line of a matrix has a magnitude of its own
// sparse   normal, three quarters zero
// edges    zero, the smallest and the largest posits, powers of two and their neighbors
// cancel   normal, and every second factor k undoes the one before up to a few last places
// same     every line holds one value throughout: the largest sums
// nars     a third of the lines is NaR throughout, a third zero, the others are normal
inline const std::vector<std::string>& operand_kinds() {
	static const std::vector<std::string> kinds = { "normal", "small", "wide", "all", "lines", "sparse", "edges", "cancel", "same", "nars" };
	return kinds;
}

// lines x length values, stored line by line, or with the lines as columns
template<class P>
void fill(P* data, std::size_t lines, std::size_t length, bool as_columns, const std::string& kind, std::uint64_t seed) {
	constexpr unsigned nbits = P::nbits;
	std::mt19937_64 g(seed * 1000003u + (as_columns ? 7u : 3u));
	std::normal_distribution<double> normal(0.0, 0.5);
	const std::uint64_t mask = ~0ull >> (64 - nbits), nar = 1ull << (nbits - 1);
	for (std::size_t i = 0; i < lines; ++i) {
		const double scale = kind == "lines" ? std::ldexp(1.0, int(g() % 13) - 6) : 1.0;
		P last(0), one;
		do one.setbits(g() & mask); while (one.isnar());
		const std::uint64_t sort = g() % 3;
		for (std::size_t k = 0; k < length; ++k) {
			P x;
			if (kind == "wide" || kind == "all") {
				do x.setbits(g() & mask); while (kind == "wide" && x.isnar());
			}
			else if (kind == "edges") {
				const std::uint64_t r = g();
				std::uint64_t c = 0;
				switch (r % 6) {
				case 0: c = 0; break;
				case 1: c = 1 + (r >> 8) % 3; break;
				case 2: c = nar - 1 - (r >> 8) % 3; break;
				case 3: c = (nar >> 1) + ((r >> 8) % 5) - 2; break;
				default: c = (nar >> ((r >> 8) % nbits)) + ((r >> 16) % 3) - 1; break;
				}
				c &= mask >> 1;
				x.setbits((r >> 63) ? (0 - c) & mask : c);
			}
			else if (kind == "same") x = one;
			else if (kind == "nars" && sort != 2) { if (sort == 0) x.setbits(nar); else x = P(0); }
			else {
				double v = normal(g) * scale;
				if (kind == "small") v *= 0.1;
				if (kind == "sparse" && g() % 4 != 0) v = 0.0;
				x = P(v);
				if (kind == "cancel" && k % 2 == 1) { x = as_columns ? last : -last; if (g() % 4 == 0) x.setbits((x.encoding() + g() % 3 - 1) & mask); if (x.isnar()) x = P(1); }
				last = x;
			}
			data[as_columns ? k * lines + i : i * length + k] = x;
		}
	}
}
