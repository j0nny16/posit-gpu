#pragma once
// settings.hpp: what can be chosen for the kernels, and what a run reports. The same for all posit configurations
#include <cstddef>
#include <cstdio>
#include <string>

namespace posit_cl {

// the two ways to compute products of matrices: in integers, see kernels/planes.cl, or in doubles, see kernels/doubles.cl
enum class Engine { planes, doubles };
inline const char* name_of(Engine e) { return e == Engine::planes ? "planes" : "doubles"; }

// how the inner loop of a product is cut: a group of "lanes" items computes rows x (lanes width) entries and takes
// "quads" steps of the sum at a time (four products each, with doubles one)
struct Shape {
	int lanes = 32, rows = 16, width = 4, quads = 2;
	bool ahead = false;                          // loads the next step before it computes this one
	bool blocks = false;                         // reads with Intel's subgroup functions
	bool constants = false;                      // reads the rows from constant memory
	std::string text() const { return std::to_string(lanes) + "x" + std::to_string(rows) + "x" + std::to_string(width) + "x" + std::to_string(quads) + (ahead ? "a" : "") + (blocks ? "b" : "") + (constants ? "c" : ""); }
	bool operator==(const Shape& o) const { return text() == o.text(); }
	int columns() const { return lanes * width; }
};
// reads what text() writes; false if it is something else
inline bool parse(const std::string& s, Shape& shape) {
	Shape r;
	int end = 0;
	if (std::sscanf(s.c_str(), "%dx%dx%dx%d%n", &r.lanes, &r.rows, &r.width, &r.quads, &end) != 4) return false;
	std::string rest = s.substr(std::size_t(end));
	if (!rest.empty() && rest[0] == 'a') { r.ahead = true; rest.erase(0, 1); }
	if (!rest.empty() && rest[0] == 'b') { r.blocks = true; rest.erase(0, 1); }
	if (!rest.empty() && rest[0] == 'c') { r.constants = true; rest.erase(0, 1); }
	if (!rest.empty() || r.lanes < 1 || r.lanes > 1024 || r.rows < 1 || r.rows > 64 || r.width < 1 || r.width > 16 || (r.quads != 1 && r.quads != 2 && r.quads != 4)) return false;
	if (r.blocks && (r.lanes != 16 || r.rows != 16 || r.constants)) return false;
	shape = r;
	return true;
}

// what holds for all configurations on a device
struct Settings {
	int dot = 0;                                 // how to multiply bytes, see kernels/dot.cl
	bool subgroups_of_16 = false;                // Intel: the kernels may ask for 16 lanes, and read blocks
	Shape one_plane, planes, doubles;            // for posit<8, 0>, for the others, for the engine "doubles"
	int settle_lanes = 32;                       // items per group for the entries that are computed anew
	std::size_t memory = std::size_t(256) << 20; // for the sums of the planes, at a time
	std::size_t group = 0;                       // items per group for the trajectories, 0: the driver chooses
};

// What the kernels of a product took, in seconds, by the clock of the device. Where that cannot be believed the clock of
// the processor serves, and the program has to wait after every stage: so only on request, and else all are NaN
struct Times {
	double prepare = 0, multiply = 0, finish = 0, settle = 0;
	double device = 0;                           // from the first kernel to the end of the last
	std::size_t open = 0;                        // entries computed anew
	bool again = false;                          // posit<8, 0>: too many values beyond a byte for one plane
};

} // namespace posit_cl
