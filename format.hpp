#pragma once
// format.hpp: one posit configuration behind an interface. Every configuration is compiled by itself (format.cpp), and
// the search, the checks and the measurements exist once for all
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "common/cl.hpp"
#include "cpu.hpp"
#include "settings.hpp"

namespace posit_cl {

// One computation on the device, from operands in the memory of the processor to results there. In seconds: the
// transfers and the kernels by the clock of the device if that can be believed, the whole by that of the processor
struct Run {
	Times kernels;
	double upload = 0, download = 0, whole = 0;
	std::size_t compared = 0, wrong = 0;         // results that were compared with those of the processor, and that differ
};

class Format {
public:
	virtual ~Format() = default;
	virtual std::string name() const = 0;        // posit<16,1>
	virtual unsigned bits() const = 0;
	virtual unsigned exponent_bits() const = 0;
	virtual std::string processor_code() const = 0;                     // "avx2" or "scalar"

	// ----- matrix products
	virtual void open(const Settings&, Engine) = 0;                     // compiles the kernels
	virtual void close() = 0;                                           // forgets all kernels and matrices
	// new operands, rows x K and K x columns, see operand_kinds() in operands.hpp
	virtual void operands(std::size_t rows, std::size_t columns, std::size_t K, const std::string& kind, std::uint64_t seed) = 0;
	// The first rows of the product on the processor, with the fast code of the library; returns the seconds. The
	// device is compared with the rows computed so far
	virtual double on_processor(Team&, int threads, std::size_t rows) = 0;
	// the same for all rows with the quire, one entry after the other; returns how many entries of on_processor() differ
	virtual std::size_t by_quire(Team&) = 0;
	// stages: waits after every stage if that is the only way to know its time; the whole is longer then
	virtual Run on_device(Engine, bool stages = false, bool finer = false) = 0;      // finer: with one digit more, see Outlook
	virtual bool has_finer() const = 0;

	// ----- trajectories of the Lorenz system, for 16 and 32 bits
	virtual bool has_trajectories() const = 0;
	virtual void open_trajectories(const Settings&) = 0;
	virtual std::string arithmetic() const = 0;                         // of the kernel: "floats" or "integers"
	virtual void close_trajectories() = 0;
	virtual void starts(std::size_t count) = 0;                         // new trajectories
	virtual double integrate_on_processor(Team&, int threads, std::size_t count, int steps) = 0;     // the first ones; returns the seconds
	virtual Run integrate_on_device(int steps, int portion) = 0;        // a kernel does "portion" steps
	// single additions and products on the device against the operators of the library; returns how many differ
	virtual std::size_t wrong_operations(Team&, std::size_t pairs, std::uint64_t seed) = 0;
};

// the configurations of this program
std::vector<std::unique_ptr<Format>> formats(const cl::Device&);

} // namespace posit_cl
