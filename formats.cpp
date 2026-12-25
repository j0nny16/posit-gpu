// formats.cpp: the list of the posit configurations, which are compiled one by one
#include "format.hpp"

namespace posit_cl {

#define EVERY_FORMAT(X) X(posit_8_0) X(posit_8_1) X(posit_8_2) X(posit_16_1) X(posit_16_2) X(posit_32_2)
#define DECLARE(name) std::unique_ptr<Format> name(const cl::Device&);
EVERY_FORMAT(DECLARE)

std::vector<std::unique_ptr<Format>> formats(const cl::Device& d) {
	std::vector<std::unique_ptr<Format>> all;
#define ADD(name) all.push_back(name(d));
	EVERY_FORMAT(ADD)
	return all;
}

} // namespace posit_cl
