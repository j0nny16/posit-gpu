#pragma once
// system.hpp: the two things that every operating system does in its own way
#include <vector>

// a function of the OpenCL library, which is loaded at the first call; null if there is none
void* opencl_function(const char* name);

// keeps the calling thread on one processor; false where that is not possible
bool stay_on(int cpu);
