// system.cpp: see system.hpp. The OpenCL library is opened at run time, so building needs no development package
#include "system.hpp"
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

void* opencl_function(const char* name) {
	static const HMODULE library = LoadLibraryA("OpenCL.dll");
	return library == nullptr ? nullptr : reinterpret_cast<void*>(GetProcAddress(library, name));
}
bool stay_on(int cpu) {
	return cpu >= 0 && cpu < int(8 * sizeof(DWORD_PTR)) && SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR(1) << cpu) != 0;
}

#else
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#if defined(__linux__)
#include <sched.h>
#endif

void* opencl_function(const char* name) {
	static void* const library = [] {
#if defined(__GLIBC__)
		// POSIT_OPENCL=own: with libraries of its own, for programs that have already loaded others of the same name. The
		// ROCm in LibTorch hides the one of the system, and then OpenCL of AMD finds no platform
		const char* const wish = std::getenv("POSIT_OPENCL");
		if (wish != nullptr && std::strcmp(wish, "own") == 0) return dlmopen(LM_ID_NEWLM, "libOpenCL.so.1", RTLD_NOW);
#endif
		for (const char* file : { "libOpenCL.so.1", "libOpenCL.so", "/System/Library/Frameworks/OpenCL.framework/OpenCL" })
			if (void* p = dlopen(file, RTLD_NOW)) return p;
		return static_cast<void*>(nullptr);
	}();
	return library == nullptr ? nullptr : dlsym(library, name);
}
bool stay_on(int cpu) {
#if defined(__linux__)
	cpu_set_t set;
	CPU_ZERO(&set);
	CPU_SET(cpu, &set);
	return sched_setaffinity(0, sizeof set, &set) == 0;
#else
	(void)cpu;
	return false;
#endif
}
#endif
