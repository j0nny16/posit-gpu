#pragma once
// cl.hpp: the little of OpenCL that the test needs, as RAII types over the C API
//
// The library is loaded at run time (system.cpp). Every failure is a cl::Error
#define CL_TARGET_OPENCL_VERSION 300
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
#include <CL/cl.h>
#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "system.hpp"

namespace cl {

struct Error : std::runtime_error { using std::runtime_error::runtime_error; };
[[noreturn]] inline void fail(const std::string& what, cl_int code = 0) { throw Error("OpenCL: " + what + " (error " + std::to_string(code) + ")"); }
inline void check(cl_int code, const char* what) { if (code != CL_SUCCESS) fail(what, code); }

// the functions of the library
struct Api {
#define POSIT_CL_FUNCTIONS(X) \
	X(clGetPlatformIDs) X(clGetPlatformInfo) X(clGetDeviceIDs) X(clGetDeviceInfo) X(clCreateContext) X(clReleaseContext) \
	X(clCreateCommandQueue) X(clReleaseCommandQueue) X(clCreateBuffer) X(clReleaseMemObject) X(clCreateProgramWithSource) X(clBuildProgram) \
	X(clGetProgramBuildInfo) X(clReleaseProgram) X(clCreateKernel) X(clReleaseKernel) X(clSetKernelArg) X(clEnqueueNDRangeKernel) \
	X(clGetKernelWorkGroupInfo) X(clEnqueueMapBuffer) X(clEnqueueUnmapMemObject) X(clEnqueueReadBuffer) X(clEnqueueWriteBuffer) X(clEnqueueFillBuffer) \
	X(clWaitForEvents) X(clGetEventProfilingInfo) X(clReleaseEvent) X(clFlush) X(clFinish)
#define POSIT_CL_DECLARE(f) decltype(&::f) f = nullptr;
	POSIT_CL_FUNCTIONS(POSIT_CL_DECLARE)
#undef POSIT_CL_DECLARE
	Api() {
#define POSIT_CL_LOAD(f) f = reinterpret_cast<decltype(&::f)>(opencl_function(#f)); if (f == nullptr) fail("no OpenCL library with the function " #f ", is the graphics driver installed?");
		POSIT_CL_FUNCTIONS(POSIT_CL_LOAD)
#undef POSIT_CL_LOAD
	}
};
inline const Api& api() { static const Api a; return a; }

inline std::string trimmed(std::string s) {
	while (!s.empty() && (s.back() == '\0' || std::isspace(static_cast<unsigned char>(s.back())))) s.pop_back();
	std::size_t i = 0;
	while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
	return s.substr(i);
}
inline std::string text_of(cl_device_id id, cl_device_info what) {
	std::size_t n = 0;
	if (api().clGetDeviceInfo(id, what, 0, nullptr, &n) != CL_SUCCESS || n == 0) return {};
	std::string s(n, '\0');
	api().clGetDeviceInfo(id, what, n, s.data(), nullptr);
	return trimmed(s);
}
inline std::string text_of(cl_platform_id id, cl_platform_info what) {
	std::size_t n = 0;
	if (api().clGetPlatformInfo(id, what, 0, nullptr, &n) != CL_SUCCESS || n == 0) return {};
	std::string s(n, '\0');
	api().clGetPlatformInfo(id, what, n, s.data(), nullptr);
	return trimmed(s);
}
template<class T> T value_of(cl_device_id id, cl_device_info what, T otherwise = T{}) {
	T v{};
	return api().clGetDeviceInfo(id, what, sizeof v, &v, nullptr) == CL_SUCCESS ? v : otherwise;
}

// a device before it is opened
struct Candidate {
	cl_platform_id platform;
	cl_device_id id;
	std::string name, platform_name;
	cl_device_type type;
	cl_uint units;
};
inline std::vector<Candidate> candidates() {
	std::vector<Candidate> found;
	cl_uint n = 0;
	if (api().clGetPlatformIDs(0, nullptr, &n) != CL_SUCCESS || n == 0) return found;
	std::vector<cl_platform_id> platforms(n);
	api().clGetPlatformIDs(n, platforms.data(), nullptr);
	for (cl_platform_id p : platforms) {
		cl_uint m = 0;
		if (api().clGetDeviceIDs(p, CL_DEVICE_TYPE_ALL, 0, nullptr, &m) != CL_SUCCESS || m == 0) continue;
		std::vector<cl_device_id> ids(m);
		api().clGetDeviceIDs(p, CL_DEVICE_TYPE_ALL, m, ids.data(), nullptr);
		for (cl_device_id id : ids) {
			std::string name = text_of(id, CL_DEVICE_NAME);
			const std::string board = text_of(id, 0x4038);       // AMD: "gfx1100" is the name of the chip, this one that of the card
			if (!board.empty() && name.find(board) == std::string::npos) name += " (" + board + ")";
			found.push_back({ p, id, name, text_of(p, CL_PLATFORM_NAME), value_of<cl_device_type>(id, CL_DEVICE_TYPE), value_of<cl_uint>(id, CL_DEVICE_MAX_COMPUTE_UNITS) });
		}
	}
	return found;
}
// by number, by part of the name or of that of the platform, or the graphics device with the most compute units
inline const Candidate* choose(const std::vector<Candidate>& all, const std::string& wanted) {
	if (!wanted.empty() && wanted.find_first_not_of("0123456789") == std::string::npos) {
		const std::size_t i = std::strtoul(wanted.c_str(), nullptr, 10);
		return i < all.size() ? &all[i] : nullptr;
	}
	const auto lower = [](std::string s) { for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c))); return s; };
	const Candidate* best = nullptr;
	for (const Candidate& c : all) {
		if (!wanted.empty() && lower(c.name + " on " + c.platform_name).find(lower(wanted)) == std::string::npos) continue;
		const bool gpu = (c.type & CL_DEVICE_TYPE_GPU) != 0, best_gpu = best != nullptr && (best->type & CL_DEVICE_TYPE_GPU) != 0;
		if (best == nullptr || (gpu && !best_gpu) || (gpu == best_gpu && c.units > best->units)) best = &c;
	}
	return best;
}

class Device {
public:
	explicit Device(const Candidate& c) : id(c.id), extensions(" " + text_of(c.id, CL_DEVICE_EXTENSIONS) + " ") {
		cl_int e;
		const cl_context_properties p[] = { CL_CONTEXT_PLATFORM, reinterpret_cast<cl_context_properties>(c.platform), 0 };
		context = api().clCreateContext(p, 1, &id, nullptr, nullptr, &e);
		check(e, "context");
		queue = api().clCreateCommandQueue(context, id, CL_QUEUE_PROFILING_ENABLE, &e);
		check(e, "queue");
		shared = value_of<cl_bool>(id, CL_DEVICE_HOST_UNIFIED_MEMORY) != 0;
		const std::string version = text_of(id, CL_DEVICE_OPENCL_C_VERSION), versions = text_of(id, CL_DEVICE_VERSION);
		language = versions.compare(0, 8, "OpenCL 3") == 0 ? "-cl-std=CL3.0" : version.compare(0, 10, "OpenCL C 2") == 0 ? "-cl-std=CL2.0" : "-cl-std=CL1.2";
		if (!compiles()) language = "-cl-std=CL1.2";
	}
	~Device() { api().clReleaseCommandQueue(queue); api().clReleaseContext(context); }
	Device(const Device&) = delete;
	Device& operator=(const Device&) = delete;

	bool has(const std::string& extension) const { return extensions.find(" " + extension + " ") != std::string::npos; }
	template<class T> T info(cl_device_info what) const { return value_of<T>(id, what); }
	std::string text(cl_device_info what) const { return text_of(id, what); }
	void finish() const { check(api().clFinish(queue), "finish"); }

	// whether the compiler of the driver knows the language that the driver claims
	bool compiles() const {
		const char* s = "kernel void nothing(global int* a) { a[0] = 1; }\n";
		cl_int e;
		cl_program p = api().clCreateProgramWithSource(context, 1, &s, nullptr, &e);
		if (e != CL_SUCCESS) return false;
		e = api().clBuildProgram(p, 1, &id, language.c_str(), nullptr, nullptr);
		api().clReleaseProgram(p);
		return e == CL_SUCCESS;
	}

	cl_device_id id;
	cl_context context = nullptr;
	cl_command_queue queue = nullptr;
	std::string extensions, language;
	bool shared = false;                 // whether processor and device use the same memory
	bool pinned = true;                  // if not: whether the copies go from and to memory that the driver provides
	bool events = true;                  // whether the times of events can be believed; there are drivers whose times are nonsense
};

// how long a command took, by the clock of the device; the calls wait for its end
class Event {
public:
	Event() = default;
	Event(Event&& o) noexcept : event(std::exchange(o.event, nullptr)) {}
	Event& operator=(Event&& o) noexcept { std::swap(event, o.event); return *this; }
	~Event() { if (event) api().clReleaseEvent(event); }
	cl_event* out() { if (event) api().clReleaseEvent(event); event = nullptr; return &event; }
	double start() const { return at(CL_PROFILING_COMMAND_START); }
	double end() const { return at(CL_PROFILING_COMMAND_END); }
	double seconds() const { return event ? end() - start() : 0.0; }
	explicit operator bool() const { return event != nullptr; }
private:
	double at(cl_profiling_info what) const {
		check(api().clWaitForEvents(1, &event), "wait");
		cl_ulong t = 0;
		api().clGetEventProfilingInfo(event, what, sizeof t, &t, nullptr);
		return double(t) * 1e-9;
	}
	cl_event event = nullptr;
};

// memory of the device. grow() keeps it if it is large enough already
template<class T>
class Buffer {
public:
	explicit Buffer(const Device& d, std::size_t count = 0) : device(&d) { grow(count); }
	Buffer(const Buffer&) = delete;
	Buffer& operator=(const Buffer&) = delete;
	~Buffer() { if (mem) api().clReleaseMemObject(mem); }
	void grow(std::size_t count) {
		if (mem && count <= n) return;
		if (mem) api().clReleaseMemObject(mem);
		n = count;
		cl_int e;
		mem = api().clCreateBuffer(device->context, CL_MEM_READ_WRITE, std::max<std::size_t>(n, 1) * sizeof(T), nullptr, &e);
		check(e, "buffer");
	}
	void zero(std::size_t count) {
		const cl_uint none = 0;
		check(api().clEnqueueFillBuffer(device->queue, mem, &none, sizeof none, 0, count * sizeof(T), 0, nullptr, nullptr), "fill");
	}
	void read(T* to, std::size_t count, Event* e = nullptr) const { check(api().clEnqueueReadBuffer(device->queue, mem, CL_TRUE, 0, count * sizeof(T), to, 0, nullptr, e ? e->out() : nullptr), "read"); }
	void write(const T* from, std::size_t count, Event* e = nullptr) { check(api().clEnqueueWriteBuffer(device->queue, mem, CL_TRUE, 0, count * sizeof(T), from, 0, nullptr, e ? e->out() : nullptr), "write"); }
	std::size_t size() const { return n; }
	cl_mem get() const { return mem; }
private:
	const Device* device;
	std::size_t n = 0;
	cl_mem mem = nullptr;
};

// An array that the processor and the device use in turn. With shared memory it exists once, and both calls that hand
// it over only map or unmap it. Otherwise there is one on either side, and the calls copy. That of the processor is in
// pages that stay in memory, so that the card can read and write them by itself, or in ordinary memory: see "pinned"
template<class T>
class Shared {
public:
	Shared(const Device& d, std::size_t count) : device(&d), n(count) {
		bytes = std::max<std::size_t>((count * sizeof(T) + 4095u) & ~std::size_t(4095u), 4096u);
		cl_int e;
		mem = api().clCreateBuffer(d.context, CL_MEM_READ_WRITE | (d.shared ? cl_mem_flags(CL_MEM_ALLOC_HOST_PTR) : cl_mem_flags(0)), bytes, nullptr, &e);
		check(e, "array");
		if (!d.shared && !d.pinned) {
			ordinary.resize(bytes / sizeof(T));
			host = ordinary.data();
		}
		else if (!d.shared) {
			pinned = api().clCreateBuffer(d.context, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, bytes, nullptr, &e);
			check(e, "array of the processor");
			host = static_cast<T*>(api().clEnqueueMapBuffer(d.queue, pinned, CL_TRUE, CL_MAP_READ | CL_MAP_WRITE, 0, bytes, 0, nullptr, nullptr, &e));
			check(e, "map");
		}
	}
	Shared(const Shared&) = delete;
	Shared& operator=(const Shared&) = delete;
	~Shared() {
		if (host && ordinary.empty()) api().clEnqueueUnmapMemObject(device->queue, device->shared ? mem : pinned, host, 0, nullptr, nullptr);
		api().clFinish(device->queue);
		if (pinned) api().clReleaseMemObject(pinned);
		api().clReleaseMemObject(mem);
	}
	// for the processor to write everything anew, until give()
	T* fill() {
		if (device->shared) map(CL_MAP_WRITE);
		return host;
	}
	// hands the array to the device; the event is the copy, if there is one
	void give(Event* e = nullptr) {
		if (device->shared) unmap();
		else check(api().clEnqueueWriteBuffer(device->queue, mem, CL_FALSE, 0, n * sizeof(T), host, 0, nullptr, e ? e->out() : nullptr), "upload");
	}
	// waits for the device and shows what it wrote, until done()
	const T* take(Event* e = nullptr) {
		if (device->shared) map(CL_MAP_READ);
		else check(api().clEnqueueReadBuffer(device->queue, mem, CL_TRUE, 0, n * sizeof(T), host, 0, nullptr, e ? e->out() : nullptr), "download");
		return host;
	}
	void done() { if (device->shared) unmap(); }
	std::size_t size() const { return n; }
	// only the first elements count from now on; false if there are not so many
	bool use(std::size_t count) { return count * sizeof(T) <= bytes && (n = count, true); }
	cl_mem get() const { return mem; }
private:
	void map(cl_map_flags flags) {
		cl_int e;
		host = static_cast<T*>(api().clEnqueueMapBuffer(device->queue, mem, CL_TRUE, flags, 0, bytes, 0, nullptr, nullptr, &e));
		check(e, "map");
	}
	void unmap() { if (host) check(api().clEnqueueUnmapMemObject(device->queue, mem, host, 0, nullptr, nullptr), "unmap"); host = nullptr; }
	const Device* device;
	std::size_t n, bytes = 0;
	T* host = nullptr;
	std::vector<T> ordinary;
	cl_mem mem = nullptr, pinned = nullptr;
};

struct Local { std::size_t bytes; };

class Kernel {
public:
	Kernel() = default;
	Kernel(cl_program p, const char* name) {
		cl_int e;
		kernel = api().clCreateKernel(p, name, &e);
		check(e, name);
	}
	Kernel(Kernel&& o) noexcept : kernel(std::exchange(o.kernel, nullptr)) {}
	Kernel& operator=(Kernel&& o) noexcept { std::swap(kernel, o.kernel); return *this; }
	~Kernel() { if (kernel) api().clReleaseKernel(kernel); }
	template<class... A> Kernel& set(const A&... a) { cl_uint i = 0; (arg(i++, a), ...); return *this; }
	// an empty local size leaves it to the driver
	Event run(const Device& d, const std::vector<std::size_t>& global, const std::vector<std::size_t>& local = {}) const {
		Event e;
		check(api().clEnqueueNDRangeKernel(d.queue, kernel, cl_uint(global.size()), nullptr, global.data(), local.empty() ? nullptr : local.data(), 0, nullptr, e.out()), "run");
		return e;
	}
	// how many items per group the device can run, and of what number it likes multiples
	std::size_t most(const Device& d) const { return group_info(d, CL_KERNEL_WORK_GROUP_SIZE); }
	std::size_t preferred(const Device& d) const { return group_info(d, CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE); }
	explicit operator bool() const { return kernel != nullptr; }
private:
	std::size_t group_info(const Device& d, cl_kernel_work_group_info what) const {
		std::size_t v = 0;
		return api().clGetKernelWorkGroupInfo(kernel, d.id, what, sizeof v, &v, nullptr) == CL_SUCCESS ? v : 0;
	}
	template<class T> void arg(cl_uint i, const Buffer<T>& b) { const cl_mem m = b.get(); check(api().clSetKernelArg(kernel, i, sizeof m, &m), "buffer argument"); }
	template<class T> void arg(cl_uint i, const Shared<T>& b) { const cl_mem m = b.get(); check(api().clSetKernelArg(kernel, i, sizeof m, &m), "array argument"); }
	void arg(cl_uint i, const Local& l) { check(api().clSetKernelArg(kernel, i, l.bytes, nullptr), "local argument"); }
	void arg(cl_uint i, std::size_t v) { arg(i, cl_int(v)); }
	template<class T> void arg(cl_uint i, const T& v) { check(api().clSetKernelArg(kernel, i, sizeof v, &v), "argument"); }
	cl_kernel kernel = nullptr;
};

class Program {
public:
	// with "optional" a program that does not compile is no error, and false afterwards
	Program(const Device& d, const std::string& source, bool optional = false, const std::string& options = "") {
		const char* s = source.c_str();
		cl_int e;
		program = api().clCreateProgramWithSource(d.context, 1, &s, nullptr, &e);
		check(e, "program");
		e = api().clBuildProgram(program, 1, &d.id, (d.language + options).c_str(), nullptr, nullptr);
		if (e == CL_SUCCESS && std::getenv("POSIT_CL_LOG") == nullptr) return;
		std::size_t n = 0;
		api().clGetProgramBuildInfo(program, d.id, CL_PROGRAM_BUILD_LOG, 0, nullptr, &n);
		std::string log(n + 1, '\0');
		api().clGetProgramBuildInfo(program, d.id, CL_PROGRAM_BUILD_LOG, n, log.data(), nullptr);
		if (std::getenv("POSIT_CL_LOG") != nullptr || !optional) std::fprintf(stderr, "%s\n", log.c_str());
		if (e == CL_SUCCESS) return;
		if (!optional) fail("the kernels do not compile", e);
		api().clReleaseProgram(program);
		program = nullptr;
	}
	Program(Program&& o) noexcept : program(std::exchange(o.program, nullptr)) {}
	Program& operator=(Program&& o) noexcept { std::swap(program, o.program); return *this; }
	~Program() { if (program) api().clReleaseProgram(program); }
	explicit operator bool() const { return program != nullptr; }
	Kernel operator[](const char* name) const { return Kernel(program, name); }
private:
	cl_program program = nullptr;
};

} // namespace cl
