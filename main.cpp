// main.cpp: posits on a graphics card, compared with the posit library on the processor. See README.md
//
// Without options: finds the way to multiply bytes that suits the device, tunes the kernels, checks them against the
// library bit by bit, then measures matrix products and trajectories of the Lorenz system
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#include "checks.hpp"
#include "common/cl.hpp"
#include "cpu.hpp"
#include "format.hpp"
#include "measure.hpp"
#include "probe.hpp"
#include "report.hpp"
#include "settings.hpp"
#include "tune.hpp"

using namespace posit_cl;

static const char* const usage =
	"posit-gpu-test [options]        without options everything runs, in about five minutes\n"
	"  --list                        shows the devices and ends\n"
	"  --device <number or name>     part of the name is enough; default: the graphics device with the most units\n"
	"  --output <file>               default: posit-gpu-result.txt\n"
	"  --quick                       fewer checks and small sizes, in about a minute\n"
	"  --note <text>                 goes to the results, for example \"mains\" or \"battery\"\n"
	"  --formats <list>              default: 8.0,8.1,8.2,16.1,16.2,32.2 (bits.es)\n"
	"  --sizes <list>                N of the matrix products\n"
	"  --counts <list>               numbers of trajectories\n"
	"  --threads <list>              numbers of threads for the processor; default: 1 and all\n"
	"  --cpus <list>                 where these threads stay, one after the other\n"
	"  --seconds <number>            for every single measurement, default 0.4\n"
	"  --dot <0 to 4>                how to multiply bytes, see kernels/dot.cl\n"
	"  --shape-one, --shape-planes, --shape-doubles <lanes x rows x width x quads, like 32x16x4x2>\n"
	"                                sets a shape and leaves out the search for it\n"
	"  --memory <MB>                 at most for the sums in between, default 256, and 1024 on cards with memory of their own\n"
	"  --separate                    treats every device like a card with memory of its own, with copies there and back\n"
	"  --no-doubles, --no-checks, --no-tuning, --no-products, --no-trajectories\n";

static std::vector<std::string> split_list(const std::string& s) {
	std::vector<std::string> r;
	for (std::size_t at = 0; at <= s.size();) {
		const std::size_t end = std::min(s.find(',', at), s.size());
		if (end > at) r.push_back(s.substr(at, end - at));
		at = end + 1;
	}
	return r;
}
template<class T> static std::vector<T> numbers(const std::string& s) {
	std::vector<T> r;
	for (const std::string& x : split_list(s)) r.push_back(T(std::strtoull(x.c_str(), nullptr, 10)));
	return r;
}
template<class T> static std::string joined(const std::vector<T>& v) {
	std::string s;
	for (const T& x : v) s += (s.empty() ? "" : ",") + std::to_string(x);
	return s;
}

static int run(int argc, char** argv) {
	std::string wanted, output = "posit-gpu-result.txt", note, only = "8.0,8.1,8.2,16.1,16.2,32.2";
	std::vector<int> cpus;
	Plan plan;
	Settings set;
	int dot = -1, memory = 0;
	bool list = false, quick = false, separate = false, doubles = true, checks = true, tuning = true, products = true, trajectories = true, one = false, planes = false, fp64 = false;
	for (int i = 1; i < argc; ++i) {
		const std::string a = argv[i];
		const auto value = [&]() -> std::string {
			if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); }
			return argv[++i];
		};
		const auto shape = [&](Shape& s, bool& given) {
			if (!parse(value(), s)) { std::fprintf(stderr, "%s: a shape looks like 32x16x4x2\n", a.c_str()); std::exit(2); }
			given = true;
		};
		if (a == "--list") list = true;
		else if (a == "--device") wanted = value();
		else if (a == "--output") output = value();
		else if (a == "--quick") quick = true;
		else if (a == "--note") note = value();
		else if (a == "--formats") only = value();
		else if (a == "--sizes") plan.sizes = numbers<std::size_t>(value());
		else if (a == "--counts") plan.counts = numbers<std::size_t>(value());
		else if (a == "--threads") plan.threads = numbers<int>(value());
		else if (a == "--cpus") cpus = numbers<int>(value());
		else if (a == "--seconds") plan.seconds = std::strtod(value().c_str(), nullptr);
		else if (a == "--dot") dot = std::atoi(value().c_str());
		else if (a == "--shape-one") shape(set.one_plane, one);
		else if (a == "--shape-planes") shape(set.planes, planes);
		else if (a == "--shape-doubles") shape(set.doubles, fp64);
		else if (a == "--memory") memory = std::atoi(value().c_str());
		else if (a == "--separate") separate = true;
		else if (a == "--no-doubles") doubles = false;
		else if (a == "--no-checks") checks = false;
		else if (a == "--no-tuning") tuning = false;
		else if (a == "--no-products") products = false;
		else if (a == "--no-trajectories") trajectories = false;
		else { std::fputs(usage, a == "--help" || a == "-h" ? stdout : stderr); return a == "--help" || a == "-h" ? 0 : 2; }
	}

	const std::vector<cl::Candidate> all = cl::candidates();
	if (all.empty()) { std::fprintf(stderr, "There is no OpenCL device. Is the driver of the graphics card installed, with OpenCL?\n"); return 3; }
	if (list) {
		for (std::size_t i = 0; i < all.size(); ++i) std::printf("%zu: %s, %u units, %s, on %s\n", i, all[i].name.c_str(), unsigned(all[i].units), (all[i].type & CL_DEVICE_TYPE_GPU) ? "graphics" : (all[i].type & CL_DEVICE_TYPE_CPU) ? "processor" : "other", all[i].platform_name.c_str());
		return 0;
	}
	const cl::Candidate* const chosen = cl::choose(all, wanted);
	if (chosen == nullptr) { std::fprintf(stderr, "No device is called \"%s\". --list shows them\n", wanted.c_str()); return 2; }

	const double begin = now();
	Report report(output);
	cl::Device device(*chosen);
	if (separate) device.shared = false;
	report.line("Posits on a graphics card: test 1");
	describe(device, *chosen, report);
	doubles = doubles && device.has("cl_khr_fp64");

	// the device decides what the command line left open
	const std::size_t most = std::size_t(device.info<cl_ulong>(CL_DEVICE_MAX_MEM_ALLOC_SIZE));
	set.memory = std::min(memory > 0 ? std::size_t(memory) << 20 : device.shared ? std::size_t(256) << 20 : std::size_t(1) << 30, most);
	if (plan.sizes.empty()) plan.sizes = quick ? std::vector<std::size_t>{ 256, 512 } : device.shared ? std::vector<std::size_t>{ 256, 512, 1024, 2048 } : std::vector<std::size_t>{ 256, 512, 1024, 2048, 4096 };
	if (plan.counts.empty()) plan.counts = quick ? std::vector<std::size_t>{ 10000 } : std::vector<std::size_t>{ 1000, 10000, 100000, 1000000 };
	if (plan.threads.empty()) { plan.threads = { 1 }; if (std::thread::hardware_concurrency() > 1) plan.threads.push_back(int(std::thread::hardware_concurrency())); }
	if (quick) plan.seconds = std::min(plan.seconds, 0.1);
	Team team(*std::max_element(plan.threads.begin(), plan.threads.end()), cpus);

	std::vector<std::unique_ptr<Format>> some;
	const std::vector<std::string> names = split_list(only);
	for (std::unique_ptr<Format>& f : formats(device)) if (std::find(names.begin(), names.end(), std::to_string(f->bits()) + "." + std::to_string(f->exponent_bits())) != names.end()) some.push_back(std::move(f));
	if (some.empty()) { std::fprintf(stderr, "--formats: none of the known ones\n"); return 2; }
	const std::string code = some[0]->processor_code();
	report.line("Processor  " + joined(plan.threads) + " threads, " + (code == "avx2" ? "the vector code of the library (AVX2)" : "scalar code: this compiler or processor has no AVX2 for the library, so the processor looks far slower than it is"));
	if (!note.empty()) report.line("Note       " + note);
	report.add(Json("settings").add("note", note).add("quick", quick).add("separate", separate).add("sizes", joined(plan.sizes)).add("counts", joined(plan.counts)).add("threads", joined(plan.threads)).add("bound_to", joined(cpus)).add("processor", code)
		.add("seconds", plan.seconds).add("memory", set.memory).add("wanted_dot", dot));

	// what works, and how fast
	set.dot = probe_dots(device, report, dot);
	const std::size_t preferred = cl::Program(device, "#define DOT 0\n#define PROBE 0\n" + kernels::dot + kernels::probe)["rate"].preferred(device);
	report.line(format_text("Groups     the driver prefers multiples of %zu items", preferred));
	if (device.has("cl_intel_required_subgroup_size") && device.has("cl_intel_subgroups")) {
		const cl::Program p(device, "#pragma OPENCL EXTENSION cl_intel_subgroups : enable\n__attribute__((intel_reqd_sub_group_size(16))) kernel __attribute__((reqd_work_group_size(16, 1, 1)))\n"
			"void probe(global const uint* a, global uint* b) { intel_sub_group_block_write(b, sub_group_broadcast(intel_sub_group_block_read(a), 3)); }\n", true);
		set.subgroups_of_16 = bool(p);
	}
	probe_transfers(device, report);

	// one engine: good shapes, checks, measurements
	Search search(device, set, team, report, preferred);
	Known known;
	const auto find = [&](unsigned bits, unsigned es) -> Format* { for (const auto& f : some) if (f->bits() == bits && f->exponent_bits() == es) return f.get(); return nullptr; };
	const double time_to_search = quick ? 5.0 : 25.0;
	const char* const about_checks = "Checks, bit by bit against the library: all kinds of operands, zero and NaR among them";
	if (!one) set.one_plane = search.first(Engine::planes);
	if (!planes) set.planes = search.first(Engine::planes);
	if (!fp64) set.doubles = search.first(Engine::doubles);
	report.line();
	if (tuning) {
		Format* const several = find(16, 1) ? find(16, 1) : find(16, 2) ? find(16, 2) : find(32, 2) ? find(32, 2) : find(8, 2) ? find(8, 2) : find(8, 1);
		if (products && !one && find(8, 0)) search.shape(*find(8, 0), Engine::planes, &Settings::one_plane, time_to_search);
		if (products && !planes && several) search.shape(*several, Engine::planes, &Settings::planes, time_to_search);
		if (products && several) search.settling(*several);
		if (trajectories) for (const auto& f : some) if (f->has_trajectories()) { search.trajectories(*f, 100000); break; }
	}
	report.add(Json("chosen").add("dot", dot_name(set.dot)).add("one_plane", set.one_plane.text()).add("planes", set.planes.text()).add("settle_lanes", set.settle_lanes).add("group", set.group));
	if (checks) {
		report.line();
		report.line(about_checks);
		for (const auto& f : some) {
			if (products) {
				f->open(set, Engine::planes); check_products(*f, Engine::planes, team, report, quick); f->close();
				// and with half the rows in a panel: then the last panel can be only half of a group of the kernel "pack"
				Settings narrow = set;
				for (Shape* const s : { &narrow.planes, &narrow.one_plane }) { s->rows = 8; s->blocks = false; }
				f->open(narrow, Engine::planes); check_products(*f, Engine::planes, team, report, true); f->close();
			}
			if (trajectories && f->has_trajectories()) { f->open_trajectories(set); check_trajectories(*f, team, report, quick); f->close_trajectories(); }
		}
	}
	if (products) {
		product_header(plan, report);
		for (const auto& f : some) measure_products(*f, Engine::planes, set, plan, team, report, known);
	}
	if (trajectories) {
		std::vector<Format*> with;
		for (const auto& f : some) if (f->has_trajectories()) with.push_back(f.get());
		if (!with.empty()) measure_trajectories(with, set, plan, team, report);
	}

	// Doubles come last: should a driver fail there, everything else is done and in the file
	report.line();
	probe_rates(device, report);
	if (products && doubles) {
		Format& typical = find(32, 2) ? *find(32, 2) : *some.back();
		if (tuning && !fp64) search.shape(typical, Engine::doubles, &Settings::doubles, time_to_search);
		report.add(Json("chosen").add("doubles", set.doubles.text()));
		if (checks) {
			report.line();
			report.line(about_checks);
			for (const auto& f : some) { f->open(set, Engine::doubles); check_products(*f, Engine::doubles, team, report, quick); f->close(); }
		}
		product_header(plan, report);
		for (const auto& f : some) measure_products(*f, Engine::doubles, set, plan, team, report, known);
	}

	report.line();
	report.line(report.failures() ? format_text("%zu FAILURES, see above: some results do not have the bits of the library", report.failures()) : std::string("All results have the bits of the library"));
	report.line(format_text("%.0f seconds. The results are in ", now() - begin) + (output.find_first_of("/\\") == std::string::npos ? output : std::string("the file that --output names")));
	report.add(Json("end").add("failures", report.failures()).add("seconds", now() - begin));
	return report.failures() ? 1 : 0;
}

int main(int argc, char** argv) {
	try { return run(argc, argv); }
	catch (const cl::Error& e) {
		std::fflush(stdout);
		std::fprintf(stderr, "%s\n", e.what());
		return 3;
	}
}
