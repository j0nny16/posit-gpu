#pragma once
// lorenz.hpp: many independent trajectories of the Lorenz system, on an OpenCL device and on the processor
//
// The system, its variables and the order of the operations are those of bench/lorenz/lorenz.hpp in the project:
// classical Runge-Kutta steps with 37 additions and 35 products, every one rounded to the posit
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <string>
#include <vector>
#include <universal/number/posit/batch.hpp>
#include <universal/number/posit/unpacked.hpp>
#include "common/cl.hpp"
#include "kernels.hpp"
#include "matmul.hpp"

namespace posit_cl {

constexpr int operations_per_step = 72;

template<class P>
struct Lorenz {
	P a, b, c, one, two, h, h2, h6;
	Lorenz() {
		const double rho = 28.0, step = 0.01 * rho;
		a = P(10.0 / rho); b = P(1.0 / rho); c = P(8.0 / 3.0 / rho);
		one = P(1.0); two = P(2.0);
		h = P(step); h2 = P(step / 2.0); h6 = P(step / 6.0);
	}
};
template<class P> struct State { P x, y, z; };

// trajectory i starts near the point of the project's benchmark
template<class P>
State<P> start(std::size_t i) {
	const double u = double(i % 1009) / 1009.0, v = double(i / 1009 % 1013) / 1013.0, w = double(i * 7 % 997) / 997.0;
	if (i == 0) return { P(-0.1754), P(-0.1279), P(0.8911) };
	return { P(-0.1754 + 0.25 * (u - 0.5)), P(-0.1279 + 0.25 * (v - 0.5)), P(0.8911 + 0.25 * (w - 0.5)) };
}

template<class P>
inline State<P> rates(const State<P>& s, const Lorenz<P>& m) { return { m.a * (s.y - s.x), s.x * (m.one - s.z) - m.b * s.y, s.x * s.y - m.c * s.z }; }
template<class P>
inline State<P> advance(const State<P>& s, const P& w, const State<P>& k) { return { s.x + w * k.x, s.y + w * k.y, s.z + w * k.z }; }
template<class P>
inline State<P> step(const State<P>& s, const Lorenz<P>& m) {
	const State<P> k1 = rates(s, m), k2 = rates(advance(s, m.h2, k1), m), k3 = rates(advance(s, m.h2, k2), m), k4 = rates(advance(s, m.h, k3), m);
	return { s.x + m.h6 * ((k1.x + k4.x) + m.two * (k2.x + k3.x)), s.y + m.h6 * ((k1.y + k4.y) + m.two * (k2.y + k3.y)), s.z + m.h6 * ((k1.z + k4.z) + m.two * (k2.z + k3.z)) };
}

// The processor, with the operators of the library, one trajectory after the other
template<class P>
void integrate(P* x, P* y, P* z, std::size_t count, int steps) {
	const Lorenz<P> m;
	for (std::size_t i = 0; i < count; ++i) {
		State<P> s{ x[i], y[i], z[i] };
		for (int n = 0; n < steps; ++n) s = step(s, m);
		x[i] = s.x; y[i] = s.y; z[i] = s.z;
	}
}

// The processor, with the operations of the library on arrays: "width" trajectories at a time, which fit the first cache
template<class P>
void integrate_arrays(P* xs, P* ys, P* zs, std::size_t count, int steps) {
	namespace batch = sw::universal::posit_batch;
	constexpr std::size_t width = 256;
	const Lorenz<P> m;
	std::vector<P> memory(17 * width);
	P* t[17];
	for (std::size_t i = 0; i < 17; ++i) t[i] = memory.data() + i * width;
	P *u = t[15], *v = t[16];
	for (std::size_t at = 0; at < count; at += width) {
		const std::size_t n = std::min(width, count - at);
		P* s[3] = { xs + at, ys + at, zs + at };
		const auto derive = [&](P* const* p, P* const* k) {
			batch::sub(n, p[1], p[0], u); batch::mul(n, u, m.a, k[0]);
			batch::sub(n, p[2], m.one, u); batch::mul(n, u, p[0], u); batch::mul(n, p[1], m.b, v); batch::add(n, u, v, u);
			for (std::size_t i = 0; i < n; ++i) k[1][i] = -u[i];             // x (1 - z) - b y = -(x (z - 1) + b y)
			batch::mul(n, p[0], p[1], u); batch::mul(n, p[2], m.c, v); batch::sub(n, u, v, k[2]);
		};
		const auto move = [&](const P& w, P* const* k, P* const* p) { for (int d = 0; d < 3; ++d) { batch::mul(n, k[d], w, u); batch::add(n, u, s[d], p[d]); } };
		P* const* k1 = t; P* const* k2 = t + 3; P* const* k3 = t + 6; P* const* k4 = t + 9; P* const* p = t + 12;
		for (int i = 0; i < steps; ++i) {
			derive(s, k1); move(m.h2, k1, p);
			derive(p, k2); move(m.h2, k2, p);
			derive(p, k3); move(m.h, k3, p);
			derive(p, k4);
			for (int d = 0; d < 3; ++d) {
				batch::add(n, k1[d], k4[d], u); batch::add(n, k2[d], k3[d], v); batch::mul(n, v, m.two, v);
				batch::add(n, u, v, u); batch::mul(n, u, m.h6, u); batch::add(n, s[d], u, s[d]);
			}
		}
	}
}

// The processor, one trajectory after the other, with the values unpacked: doubles that are rounded to the posit after
// every operation
template<class P>
void integrate_unpacked(P* x, P* y, P* z, std::size_t count, int steps) {
	using Real = sw::universal::unpacked<P>;
	const Lorenz<Real> m;
	for (std::size_t i = 0; i < count; ++i) {
		State<Real> s{ Real(x[i]), Real(y[i]), Real(z[i]) };
		for (int n = 0; n < steps; ++n) s = step(s, m);
		x[i] = P(s.x); y[i] = P(s.y); z[i] = P(s.z);
	}
}

#if POSIT_BATCH_AVX2
// Floats, or doubles, that are posits: what kernels/lorenz.cl does, for the processor. "far" collects the longest regime
// of a step; the steps of a lane that met zero or a posit far from 1 are repeated with the operators
template<class P> struct Lanes;
template<unsigned es, class bt> struct Lanes<posit<16, es, bt>> {
	using V = __m256;
	using Real = float;
	static constexpr std::size_t size = 8;
	static constexpr int fraction = 13 - int(es);
	POSIT_AVX2_INLINE static V load(const float* p) { return _mm256_loadu_ps(p); }
	POSIT_AVX2_INLINE static void store(float* p, V v) { _mm256_storeu_ps(p, v); }
	POSIT_AVX2_INLINE static V all(float v) { return _mm256_set1_ps(v); }
	POSIT_AVX2_INLINE static V add(V x, V y) { return _mm256_add_ps(x, y); }
	POSIT_AVX2_INLINE static V sub(V x, V y) { return _mm256_sub_ps(x, y); }
	POSIT_AVX2_INLINE static V mul(V x, V y) { return _mm256_mul_ps(x, y); }
	POSIT_AVX2_INLINE static V fma(V x, V y, V z) { return _mm256_fmadd_ps(x, y, z); }
	POSIT_AVX2_INLINE static V grid(V s, __m256i& far) {
		const __m256i e = _mm256_and_si256(_mm256_castps_si256(s), _mm256_set1_epi32(0x7f800000));
		const __m256i taken = _mm256_abs_epi32(_mm256_srai_epi32(_mm256_sub_epi32(e, _mm256_set1_epi32(0x3f400000)), int(es)));
		far = _mm256_max_epi32(far, taken);
		return _mm256_castsi256_ps(_mm256_add_epi32(_mm256_add_epi32(e, taken), _mm256_set1_epi32((23 - fraction) << 23)));
	}
	POSIT_AVX2_INLINE static __m256i too_far(__m256i far) { return _mm256_cmpgt_epi32(far, _mm256_set1_epi32((fraction << 23) - 1)); }
};
template<class bt> struct Lanes<posit<32, 2, bt>> {
	using V = __m256d;
	using Real = double;
	static constexpr std::size_t size = 4;
	static constexpr int fraction = 27;
	POSIT_AVX2_INLINE static V load(const double* p) { return _mm256_loadu_pd(p); }
	POSIT_AVX2_INLINE static void store(double* p, V v) { _mm256_storeu_pd(p, v); }
	POSIT_AVX2_INLINE static V all(double v) { return _mm256_set1_pd(v); }
	POSIT_AVX2_INLINE static V add(V x, V y) { return _mm256_add_pd(x, y); }
	POSIT_AVX2_INLINE static V sub(V x, V y) { return _mm256_sub_pd(x, y); }
	POSIT_AVX2_INLINE static V mul(V x, V y) { return _mm256_mul_pd(x, y); }
	POSIT_AVX2_INLINE static V fma(V x, V y, V z) { return _mm256_fmadd_pd(x, y, z); }
	// the exponents are in the upper halves of the doubles, and the lower halves stay zero
	POSIT_AVX2_INLINE static __m256i upper(unsigned v) { return _mm256_set1_epi64x(static_cast<long long>(static_cast<unsigned long long>(v) << 32)); }
	POSIT_AVX2_INLINE static V grid(V s, __m256i& far) {
		const __m256i e = _mm256_and_si256(_mm256_castpd_si256(s), upper(0x7ff00000u));
		const __m256i taken = _mm256_abs_epi32(_mm256_srai_epi32(_mm256_sub_epi32(e, upper(0x3fe80000u)), 2));
		far = _mm256_max_epi32(far, taken);
		return _mm256_castsi256_pd(_mm256_add_epi32(_mm256_add_epi32(e, taken), upper((52u - fraction) << 20)));
	}
	POSIT_AVX2_INLINE static __m256i too_far(__m256i far) { return _mm256_shuffle_epi32(_mm256_cmpgt_epi32(far, upper((unsigned(fraction) << 20) - 1u)), 0xf5); }
};

// Four vectors as one number. Every operation waits for the one before it, about twenty cycles; four independent
// groups fill that time
constexpr int groups = 4;
template<class P>
struct Several {
	using L = Lanes<P>;
	using Real = typename L::Real;
	struct V { typename L::V v[groups]; };
	struct Far { __m256i v[groups]; };
	static constexpr std::size_t size = L::size * groups;
	POSIT_AVX2_INLINE static V load(const Real* p) { V r; for (int g = 0; g < groups; ++g) r.v[g] = L::load(p + std::size_t(g) * L::size); return r; }
	POSIT_AVX2_INLINE static void store(Real* p, const V& v) { for (int g = 0; g < groups; ++g) L::store(p + std::size_t(g) * L::size, v.v[g]); }
	POSIT_AVX2_INLINE static V all(Real v) { V r; for (int g = 0; g < groups; ++g) r.v[g] = L::all(v); return r; }
	POSIT_AVX2_INLINE static V add(const V& x, const V& y, Far& far) {
		V r;
		for (int g = 0; g < groups; ++g) { const auto s = L::add(x.v[g], y.v[g]), m = L::grid(s, far.v[g]); r.v[g] = L::sub(L::add(s, m), m); }
		return r;
	}
	POSIT_AVX2_INLINE static V sub(const V& x, const V& y, Far& far) {
		V r;
		for (int g = 0; g < groups; ++g) { const auto s = L::sub(x.v[g], y.v[g]), m = L::grid(s, far.v[g]); r.v[g] = L::sub(L::add(s, m), m); }
		return r;
	}
	POSIT_AVX2_INLINE static V mul(const V& x, const V& y, Far& far) {
		V r;
		for (int g = 0; g < groups; ++g) { const auto m = L::grid(L::mul(x.v[g], y.v[g]), far.v[g]); r.v[g] = L::sub(L::fma(x.v[g], y.v[g], m), m); }
		return r;
	}
};

template<class P>
POSIT_AVX2 void integrate_vectors(P* xs, P* ys, P* zs, std::size_t count, int steps) {
	using L = Several<P>;
	using V = typename L::V;
	using Real = typename L::Real;
	constexpr std::size_t size = L::size;
	const Lorenz<P> m;
	const V a = L::all(Real(double(m.a))), b = L::all(Real(double(m.b))), c = L::all(Real(double(m.c))), one = L::all(Real(1)), two = L::all(Real(2)),
	        h = L::all(Real(double(m.h))), h2 = L::all(Real(double(m.h2))), h6 = L::all(Real(double(m.h6)));
	for (std::size_t at = 0; at < count; at += size) {
		alignas(32) Real in[3][size] = {}, out[3][size];
		const std::size_t n = std::min(size, count - at);
		for (std::size_t i = 0; i < size; ++i) { const std::size_t k = at + (i < n ? i : 0); in[0][i] = Real(double(xs[k])); in[1][i] = Real(double(ys[k])); in[2][i] = Real(double(zs[k])); }
		V x = L::load(in[0]), y = L::load(in[1]), z = L::load(in[2]);
		for (int i = 0; i < steps; ++i) {
			typename L::Far far;
			for (int g = 0; g < groups; ++g) far.v[g] = _mm256_setzero_si256();
#define RATES(k, X, Y, Z) const V k##x = L::mul(a, L::sub(Y, X, far), far), k##y = L::sub(L::mul(X, L::sub(one, Z, far), far), L::mul(b, Y, far), far), \
			k##z = L::sub(L::mul(X, Y, far), L::mul(c, Z, far), far);
#define MOVED(p, w, k) const V p##x = L::add(x, L::mul(w, k##x, far), far), p##y = L::add(y, L::mul(w, k##y, far), far), p##z = L::add(z, L::mul(w, k##z, far), far);
#define LAST(d) L::add(d, L::mul(h6, L::add(L::add(k1##d, k4##d, far), L::mul(two, L::add(k2##d, k3##d, far), far), far), far), far)
			RATES(k1, x, y, z)
			MOVED(p1, h2, k1)
			RATES(k2, p1x, p1y, p1z)
			MOVED(p2, h2, k2)
			RATES(k3, p2x, p2y, p2z)
			MOVED(p3, h, k3)
			RATES(k4, p3x, p3y, p3z)
			V u = LAST(x), v = LAST(y), w = LAST(z);
#undef RATES
#undef MOVED
#undef LAST
			__m256i again[groups], any = _mm256_setzero_si256();
			for (int g = 0; g < groups; ++g) { again[g] = L::L::too_far(far.v[g]); any = _mm256_or_si256(any, again[g]); }
			if (!_mm256_testz_si256(any, any)) [[unlikely]] {
				L::store(in[0], x); L::store(in[1], y); L::store(in[2], z);
				L::store(out[0], u); L::store(out[1], v); L::store(out[2], w);
				for (std::size_t l = 0; l < size; ++l) {
					const int mask = _mm256_movemask_epi8(again[l / L::L::size]);
					if ((mask >> (l % L::L::size * sizeof(Real)) & 1) == 0) continue;
					const State<P> s = step(State<P>{ P(double(in[0][l])), P(double(in[1][l])), P(double(in[2][l])) }, m);
					out[0][l] = Real(double(s.x)); out[1][l] = Real(double(s.y)); out[2][l] = Real(double(s.z));
				}
				u = L::load(out[0]); v = L::load(out[1]); w = L::load(out[2]);
			}
			x = u; y = v; z = w;
		}
		L::store(out[0], x); L::store(out[1], y); L::store(out[2], z);
		for (std::size_t i = 0; i < n; ++i) { xs[at + i] = P(double(out[0][i])); ys[at + i] = P(double(out[1][i])); zs[at + i] = P(double(out[2][i])); }
	}
}
#endif

// the fastest of these that this processor runs
template<class P>
const char* integrate_fastest(P* x, P* y, P* z, std::size_t count, int steps) {
#if POSIT_BATCH_AVX2
	if (sw::universal::posit_batch::available()) { integrate_vectors(x, y, z, count, steps); return "avx2"; }
#endif
	integrate_unpacked(x, y, z, count, steps);
	return "scalar";
}

// The device
template<unsigned nbits, unsigned es>
class Trajectories {
public:
	using Posit = posit<nbits, es>;
	// floats: where they do for this configuration. Not every driver has their fused multiply-add; integers always work
	Trajectories(const cl::Device& d, bool floats) : device(d), program(d, source(floats), floats), in_floats(floats && program) {
		if (!program) program = cl::Program(d, source(false));
		run_ = program["trajectories"];
	}
	bool floats() const { return in_floats; }
	// "steps" steps for all; a kernel does "portion" of them, so that none takes long. Returns the seconds of the kernels
	double operator()(const cl::Shared<Posit>& x, const cl::Shared<Posit>& y, const cl::Shared<Posit>& z, std::size_t count, int steps, int portion, std::size_t group = 0) {
		const Lorenz<Posit> m;
		const auto code = [](const Posit& p) { return cl_uint(p.encoding()); };
		std::vector<cl::Event> events;
		const auto start = std::chrono::steady_clock::now();
		const std::size_t size = group ? group : 64;
		for (int done = 0; done < steps; done += portion) {
			run_.set(x, y, z, count, std::min(portion, steps - done), code(m.a), code(m.b), code(m.c), code(m.one), code(m.two), code(m.h), code(m.h2), code(m.h6));
			events.push_back(run_.run(device, { (count + size - 1) / size * size }, group ? std::vector<std::size_t>{ group } : std::vector<std::size_t>{}));
		}
		if (!device.events) {
			device.finish();
			return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
		}
		double t = 0.0;
		for (const cl::Event& e : events) t += e.seconds();
		return t;
	}
	const cl::Program& all() const { return program; }
private:
	static std::string source(bool floats) { return configuration_definitions(nbits, es) + define("FLOATS", floats ? 1 : 0) + kernels::posit + kernels::lorenz; }
	const cl::Device& device;
	cl::Program program;
	bool in_floats;
	cl::Kernel run_;
};

} // namespace posit_cl
