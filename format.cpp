// format.cpp: a posit configuration for the interface in format.hpp. Compiled once for each, with POSIT_BITS, POSIT_ES
// and MAKE_FORMAT, the name of the function that makes the object
#include <algorithm>
#include <atomic>
#include <chrono>
#include <memory>
#include <random>
#include "format.hpp"
#include "lorenz.hpp"
#include "matmul.hpp"
#include "operands.hpp"

// whether the library multiplies matrices of 8 bits in integers, which is far faster than in floats or doubles
#if POSIT_BATCH_AVX2 && __has_include(<universal/number/posit/batch/integer_products.hpp>)
#define INTEGER_PRODUCTS 1
#else
#define INTEGER_PRODUCTS 0
#endif

namespace posit_cl {
namespace {

using Clock = std::chrono::steady_clock;
double seconds_since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

template<unsigned nbits, unsigned es>
class Configuration final : public Format {
	using P = posit<nbits, es>;
public:
	explicit Configuration(const cl::Device& d) : device(d) {}
	std::string name() const override { return "posit<" + std::to_string(nbits) + "," + std::to_string(es) + ">"; }
	unsigned bits() const override { return nbits; }
	unsigned exponent_bits() const override { return es; }
	std::string processor_code() const override {
#if POSIT_BATCH_AVX2
		if (posit_batch::available()) return "avx2";
#endif
		return "scalar";
	}

	// ----- matrix products
	void open(const Settings& s, Engine e) override { engine(e) = std::make_unique<Matmul<nbits, es>>(device, s, e); }
	void close() override {
		planes.reset(); doubles.reset(); m.reset();
		scratch_floats.reset(); scratch_doubles.reset();
	}
	void operands(std::size_t rows, std::size_t columns, std::size_t K, const std::string& kind, std::uint64_t seed) override {
		if (!m || m->a.size() != rows * K || m->b.size() != K * columns || m->out.size() != rows * columns) { m.reset(); m = std::make_unique<Matrices>(device, rows, columns, K); }
		m->rows = rows; m->columns = columns; m->K = K; m->done = 0;
		fill(m->host_a.data(), rows, K, false, kind, seed);
		fill(m->host_b.data(), columns, K, true, kind, seed);
	}
	double on_processor(Team& team, int threads, std::size_t rows) override {
		const auto t = Clock::now();
		multiply(team, threads, rows, m->expected.data());
		const double s = seconds_since(t);
		m->done = std::max(m->done, rows);
		return s;
	}
	std::size_t by_quire(Team& team) override {
		std::atomic<std::size_t> different{ 0 };
		team.share(team.size(), m->rows, [&](std::size_t i) {
			for (std::size_t j = 0; j < m->columns; ++j) {
				quire<P> q;
				for (std::size_t k = 0; k < m->K; ++k) q += quire_mul(m->host_a[i * m->K + k], m->host_b[k * m->columns + j]);
				const P r = quire_resolve(q);
				P& e = m->expected[i * m->columns + j];
				if (i < m->done && e.encoding() != r.encoding()) ++different;
				e = r;
			}
		});
		m->done = m->rows;
		return different;
	}
	bool has_finer() const override { return Matmul<nbits, es>::has_finer; }
	Run on_device(Engine e, bool stages, bool finer) override {
		Outlook outlook;
		outlook.finer = true;
		Run r;
		cl::Event up_a, up_b, down;
		std::copy(m->host_a.begin(), m->host_a.end(), m->a.fill());
		std::copy(m->host_b.begin(), m->host_b.end(), m->b.fill());
		const auto t = Clock::now();
		m->a.give(&up_a);
		m->b.give(&up_b);
		if (!device.events && stages) { device.finish(); r.upload = seconds_since(t); }
		(*engine(e))(m->rows, m->columns, m->K, m->a, m->b, m->out, &r.kernels, stages, finer ? &outlook : nullptr);
		const auto end = Clock::now();
		const P* out = m->out.take(&down);
		r.whole = seconds_since(t);
		if (device.events) { r.upload = up_a.seconds() + up_b.seconds(); r.download = down.seconds(); }
		else if (stages) r.download = seconds_since(end);
		r.compared = m->done * m->columns;
		for (std::size_t i = 0; i < r.compared; ++i) r.wrong += out[i].encoding() != m->expected[i].encoding();
		m->out.done();
		return r;
	}

	// ----- trajectories
	bool has_trajectories() const override { return nbits >= 16; }
	void open_trajectories(const Settings& s) override {
		if constexpr (nbits >= 16) { trajectories = std::make_unique<Trajectories<nbits, es>>(device, nbits <= 16); group = s.group; }
	}
	std::string arithmetic() const override { return trajectories && trajectories->floats() ? "floats" : "integers"; }
	void close_trajectories() override { trajectories.reset(); l.reset(); }
	void starts(std::size_t count) override {
		l.reset();
		l = std::make_unique<Starts>(device, count);
		for (std::size_t i = 0; i < count; ++i) { const State<P> s = start<P>(i); l->first[0][i] = s.x; l->first[1][i] = s.y; l->first[2][i] = s.z; }
	}
	double integrate_on_processor(Team& team, int threads, std::size_t count, int steps) override {
		if constexpr (nbits >= 16) {
			const std::size_t portion = std::clamp<std::size_t>(count / (16 * std::size_t(threads)) / 32 * 32, 32, 256);       // 32 are computed at a time
			for (int d = 0; d < 3; ++d) std::copy_n(l->first[d].begin(), count, l->expected[d].begin());
			const auto t = Clock::now();
			team.share(threads, (count + portion - 1) / portion, [&](std::size_t i) {
				const std::size_t at = i * portion;
				integrate_fastest(&l->expected[0][at], &l->expected[1][at], &l->expected[2][at], std::min(portion, count - at), steps);
			});
			const double s = seconds_since(t);
			l->done = count;
			return s;
		}
		else return (void)team, (void)threads, (void)count, (void)steps, 0.0;
	}
	Run integrate_on_device(int steps, int portion) override {
		Run r;
		if constexpr (nbits >= 16) {
			cl::Shared<P>* const v[3] = { &l->x, &l->y, &l->z };
			cl::Event up[3], down[3];
			for (int d = 0; d < 3; ++d) std::copy(l->first[d].begin(), l->first[d].end(), v[d]->fill());
			const auto t = Clock::now();
			for (int d = 0; d < 3; ++d) v[d]->give(&up[d]);
			if (!device.events) { device.finish(); r.upload = seconds_since(t); }
			r.kernels.device = r.kernels.multiply = (*trajectories)(l->x, l->y, l->z, l->first[0].size(), steps, portion, group);
			const auto end = Clock::now();
			const P* out[3];
			for (int d = 0; d < 3; ++d) out[d] = v[d]->take(&down[d]);
			r.whole = seconds_since(t);
			if (!device.events) r.download = seconds_since(end);
			else for (int d = 0; d < 3; ++d) { r.upload += up[d].seconds(); r.download += down[d].seconds(); }
			r.compared = l->done;
			for (std::size_t i = 0; i < l->done; ++i) {
				bool same = true;
				for (int d = 0; d < 3; ++d) same = same && out[d][i].encoding() == l->expected[d][i].encoding();
				r.wrong += !same;
			}
			for (int d = 0; d < 3; ++d) v[d]->done();
		}
		else (void)steps, (void)portion;
		return r;
	}
	std::size_t wrong_operations(Team& team, std::size_t pairs, std::uint64_t seed) override {
		std::atomic<std::size_t> wrong{ 0 };
		if constexpr (nbits >= 16) {
			cl::Shared<P> a(device, pairs), b(device, pairs), r(device, pairs);
			std::vector<P> x(pairs), y(pairs);
			std::mt19937_64 g(seed);
			std::normal_distribution<double> normal(0.0, 0.7);
			const std::uint64_t mask = ~0ull >> (64 - nbits);
			for (std::size_t i = 0; i < pairs; ++i) for (P* p : { &x[i], &y[i] }) {
				if (i % 2) *p = P(normal(g));
				else do p->setbits(g() & mask); while (p->isnar());          // the kernels know no NaR: there is no division
			}
			std::copy(x.begin(), x.end(), a.fill());
			std::copy(y.begin(), y.end(), b.fill());
			a.give(); b.give();
			cl::Kernel operation = trajectories->all()["operation"];
			for (int which = 0; which < 4; ++which) {
				operation.set(a, b, r, which);
				operation.run(device, { pairs });
				const P* z = r.take();
				constexpr std::size_t portion = 4096;
				team.share(team.size(), (pairs + portion - 1) / portion, [&](std::size_t n) {
					std::size_t here = 0;
					for (std::size_t i = n * portion; i < std::min(pairs, (n + 1) * portion); ++i) here += (which % 2 == 0 ? P(x[i] + y[i]) : P(x[i] * y[i])).encoding() != z[i].encoding();
					wrong += here;
				});
				r.done();
			}
		}
		else (void)team, (void)pairs, (void)seed;
		return wrong;
	}

private:
	struct Matrices {
		Matrices(const cl::Device& d, std::size_t rows_, std::size_t columns_, std::size_t K_)
			: rows(rows_), columns(columns_), K(K_), a(d, rows * K), b(d, K * columns), out(d, rows * columns), host_a(rows * K), host_b(K * columns), expected(rows * columns) {}
		std::size_t rows, columns, K, done = 0;               // the rows of "expected" that are computed
		cl::Shared<P> a, b, out;
		std::vector<P> host_a, host_b, expected, transposed;
	};
	struct Starts {
		Starts(const cl::Device& d, std::size_t n) : x(d, n), y(d, n), z(d, n) { for (int k = 0; k < 3; ++k) { first[k].resize(n); expected[k].resize(n); } }
		cl::Shared<P> x, y, z;
		std::vector<P> first[3], expected[3];
		std::size_t done = 0;
	};
	std::unique_ptr<Matmul<nbits, es>>& engine(Engine e) { return e == Engine::planes ? planes : doubles; }

	// The first rows of a b with the vector code of the library. One thread: matmul() as it is, but for the two cases below
	// where the parts it consists of can do better. More threads share the work of the classes that matmul() uses
	void multiply(Team& team, int threads, std::size_t rows, P* out) {
		const std::size_t columns = m->columns, K = m->K;
		const P *a = m->host_a.data(), *b = m->host_b.data();
#if POSIT_BATCH_AVX2
		if (posit_batch::available() && (threads > 1 || nbits == 32 || (nbits == 8 && !INTEGER_PRODUCTS))) {
			std::vector<posit_batch::extent> ranges_a(rows), ranges_b(K);
			const auto all = [&](std::vector<posit_batch::extent>& r, const P* x, std::size_t length) {
				const std::size_t portion = 16;
				team.share(threads, (r.size() + portion - 1) / portion, [&](std::size_t n) { for (std::size_t i = n * portion; i < std::min(r.size(), (n + 1) * portion); ++i) r[i] = posit_batch::extent_of(x + i * length, length); });
				posit_batch::extent whole;
				for (const posit_batch::extent& e : r) whole = posit_batch::join(whole, e);
				return whole;
			};
			const posit_batch::extent range_a = all(ranges_a, a, K), range_b = all(ranges_b, b, columns);
#if INTEGER_PRODUCTS
			if constexpr (nbits == 8) { if (multiply_integers(team, threads, rows, range_a, range_b, out)) return; }
#endif
			if constexpr (nbits == 8) {
				// Floats are twice as fast, and right in any case, because the library looks at the sums as well. matmul() takes
				// them only if they hold K times the product of the largest values, which normally distributed ones never
				// reach: from K = 650 on it would use doubles for posit<8, 0>
				if (posit_batch::exact<float>(range_a, range_b, std::max<std::size_t>(K / 4, 1))) { multiply_parts(team, threads, rows, range_a, range_b, scratch_floats, out); return; }
			}
			// with 32 bits every hundredth entry needs a column of b again, which is slow across the rows of a large matrix
			if (threads > 1 || nbits == 32) { multiply_parts(team, threads, rows, range_a, range_b, scratch_doubles, out); return; }
		}
#endif
		if (threads <= 1) posit_batch::matmul(rows, columns, K, a, b, out);
		else team.share(threads, rows, [&](std::size_t i) { posit_batch::matmul(1, columns, K, a + i * K, b, out + i * columns); });
	}
#if INTEGER_PRODUCTS
	// 8 bits on several threads: a few ranges of columns, each packed once, and blocks of rows. False if the values do not suit
	bool multiply_integers(Team& team, int threads, std::size_t rows, const posit_batch::extent& range_a, const posit_batch::extent& range_b, P* out) {
		using Part = posit_batch::integer_products<es, typename P::BlockType>;
		const std::size_t columns = m->columns, K = m->K, width = Part::Panel::width, panels = (columns + width - 1) / width;
		const std::size_t count = std::min(panels, std::size_t(threads) / 4 + 1), height = 32, blocks = (rows + height - 1) / height;
		std::vector<std::ptrdiff_t> a_row(rows), b_column(K), out_row(rows), step(std::max(K, columns));
		for (std::size_t i = 0; i < rows; ++i) { a_row[i] = std::ptrdiff_t(i * K); out_row[i] = std::ptrdiff_t(i * columns); }
		for (std::size_t k = 0; k < K; ++k) b_column[k] = std::ptrdiff_t(k * columns);
		for (std::size_t n = 0; n < step.size(); ++n) step[n] = std::ptrdiff_t(n);
		const auto first_column = [&](std::size_t n) { return std::min(columns, n * panels / count * width); };
		std::atomic<bool> suits{ true };
		std::vector<std::unique_ptr<Part>> parts(count);
		team.share(threads, count, [&](std::size_t n) {
			const std::size_t j = first_column(n);
			parts[n] = std::make_unique<Part>(posit_batch::operand<P>{ m->host_b.data(), step.data() + j, b_column.data() }, range_b, first_column(n + 1) - j, K, nullptr);
			if (!parts[n]->suits()) suits = false;
		});
		if (suits) team.share(threads, blocks * count, [&](std::size_t n) {
			const std::size_t part = n % count, i = n / count * height;
			if (!parts[part]->run(posit_batch::operand<P>{ m->host_a.data(), a_row.data() + i, step.data() }, range_a, std::min(height, rows - i), posit_batch::destination<P>{ out + first_column(part), out_row.data() + i, 1 }, nullptr)) suits = false;
		});
		return suits;
	}
#endif
#if POSIT_BATCH_AVX2
	template<class Real>
	void multiply_parts(Team& team, int threads, std::size_t rows, const posit_batch::extent& range_a, const posit_batch::extent& range_b, std::unique_ptr<posit_batch::buffer<Real>>& scratch, P* out) {
		using Part = posit_batch::products<nbits, es, typename P::BlockType, Real>;
		const std::size_t columns = m->columns, K = m->K;
		const P *a = m->host_a.data(), *b = m->host_b.data();
		if (!scratch || scratch_size < rows * K) { scratch_floats.reset(); scratch_doubles.reset(); scratch = std::make_unique<posit_batch::buffer<Real>>(rows * K); scratch_size = rows * K; }
		Real* const x = scratch->data();
		std::vector<std::ptrdiff_t> a_row(rows), out_row(rows), b_row(columns), step(K);
		for (std::size_t i = 0; i < rows; ++i) { a_row[i] = std::ptrdiff_t(i * K); out_row[i] = std::ptrdiff_t(i * columns); }
		for (std::size_t j = 0; j < columns; ++j) b_row[j] = std::ptrdiff_t(j * K);
		for (std::size_t k = 0; k < K; ++k) step[k] = std::ptrdiff_t(k);
		// b by columns
		constexpr std::size_t square = 32;
		m->transposed.resize(K * columns);
		P* const c = m->transposed.data();
		team.share(threads, (columns + square - 1) / square, [&](std::size_t n) {
			for (std::size_t k0 = 0; k0 < K; k0 += square) for (std::size_t j = n * square; j < std::min(columns, (n + 1) * square); ++j) for (std::size_t k = k0; k < std::min(K, k0 + square); ++k) c[j * K + k] = b[k * columns + j];
		});
		team.share(threads, (rows + 15) / 16, [&](std::size_t n) { for (std::size_t i = n * 16; i < std::min(rows, (n + 1) * 16); ++i) posit_batch::decode(a + i * K, K, x + i * K); });
		// every part is a range of columns, packed once; then the threads take blocks of rows of a part
		const std::size_t width = Part::width, panels = (columns + width - 1) / width, count = std::min(panels, threads > 1 ? std::size_t(threads) : std::size_t(1)), height = 64;
		const auto first_column = [&](std::size_t n) { return std::min(columns, n * panels / count * width); };
		std::vector<std::unique_ptr<Part>> parts(count);
		team.share(threads, count, [&](std::size_t n) {
			const std::size_t j = first_column(n);
			parts[n] = std::make_unique<Part>(posit_batch::operand<P>{ c, b_row.data() + j, step.data() }, range_b, first_column(n + 1) - j, K);
		});
		const std::size_t blocks = (rows + height - 1) / height;
		team.share(threads, blocks * count, [&](std::size_t n) {
			const std::size_t part = n % count, i = n / count * height;
			parts[part]->run({ x, a_row.data(), step.data() }, range_a, i, std::min(rows, i + height), { out + first_column(part), out_row.data(), 1 });
		});
	}
	std::size_t scratch_size = 0;
	std::unique_ptr<posit_batch::buffer<float>> scratch_floats;
	std::unique_ptr<posit_batch::buffer<double>> scratch_doubles;
#else
	std::unique_ptr<int> scratch_floats, scratch_doubles;
#endif

	const cl::Device& device;
	std::unique_ptr<Matmul<nbits, es>> planes, doubles;
	std::unique_ptr<Matrices> m;
	std::unique_ptr<Trajectories<nbits, es>> trajectories;
	std::unique_ptr<Starts> l;
	std::size_t group = 0;
};

} // namespace

std::unique_ptr<Format> MAKE_FORMAT(const cl::Device& d) { return std::make_unique<Configuration<POSIT_BITS, POSIT_ES>>(d); }

} // namespace posit_cl
