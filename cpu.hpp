#pragma once
// cpu.hpp: threads for the processor's side of the comparison
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <thread>
#include <vector>
#include "common/system.hpp"

namespace posit_cl {

// Threads that wait for work; the calling thread is number 0. After some work they keep looking for more for a moment,
// so that short tasks do not pay for waking them up, and then they sleep
class Team {
public:
	// cpus: where the threads stay, one after the other, or empty
	Team(int size, const std::vector<int>& cpus) {
		if (!cpus.empty()) stay_on(cpus[0]);
		for (int t = 1; t < size; ++t) threads.emplace_back([this, t, cpus] {
			if (!cpus.empty()) stay_on(cpus[std::size_t(t) % cpus.size()]);
			work(t);
		});
	}
	~Team() {
		stop = true;
		wake();
		for (std::thread& t : threads) t.join();
	}
	Team(const Team&) = delete;
	Team& operator=(const Team&) = delete;
	int size() const { return int(threads.size()) + 1; }

	// f(t) on the threads t < n
	void run(int n, const std::function<void(int)>& f) {
		if (n <= 1 || threads.empty()) { f(0); return; }
		job = &f;
		members = n;
		busy.store(int(threads.size()), std::memory_order_relaxed);
		wake();
		f(0);
		while (busy.load(std::memory_order_acquire) != 0) std::this_thread::yield();
	}
	// f(i) for all i < count on n threads; whoever is done takes the next one
	template<class F> void share(int n, std::size_t count, F&& f) {
		std::atomic<std::size_t> next{ 0 };
		run(n, [&](int) { for (std::size_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < count;) f(i); });
	}

private:
	void wake() { round.fetch_add(1, std::memory_order_release); round.notify_all(); }
	void work(int t) {
		std::uint64_t seen = 0;
		for (;;) {
			const auto since = std::chrono::steady_clock::now();
			while (round.load(std::memory_order_acquire) == seen) {
				if (std::chrono::steady_clock::now() - since > std::chrono::microseconds(200)) round.wait(seen, std::memory_order_acquire);
			}
			++seen;
			if (stop) return;
			if (t < members) (*job)(t);
			busy.fetch_sub(1, std::memory_order_release);
		}
	}
	std::vector<std::thread> threads;
	const std::function<void(int)>* job = nullptr;
	int members = 0;
	std::atomic<int> busy{ 0 };
	std::atomic<bool> stop{ false };
	std::atomic<std::uint64_t> round{ 0 };
};

} // namespace posit_cl
