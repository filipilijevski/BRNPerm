#include "brnperm/correlation.hpp"
#include "brnperm/deterministic_rng.hpp"
#include "brnperm/permutation_test.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

namespace {

double now_seconds() {
  using clock = std::chrono::steady_clock;
  const auto t = clock::now().time_since_epoch();
  return std::chrono::duration<double>(t).count();
}

double rand_unit(brnperm::SplitMix64& rng) {
  const std::uint32_t x = rng.next_u32();
  const double u = (static_cast<double>(x) + 0.5) / 4294967296.0;
  return 2.0 * u - 1.0;
}

void usage() {
  std::cout << "brnperm_bench\n";
  std::cout << "Usage:\n";
  std::cout << "  brnperm_bench [--quick]\n";
  std::cout << "\n";
  std::cout << "Benchmarks:\n";
  std::cout << "  1) dot_contiguous for n in {16,32,64}\n";
  std::cout << "  2) dot_perm_gather for n in {16,32,64}\n";
  std::cout << "  3) permutation_test loop throughput (edges/sec)\n";
}

}  // namespace

int main(int argc, char** argv) {
  bool quick = false;

  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
      usage();
      return 0;
    }
    if (std::strcmp(argv[i], "--quick") == 0) {
      quick = true;
    }
  }

  const std::uint64_t seed = 123;
  brnperm::SplitMix64 rng(seed);

  const std::size_t dot_iters = quick ? 2000000 : 20000000;
  const std::size_t perm_iters = quick ? 2000000 : 20000000;

  std::cout << "brnperm_bench\n";
  std::cout << "seed=" << seed << " quick=" << (quick ? "1" : "0") << "\n\n";

  // dot_contiguous benchmarks
  for (std::size_t n : {16U, 32U, 64U}) {
    std::vector<double> a(n);
    std::vector<double> b(n);

    for (std::size_t i = 0; i < n; ++i) {
      a[i] = rand_unit(rng);
      b[i] = rand_unit(rng);
    }

    // volatile sink prevents compiler from optimizing loop away
    volatile double sink = 0.0;

    const double t0 = now_seconds();
    for (std::size_t it = 0; it < dot_iters; ++it) {
      const double v = brnperm::dot_contiguous(a.data(), b.data(), n);
      sink = sink + v;
    }
    const double t1 = now_seconds();

    const double secs = t1 - t0;
    const double ops = static_cast<double>(dot_iters);
    std::cout << "dot_contiguous n=" << n
              << " iters=" << dot_iters
              << " secs=" << secs
              << " dots_per_sec=" << (ops / secs)
              << " checksum=" << sink << "\n";
  }

  std::cout << "\n";

  // dot_perm_gather benchmarks
  for (std::size_t n : {16U, 32U, 64U}) {
    std::vector<double> a(n);
    std::vector<double> b(n);
    std::vector<std::uint32_t> perm(n);

    for (std::size_t i = 0; i < n; ++i) {
      a[i] = rand_unit(rng);
      b[i] = rand_unit(rng);
      perm[i] = static_cast<std::uint32_t>(i);
    }

    brnperm::shuffle_inplace(perm.data(), static_cast<std::uint32_t>(n), rng);

    volatile double sink = 0.0;

    const double t0 = now_seconds();
    for (std::size_t it = 0; it < perm_iters; ++it) {
      const double v = brnperm::dot_perm_gather(a.data(), b.data(), perm.data(), n);
      sink = sink + v;
    }
    const double t1 = now_seconds();

    const double secs = t1 - t0;
    const double ops = static_cast<double>(perm_iters);
    std::cout << "dot_perm_gather n=" << n
              << " iters=" << perm_iters
              << " secs=" << secs
              << " dots_per_sec=" << (ops / secs)
              << " checksum=" << sink << "\n";
  }

  std::cout << "\n";

  // permutation loop throughput benchmark
  const std::size_t rows = quick ? 512 : 2048;
  const std::size_t cols = 64;
  const std::size_t num_edges = quick ? 5000 : 20000;
  const std::uint32_t K = quick ? 50 : 200;
  const std::uint64_t perm_seed = 999;

  std::vector<double> A(rows * cols);
  for (std::size_t i = 0; i < rows * cols; ++i) {
    A[i] = rand_unit(rng);
  }

  std::vector<double> Z(rows * cols);
  brnperm::center_and_normalize_rows(A.data(), rows, cols, Z.data());

  std::vector<std::uint32_t> edges_i(num_edges);
  std::vector<std::uint32_t> edges_j(num_edges);

  for (std::size_t e = 0; e < num_edges; ++e) {
    const std::uint32_t i = brnperm::rand_bounded(rng, static_cast<std::uint32_t>(rows));
    std::uint32_t j = brnperm::rand_bounded(rng, static_cast<std::uint32_t>(rows));
    if (j == i) {
      j = (j + 1U) % static_cast<std::uint32_t>(rows);
    }
    edges_i[e] = i;
    edges_j[e] = j;
  }

  std::vector<double> r_obs(num_edges, 0.0);
  std::vector<std::uint32_t> exceed(num_edges, 0U);
  std::vector<double> p_values(num_edges, 0.0);
  std::vector<std::uint32_t> perm(cols, 0U);

  const double t0 = now_seconds();
  brnperm::permutation_test_pearson_candidates_into(
      Z.data(), rows, cols,
      edges_i.data(), edges_j.data(), num_edges,
      K, perm_seed, brnperm::TailMode::OneSidedPositive,
      perm.data(),
      r_obs.data(), exceed.data(), p_values.data());
  const double t1 = now_seconds();

  const double secs = t1 - t0;
  const double total_edges = static_cast<double>(K) * static_cast<double>(num_edges);
  const double edges_per_sec = total_edges / secs;

  double p_sum = 0.0;
  for (std::size_t e = 0; e < num_edges; ++e) {
    p_sum += p_values[e];
  }

  std::cout << "perm_loop rows=" << rows
            << " cols=" << cols
            << " edges=" << num_edges
            << " K=" << K
            << " secs=" << secs
            << " edges_per_sec=" << edges_per_sec
            << " p_sum=" << p_sum << "\n";

  return 0;
}
