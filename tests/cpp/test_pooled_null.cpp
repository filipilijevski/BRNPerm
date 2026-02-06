#include "brnperm/correlation.hpp"
#include "brnperm/deterministic_rng.hpp"
#include "brnperm/multiple_testing.hpp"
#include "brnperm/permutation_test.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {

double dot_perm_gather_ref(const double* a, const double* b,
                           const std::uint32_t* perm, std::size_t n) {
  double acc = 0.0;
  for (std::size_t k = 0; k < n; ++k) {
    acc += a[k] * b[perm[k]];
  }
  return acc;
}

}  // namespace

TEST_CASE("pooled_null_histogram one-sided matches reference exactly") {
  const std::size_t rows = 3;
  const std::size_t cols = 5;

  const double A[rows * cols] = {
      1, 2, 3, 4, 5,
      2, 4, 6, 8, 10,
      5, 4, 3, 2, 1,
  };

  std::vector<double> Z(rows * cols);
  brnperm::center_and_normalize_rows(A, rows, cols, Z.data());

  const std::uint32_t edges_i[3] = {0, 0, 1};
  const std::uint32_t edges_j[3] = {1, 2, 2};
  const std::size_t num_edges = 3;

  const std::uint32_t K = 200;
  const std::uint64_t seed = 123;

  const std::uint32_t num_bins = 101;
  const auto spec = brnperm::histogram_spec(brnperm::TailMode::OneSidedPositive, num_bins);

  std::vector<double> r_obs(num_edges);
  std::vector<std::uint64_t> hist(num_bins, 0ULL);
  std::vector<std::uint32_t> perm(cols);

  const std::size_t thread_len = brnperm::pooled_null_histogram_thread_buf_len(num_bins);
  std::vector<std::uint64_t> hist_thread(thread_len, 0ULL);

  brnperm::pooled_null_histogram_pearson_candidates_into(
      Z.data(), rows, cols,
      edges_i, edges_j, num_edges,
      K, seed, brnperm::TailMode::OneSidedPositive,
      perm.data(),
      num_bins,
      hist_thread.data(),
      hist.data(),
      r_obs.data());

  // reference
  std::vector<std::uint64_t> hist_ref(num_bins, 0ULL);

  std::vector<std::uint32_t> perm_ref(cols);
  brnperm::fill_identity_permutation(perm_ref.data(), static_cast<std::uint32_t>(cols));
  brnperm::SplitMix64 rng(seed);

  for (std::uint32_t k = 0; k < K; ++k) {
    brnperm::shuffle_inplace(perm_ref.data(), static_cast<std::uint32_t>(cols), rng);

    for (std::size_t e = 0; e < num_edges; ++e) {
      const std::size_t i = static_cast<std::size_t>(edges_i[e]);
      const std::size_t j = static_cast<std::size_t>(edges_j[e]);

      const double r_perm = dot_perm_gather_ref(
          Z.data() + i * cols, Z.data() + j * cols, perm_ref.data(), cols);

      const std::uint32_t bin = brnperm::histogram_bin_index_sample(r_perm, spec);
      hist_ref[bin] += 1ULL;
    }
  }

  REQUIRE(hist == hist_ref);

  // pooled count equals K * num_edges.
  std::uint64_t sum = 0ULL;
  for (std::uint32_t b = 0; b < num_bins; ++b) {
    sum += hist[b];
  }
  REQUIRE(sum == static_cast<std::uint64_t>(K) * static_cast<std::uint64_t>(num_edges));
}

TEST_CASE("pooled_null_histogram two-sided matches reference exactly") {
  const std::size_t rows = 3;
  const std::size_t cols = 5;

  const double A[rows * cols] = {
      1, 2, 3, 4, 5,
      2, 4, 6, 8, 10,
      5, 4, 3, 2, 1,
  };

  std::vector<double> Z(rows * cols);
  brnperm::center_and_normalize_rows(A, rows, cols, Z.data());

  const std::uint32_t edges_i[3] = {0, 0, 1};
  const std::uint32_t edges_j[3] = {1, 2, 2};
  const std::size_t num_edges = 3;

  const std::uint32_t K = 200;
  const std::uint64_t seed = 999;

  const std::uint32_t num_bins = 101;
  const auto spec = brnperm::histogram_spec(brnperm::TailMode::TwoSidedAbs, num_bins);

  std::vector<double> r_obs(num_edges);
  std::vector<std::uint64_t> hist(num_bins, 0ULL);
  std::vector<std::uint32_t> perm(cols);

  const std::size_t thread_len = brnperm::pooled_null_histogram_thread_buf_len(num_bins);
  std::vector<std::uint64_t> hist_thread(thread_len, 0ULL);

  brnperm::pooled_null_histogram_pearson_candidates_into(
      Z.data(), rows, cols,
      edges_i, edges_j, num_edges,
      K, seed, brnperm::TailMode::TwoSidedAbs,
      perm.data(),
      num_bins,
      hist_thread.data(),
      hist.data(),
      r_obs.data());

  std::vector<std::uint64_t> hist_ref(num_bins, 0ULL);

  std::vector<std::uint32_t> perm_ref(cols);
  brnperm::fill_identity_permutation(perm_ref.data(), static_cast<std::uint32_t>(cols));
  brnperm::SplitMix64 rng(seed);

  for (std::uint32_t k = 0; k < K; ++k) {
    brnperm::shuffle_inplace(perm_ref.data(), static_cast<std::uint32_t>(cols), rng);

    for (std::size_t e = 0; e < num_edges; ++e) {
      const std::size_t i = static_cast<std::size_t>(edges_i[e]);
      const std::size_t j = static_cast<std::size_t>(edges_j[e]);

      const double r_perm = dot_perm_gather_ref(
          Z.data() + i * cols, Z.data() + j * cols, perm_ref.data(), cols);

      const double stat = std::fabs(r_perm);
      const std::uint32_t bin = brnperm::histogram_bin_index_sample(stat, spec);
      hist_ref[bin] += 1ULL;
    }
  }

  REQUIRE(hist == hist_ref);
}

TEST_CASE("fdr_curve_from_pooled_null agrees with direct computation") {
  const std::size_t rows = 3;
  const std::size_t cols = 5;

  const double A[rows * cols] = {
      1, 2, 3, 4, 5,
      2, 4, 6, 8, 10,
      5, 4, 3, 2, 1,
  };

  std::vector<double> Z(rows * cols);
  brnperm::center_and_normalize_rows(A, rows, cols, Z.data());

  const std::uint32_t edges_i[3] = {0, 0, 1};
  const std::uint32_t edges_j[3] = {1, 2, 2};
  const std::size_t num_edges = 3;

  const std::uint32_t K = 200;
  const std::uint64_t seed = 123;

  const brnperm::TailMode tail_mode = brnperm::TailMode::OneSidedPositive;

  const std::uint32_t num_bins = 101;

  std::vector<double> r_obs(num_edges);
  std::vector<std::uint64_t> hist(num_bins, 0ULL);
  std::vector<std::uint32_t> perm(cols);

  const std::size_t thread_len = brnperm::pooled_null_histogram_thread_buf_len(num_bins);
  std::vector<std::uint64_t> hist_thread(thread_len, 0ULL);

  brnperm::pooled_null_histogram_pearson_candidates_into(
      Z.data(), rows, cols,
      edges_i, edges_j, num_edges,
      K, seed, tail_mode,
      perm.data(),
      num_bins,
      hist_thread.data(),
      hist.data(),
      r_obs.data());

  // tail sums
  std::vector<std::uint64_t> tail_sums(num_bins, 0ULL);
  brnperm::histogram_tail_sums_into(hist.data(), num_bins, tail_sums.data());

  const double thresholds[3] = {0.0, 0.9, 1.0};
  const std::size_t T = 3;

  std::vector<std::uint64_t> N_t(T, 0ULL);
  std::vector<double> FP_t(T, 0.0);
  std::vector<double> TP_t(T, 0.0);
  std::vector<double> FDR_t(T, 0.0);

  brnperm::fdr_curve_from_pooled_null_tail_sums_into(
      r_obs.data(), num_edges, tail_mode,
      tail_sums.data(), num_bins, K,
      thresholds, T,
      N_t.data(), FP_t.data(), TP_t.data(), FDR_t.data());

  // direct computation reference using the same histogram/tail sums
  const auto spec = brnperm::histogram_spec(tail_mode, num_bins);

  for (std::size_t qi = 0; qi < T; ++qi) {
    const double t = thresholds[qi];

    std::uint64_t N = 0ULL;
    for (std::size_t e = 0; e < num_edges; ++e) {
      if (r_obs[e] >= t) {
        N += 1ULL;
      }
    }

    const std::uint32_t idx = brnperm::histogram_bin_index_threshold(t, spec);
    const std::uint64_t tail_count = (idx >= num_bins) ? 0ULL : tail_sums[idx];
    const double FP = static_cast<double>(tail_count) / static_cast<double>(K);

    const double TP = (static_cast<double>(N) - FP < 0.0) ? 0.0 : (static_cast<double>(N) - FP);
    const double FDR = (N > 0ULL) ? ((FP / static_cast<double>(N) > 1.0) ? 1.0 : (FP / static_cast<double>(N))) : 0.0;

    REQUIRE(N_t[qi] == N);
    REQUIRE(FP_t[qi] == Catch::Approx(FP));
    REQUIRE(TP_t[qi] == Catch::Approx(TP));
    REQUIRE(FDR_t[qi] == Catch::Approx(FDR));
  }
}
