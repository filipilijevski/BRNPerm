#include "brnperm/permutation_test.hpp"

#include "brnperm/bayesian_grouped.hpp"
#include "brnperm/deterministic_rng.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {

double dot_contiguous_ref(const double* a, const double* b, std::size_t n) {
  // Match brnperm::dot_contiguous unrolling order for stability
  double acc0 = 0.0;
  double acc1 = 0.0;
  double acc2 = 0.0;
  double acc3 = 0.0;

  std::size_t k = 0;
  for (; k + 3 < n; k += 4) {
    acc0 += a[k + 0] * b[k + 0];
    acc1 += a[k + 1] * b[k + 1];
    acc2 += a[k + 2] * b[k + 2];
    acc3 += a[k + 3] * b[k + 3];
  }

  double acc = (acc0 + acc1) + (acc2 + acc3);
  for (; k < n; ++k) {
    acc += a[k] * b[k];
  }
  return acc;
}

double dot_perm_gather_ref(const double* a, const double* b,
                           const std::uint32_t* perm, std::size_t n) {
  double acc = 0.0;
  for (std::size_t k = 0; k < n; ++k) {
    acc += a[k] * b[perm[k]];
  }
  return acc;
}

}  // namespace

TEST_CASE("bayesian permutation_test fast one-sided matches reference exactly") {
  const std::size_t rows = 3;
  const std::size_t G = 4;

  const double Eu[rows * G] = {
      0.1, 0.2, 0.3, 0.4,
      0.0, 0.1, 0.0, 0.2,
      0.4, 0.3, 0.2, 0.1,
  };

  double mean_Eu[rows] = {0.0, 0.0, 0.0};
  for (std::size_t i = 0; i < rows; ++i) {
    double s = 0.0;
    for (std::size_t g = 0; g < G; ++g) {
      s += Eu[i * G + g];
    }
    mean_Eu[i] = s / static_cast<double>(G);
  }

  const double var_gu[rows] = {0.9, 1.2, 0.7};

  const std::uint32_t edges_i[3] = {0, 0, 1};
  const std::uint32_t edges_j[3] = {1, 2, 2};
  const std::size_t E = 3;

  const std::uint32_t K = 200;
  const std::uint64_t seed = 123;

  std::vector<std::uint32_t> perm(G);
  std::vector<double> denom_inv(E, 0.0);

  std::vector<double> r_obs(E, 0.0);
  std::vector<std::uint32_t> exceed(E, 0U);
  std::vector<double> pvals(E, 0.0);

  brnperm::permutation_test_bayesian_candidates_fast_into(
      Eu, mean_Eu, var_gu,
      rows, G,
      edges_i, edges_j, E,
      K, seed, brnperm::TailMode::OneSidedPositive,
      perm.data(),
      denom_inv.data(),
      r_obs.data(), exceed.data(), pvals.data());

  // Reference
  std::vector<double> r_obs_ref(E, 0.0);
  std::vector<std::uint32_t> exceed_ref(E, 0U);

  const double invG = 1.0 / static_cast<double>(G);

  for (std::size_t e = 0; e < E; ++e) {
    const std::size_t i = static_cast<std::size_t>(edges_i[e]);
    const std::size_t j = static_cast<std::size_t>(edges_j[e]);

    const double denom = std::sqrt(var_gu[i] * var_gu[j]);
    const double denom_inv_ref = (denom > 0.0) ? (1.0 / denom) : 0.0;

    const double* xi = Eu + i * G;
    const double* xj = Eu + j * G;

    const double exy = dot_contiguous_ref(xi, xj, G) * invG;
    const double cov = exy - mean_Eu[i] * mean_Eu[j];
    r_obs_ref[e] = cov * denom_inv_ref;
  }

  std::vector<std::uint32_t> perm_ref(G);
  brnperm::fill_identity_permutation(perm_ref.data(), static_cast<std::uint32_t>(G));
  brnperm::SplitMix64 rng(seed);

  for (std::uint32_t k = 0; k < K; ++k) {
    brnperm::shuffle_inplace(perm_ref.data(), static_cast<std::uint32_t>(G), rng);

    for (std::size_t e = 0; e < E; ++e) {
      const std::size_t i = static_cast<std::size_t>(edges_i[e]);
      const std::size_t j = static_cast<std::size_t>(edges_j[e]);

      const double denom = std::sqrt(var_gu[i] * var_gu[j]);
      const double denom_inv_ref = (denom > 0.0) ? (1.0 / denom) : 0.0;
      if (!(denom_inv_ref > 0.0)) {
        continue;
      }

      const double* xi = Eu + i * G;
      const double* xj = Eu + j * G;

      const double exy = dot_perm_gather_ref(xi, xj, perm_ref.data(), G) * invG;
      const double cov = exy - mean_Eu[i] * mean_Eu[j];
      const double r_perm = cov * denom_inv_ref;

      if (r_perm >= r_obs_ref[e]) {
        exceed_ref[e] += 1U;
      }
    }
  }

  for (std::size_t e = 0; e < E; ++e) {
    REQUIRE(r_obs[e] == Catch::Approx(r_obs_ref[e]).margin(1e-15));
  }
  REQUIRE(exceed == exceed_ref);

  const double denom_p = static_cast<double>(K) + 1.0;
  for (std::size_t e = 0; e < E; ++e) {
    const double pref = (1.0 + static_cast<double>(exceed_ref[e])) / denom_p;
    REQUIRE(pvals[e] == Catch::Approx(pref).margin(1e-15));
  }

  // Deterministic rerun
  std::vector<double> r_obs2(E, 0.0);
  std::vector<std::uint32_t> exceed2(E, 0U);
  std::vector<double> pvals2(E, 0.0);
  std::vector<std::uint32_t> perm2(G);
  std::vector<double> denom_inv2(E, 0.0);

  brnperm::permutation_test_bayesian_candidates_fast_into(
      Eu, mean_Eu, var_gu,
      rows, G,
      edges_i, edges_j, E,
      K, seed, brnperm::TailMode::OneSidedPositive,
      perm2.data(),
      denom_inv2.data(),
      r_obs2.data(), exceed2.data(), pvals2.data());

  REQUIRE(r_obs2 == r_obs);
  REQUIRE(exceed2 == exceed);
  for (std::size_t e = 0; e < E; ++e) {
    REQUIRE(pvals2[e] == Catch::Approx(pvals[e]).margin(1e-15));
  }
}

TEST_CASE("bayesian pooled_null_histogram fast matches reference exactly") {
  const std::size_t rows = 3;
  const std::size_t G = 4;

  const double Eu[rows * G] = {
      0.1, 0.2, 0.3, 0.4,
      0.0, 0.1, 0.0, 0.2,
      0.4, 0.3, 0.2, 0.1,
  };

  double mean_Eu[rows] = {0.0, 0.0, 0.0};
  for (std::size_t i = 0; i < rows; ++i) {
    double s = 0.0;
    for (std::size_t g = 0; g < G; ++g) {
      s += Eu[i * G + g];
    }
    mean_Eu[i] = s / static_cast<double>(G);
  }

  const double var_gu[rows] = {0.9, 1.2, 0.7};

  const std::uint32_t edges_i[3] = {0, 0, 1};
  const std::uint32_t edges_j[3] = {1, 2, 2};
  const std::size_t E = 3;

  const std::uint32_t K = 200;
  const std::uint64_t seed = 999;

  const std::uint32_t num_bins = 101;
  const auto spec = brnperm::histogram_spec(brnperm::TailMode::OneSidedPositive, num_bins);

  std::vector<double> r_obs(E, 0.0);
  std::vector<std::uint64_t> hist(num_bins, 0ULL);

  std::vector<std::uint32_t> perm(G);
  std::vector<double> denom_inv(E, 0.0);

  const std::size_t thread_len = brnperm::pooled_null_histogram_thread_buf_len(num_bins);
  std::vector<std::uint64_t> hist_thread(thread_len, 0ULL);

  brnperm::pooled_null_histogram_bayesian_candidates_fast_into(
      Eu, mean_Eu, var_gu,
      rows, G,
      edges_i, edges_j, E,
      K, seed, brnperm::TailMode::OneSidedPositive,
      perm.data(),
      denom_inv.data(),
      num_bins,
      hist_thread.data(),
      hist.data(),
      r_obs.data());

  // Reference histogram
  std::vector<std::uint64_t> hist_ref(num_bins, 0ULL);

  const double invG = 1.0 / static_cast<double>(G);

  std::vector<std::uint32_t> perm_ref(G);
  brnperm::fill_identity_permutation(perm_ref.data(), static_cast<std::uint32_t>(G));
  brnperm::SplitMix64 rng(seed);

  for (std::uint32_t k = 0; k < K; ++k) {
    brnperm::shuffle_inplace(perm_ref.data(), static_cast<std::uint32_t>(G), rng);

    for (std::size_t e = 0; e < E; ++e) {
      const std::size_t i = static_cast<std::size_t>(edges_i[e]);
      const std::size_t j = static_cast<std::size_t>(edges_j[e]);

      const double denom = std::sqrt(var_gu[i] * var_gu[j]);
      const double denom_inv_ref = (denom > 0.0) ? (1.0 / denom) : 0.0;

      const double* xi = Eu + i * G;
      const double* xj = Eu + j * G;

      double r_perm = 0.0;
      if (denom_inv_ref > 0.0) {
        const double exy = dot_perm_gather_ref(xi, xj, perm_ref.data(), G) * invG;
        const double cov = exy - mean_Eu[i] * mean_Eu[j];
        r_perm = cov * denom_inv_ref;
      }

      const std::uint32_t bin = brnperm::histogram_bin_index_sample(r_perm, spec);
      hist_ref[bin] += 1ULL;
    }
  }

  REQUIRE(hist == hist_ref);

  std::uint64_t sum = 0ULL;
  for (std::uint32_t b = 0; b < num_bins; ++b) {
    sum += hist[b];
  }
  REQUIRE(sum == static_cast<std::uint64_t>(K) * static_cast<std::uint64_t>(E));
}

TEST_CASE("bayesian permutation_test exact matches reference on small grouped counts") {
  const std::size_t rows = 3;
  const std::size_t cols = 4;
  const std::size_t G = 2;

  const std::uint32_t counts[rows * cols] = {
      2, 1, 0, 3,
      3, 1, 2, 0,
      5, 1, 1, 7,
  };

  std::uint64_t totals[cols] = {0ULL, 0ULL, 0ULL, 0ULL};
  brnperm::compute_sample_totals_into(counts, rows, cols, totals);

  const std::uint32_t group_offsets[G + 1] = {0, 2, 4};
  const std::uint32_t group_samples[4] = {0, 1, 2, 3};

  const double prior_mass = 1.0;
  std::vector<double> scratch(brnperm::bayesian_grouped_scratch_len(cols), 0.0);

  std::vector<double> Eu(rows * G, 0.0);
  std::vector<double> varu(rows * G, 0.0);
  std::vector<double> mean_Eu(rows, 0.0);
  std::vector<double> var_g_Eu(rows, 0.0);
  std::vector<double> Eg_varu(rows, 0.0);
  std::vector<double> var_gu(rows, 0.0);

  brnperm::bayesian_grouped_preprocess_into(
      counts, rows, cols,
      totals,
      group_offsets, G, group_samples,
      prior_mass,
      scratch.data(),
      Eu.data(), varu.data(),
      mean_Eu.data(), var_g_Eu.data(), Eg_varu.data(), var_gu.data());

  const std::uint32_t edges_i[3] = {0, 0, 1};
  const std::uint32_t edges_j[3] = {0, 1, 2};
  const std::size_t E = 3;

  const std::uint32_t K = 200;
  const std::uint64_t seed = 123;

  std::vector<std::uint32_t> perm(G);
  std::vector<double> denom_inv(E, 0.0);
  std::vector<double> Eg_covu(E, 0.0);
  std::vector<double> scratch2(brnperm::bayesian_grouped_scratch_len(cols), 0.0);

  std::vector<double> r_obs(E, 0.0);
  std::vector<std::uint32_t> exceed(E, 0U);
  std::vector<double> pvals(E, 0.0);

  brnperm::permutation_test_bayesian_candidates_exact_into(
      Eu.data(), mean_Eu.data(), var_gu.data(),
      counts, rows, cols,
      totals,
      group_offsets, G, group_samples,
      prior_mass,
      edges_i, edges_j, E,
      K, seed, brnperm::TailMode::TwoSidedAbs,
      perm.data(),
      denom_inv.data(),
      Eg_covu.data(),
      scratch2.data(),
      r_obs.data(), exceed.data(), pvals.data());

  // Reference (matches implementation logic)
  std::vector<double> r_obs_ref(E, 0.0);
  std::vector<std::uint32_t> exceed_ref(E, 0U);

  // inv_denom per sample
  std::vector<double> inv_denom(cols, 0.0);
  for (std::size_t s = 0; s < cols; ++s) {
    const double alpha0 = static_cast<double>(totals[s]) + prior_mass;
    const double inv0 = 1.0 / alpha0;
    const double invp1 = 1.0 / (alpha0 + 1.0);
    inv_denom[s] = inv0 * inv0 * invp1;
  }

  const double invG = 1.0 / static_cast<double>(G);
  const double a0 = prior_mass / static_cast<double>(rows);

  // Eg_covu per edge
  std::vector<double> Eg_covu_ref(E, 0.0);
  for (std::size_t e = 0; e < E; ++e) {
    const std::size_t i = static_cast<std::size_t>(edges_i[e]);
    const std::size_t j = static_cast<std::size_t>(edges_j[e]);

    const std::uint32_t* ri = counts + i * cols;
    const std::uint32_t* rj = counts + j * cols;

    double sum_over_g = 0.0;
    for (std::size_t g = 0; g < G; ++g) {
      const std::size_t start = static_cast<std::size_t>(group_offsets[g]);
      const std::size_t end = static_cast<std::size_t>(group_offsets[g + 1]);
      const std::size_t ng = (end > start) ? (end - start) : 0;
      if (ng == 0) {
        continue;
      }

      const double inv_ng2 = 1.0 / (static_cast<double>(ng) * static_cast<double>(ng));

      double sum_cov = 0.0;
      for (std::size_t t = start; t < end; ++t) {
        const std::size_t s = static_cast<std::size_t>(group_samples[t]);
        const double alpha_i = static_cast<double>(ri[s]) + a0;

        if (i == j) {
          const double alpha0 = static_cast<double>(totals[s]) + prior_mass;
          sum_cov += alpha_i * (alpha0 - alpha_i) * inv_denom[s];
        } else {
          const double alpha_j = static_cast<double>(rj[s]) + a0;
          sum_cov += -(alpha_i * alpha_j) * inv_denom[s];
        }
      }

      sum_over_g += sum_cov * inv_ng2;
    }
    Eg_covu_ref[e] = sum_over_g * invG;
  }

  // observed r
  for (std::size_t e = 0; e < E; ++e) {
    const std::size_t i = static_cast<std::size_t>(edges_i[e]);
    const std::size_t j = static_cast<std::size_t>(edges_j[e]);

    const double denom = std::sqrt(var_gu[i] * var_gu[j]);
    const double denom_inv_ref = (denom > 0.0) ? (1.0 / denom) : 0.0;

    const double* xi = Eu.data() + i * G;
    const double* xj = Eu.data() + j * G;

    const double exy = dot_contiguous_ref(xi, xj, G) * invG;
    const double cov_g = exy - mean_Eu[i] * mean_Eu[j];
    double r = (cov_g + Eg_covu_ref[e]) * denom_inv_ref;
    if (i == j && denom_inv_ref > 0.0) {
      r = 1.0;
    }
    r_obs_ref[e] = r;
  }

  // permutations
  std::vector<std::uint32_t> perm_ref(G);
  brnperm::fill_identity_permutation(perm_ref.data(), static_cast<std::uint32_t>(G));
  brnperm::SplitMix64 rng(seed);

  const std::vector<double> abs_thr = {std::fabs(r_obs_ref[0]), std::fabs(r_obs_ref[1]), std::fabs(r_obs_ref[2])};

  for (std::uint32_t k = 0; k < K; ++k) {
    brnperm::shuffle_inplace(perm_ref.data(), static_cast<std::uint32_t>(G), rng);

    for (std::size_t e = 0; e < E; ++e) {
      const std::size_t i = static_cast<std::size_t>(edges_i[e]);
      const std::size_t j = static_cast<std::size_t>(edges_j[e]);

      const double denom = std::sqrt(var_gu[i] * var_gu[j]);
      const double denom_inv_ref = (denom > 0.0) ? (1.0 / denom) : 0.0;
      if (!(denom_inv_ref > 0.0)) {
        continue;
      }

      const double* xi = Eu.data() + i * G;
      const double* xj = Eu.data() + j * G;

      const double exy = dot_perm_gather_ref(xi, xj, perm_ref.data(), G) * invG;
      const double cov_g = exy - mean_Eu[i] * mean_Eu[j];
      const double r_perm = (cov_g + Eg_covu_ref[e]) * denom_inv_ref;

      if (std::fabs(r_perm) >= abs_thr[e]) {
        exceed_ref[e] += 1U;
      }
    }
  }

  for (std::size_t e = 0; e < E; ++e) {
    REQUIRE(r_obs[e] == Catch::Approx(r_obs_ref[e]).margin(1e-15));
  }
  REQUIRE(exceed == exceed_ref);

  const double denom_p = static_cast<double>(K) + 1.0;
  for (std::size_t e = 0; e < E; ++e) {
    const double pref = (1.0 + static_cast<double>(exceed_ref[e])) / denom_p;
    REQUIRE(pvals[e] == Catch::Approx(pref).margin(1e-15));
  }
}
