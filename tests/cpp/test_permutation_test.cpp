#include "brnperm/permutation_test.hpp"

#include "brnperm/correlation.hpp"
#include "brnperm/deterministic_rng.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {

double dot_contiguous_ref(const double* a, const double* b, std::size_t n) {
  double acc = 0.0;
  for (std::size_t k = 0; k < n; ++k) {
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

TEST_CASE("permutation_test one-sided matches reference") {
  // tiny matrix where row0 and row1 are positively correlated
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

  std::vector<double> r_obs(num_edges);
  std::vector<std::uint32_t> exceed(num_edges);
  std::vector<double> p_values(num_edges);
  std::vector<std::uint32_t> perm(cols);

  brnperm::permutation_test_pearson_candidates_into(
      Z.data(), rows, cols,
      edges_i, edges_j, num_edges,
      K, seed, brnperm::TailMode::OneSidedPositive,
      perm.data(),
      r_obs.data(), exceed.data(), p_values.data());

  // feference implementation
  std::vector<double> r_obs_ref(num_edges);
  std::vector<std::uint32_t> exceed_ref(num_edges, 0U);

  for (std::size_t e = 0; e < num_edges; ++e) {
    const std::size_t i = static_cast<std::size_t>(edges_i[e]);
    const std::size_t j = static_cast<std::size_t>(edges_j[e]);
    r_obs_ref[e] = dot_contiguous_ref(Z.data() + i * cols, Z.data() + j * cols, cols);
  }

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

      if (r_perm >= r_obs_ref[e]) {
        exceed_ref[e] += 1U;
      }
    }
  }

  // observed correlations should match
  for (std::size_t e = 0; e < num_edges; ++e) {
    REQUIRE(r_obs[e] == Catch::Approx(r_obs_ref[e]));
  }

  // exceed counts must match exactly
  REQUIRE(exceed == exceed_ref);

  // p-values must match the standard +1 corrected formula
  const double denom = static_cast<double>(K) + 1.0;
  for (std::size_t e = 0; e < num_edges; ++e) {
    const double p_ref = (1.0 + static_cast<double>(exceed_ref[e])) / denom;
    REQUIRE(p_values[e] == Catch::Approx(p_ref));
  }

  // running again with the same seed should give same outputs
  std::vector<double> r_obs2(num_edges);
  std::vector<std::uint32_t> exceed2(num_edges);
  std::vector<double> p_values2(num_edges);
  std::vector<std::uint32_t> perm2(cols);

  brnperm::permutation_test_pearson_candidates_into(
      Z.data(), rows, cols,
      edges_i, edges_j, num_edges,
      K, seed, brnperm::TailMode::OneSidedPositive,
      perm2.data(),
      r_obs2.data(), exceed2.data(), p_values2.data());

  REQUIRE(r_obs2 == r_obs);
  REQUIRE(exceed2 == exceed);
  for (std::size_t e = 0; e < num_edges; ++e) {
    REQUIRE(p_values2[e] == Catch::Approx(p_values[e]));
  }
}

TEST_CASE("permutation_test two-sided matches reference") {
  // same matrix but now use a two-sided test
  const std::size_t rows = 3;
  const std::size_t cols = 5;

  const double A[rows * cols] = {
      1, 2, 3, 4, 5,
      2, 4, 6, 8, 10,
      5, 4, 3, 2, 1,
  };

  std::vector<double> Z(rows * cols);
  brnperm::center_and_normalize_rows(A, rows, cols, Z.data());

  const std::uint32_t edges_i[2] = {0, 0};
  const std::uint32_t edges_j[2] = {1, 2};
  const std::size_t num_edges = 2;

  const std::uint32_t K = 200;
  const std::uint64_t seed = 999;

  std::vector<double> r_obs(num_edges);
  std::vector<std::uint32_t> exceed(num_edges);
  std::vector<double> p_values(num_edges);
  std::vector<std::uint32_t> perm(cols);

  brnperm::permutation_test_pearson_candidates_into(
      Z.data(), rows, cols,
      edges_i, edges_j, num_edges,
      K, seed, brnperm::TailMode::TwoSidedAbs,
      perm.data(),
      r_obs.data(), exceed.data(), p_values.data());

  std::vector<double> r_obs_ref(num_edges);
  std::vector<double> abs_obs_ref(num_edges);
  std::vector<std::uint32_t> exceed_ref(num_edges, 0U);

  for (std::size_t e = 0; e < num_edges; ++e) {
    const std::size_t i = static_cast<std::size_t>(edges_i[e]);
    const std::size_t j = static_cast<std::size_t>(edges_j[e]);
    r_obs_ref[e] = dot_contiguous_ref(Z.data() + i * cols, Z.data() + j * cols, cols);
    abs_obs_ref[e] = std::fabs(r_obs_ref[e]);
  }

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

      if (std::fabs(r_perm) >= abs_obs_ref[e]) {
        exceed_ref[e] += 1U;
      }
    }
  }

  // compare
  for (std::size_t e = 0; e < num_edges; ++e) {
    REQUIRE(r_obs[e] == Catch::Approx(r_obs_ref[e]));
  }

  REQUIRE(exceed == exceed_ref);

  const double denom = static_cast<double>(K) + 1.0;
  for (std::size_t e = 0; e < num_edges; ++e) {
    const double p_ref = (1.0 + static_cast<double>(exceed_ref[e])) / denom;
    REQUIRE(p_values[e] == Catch::Approx(p_ref));
  }
}

TEST_CASE("permutation_test K=0 returns p=1") {
  const std::size_t rows = 2;
  const std::size_t cols = 4;

  const double A[rows * cols] = {
      1, 2, 3, 4,
      4, 3, 2, 1,
  };

  std::vector<double> Z(rows * cols);
  brnperm::center_and_normalize_rows(A, rows, cols, Z.data());

  const std::uint32_t edges_i[1] = {0};
  const std::uint32_t edges_j[1] = {1};

  std::vector<double> r_obs(1);
  std::vector<std::uint32_t> exceed(1);
  std::vector<double> p_values(1);
  std::vector<std::uint32_t> perm(cols);

  brnperm::permutation_test_pearson_candidates_into(
      Z.data(), rows, cols,
      edges_i, edges_j, 1,
      0, 123, brnperm::TailMode::OneSidedPositive,
      perm.data(),
      r_obs.data(), exceed.data(), p_values.data());

  REQUIRE(exceed[0] == 0U);
  REQUIRE(p_values[0] == Catch::Approx(1.0));
}
