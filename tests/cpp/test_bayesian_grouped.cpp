#include "brnperm/bayesian_grouped.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {

bool finite_all(const std::vector<double>& v) {
  for (double x : v) {
    if (!std::isfinite(x)) {
      return false;
    }
  }
  return true;
}

}  // namespace

TEST_CASE("bayesian_grouped_preprocess basic correctness and scalars") {
  const std::size_t rows = 3;
  const std::size_t cols = 2;
  const std::size_t G = 2;

  // counts matrix (rows x cols):
  // sample0 totals 10: [2,3,5]
  // sample1 totals 3:  [1,1,1]
  const std::uint32_t counts[rows * cols] = {
      2, 1,
      3, 1,
      5, 1,
  };

  std::uint64_t totals[cols] = {0ULL, 0ULL};
  brnperm::compute_sample_totals_into(counts, rows, cols, totals);

  REQUIRE(totals[0] == 10ULL);
  REQUIRE(totals[1] == 3ULL);

  // Two groups, each with one sample
  const std::uint32_t group_offsets[G + 1] = {0, 1, 2};
  const std::uint32_t group_samples[2] = {0, 1};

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

  // Manual check for entity 0, group 0 (sample0 only)
  // rows=3 => a0 = 1/3
  const double a0 = prior_mass / static_cast<double>(rows);

  // sample0 alpha0 = 10 + 1 = 11
  {
    const double alpha = 2.0 + a0;
    const double alpha0 = 10.0 + prior_mass;
    const double mean = alpha / alpha0;
    const double var = alpha * (alpha0 - alpha) / (alpha0 * alpha0 * (alpha0 + 1.0));

    REQUIRE(Eu[0 * G + 0] == Catch::Approx(mean).margin(1e-15));
    REQUIRE(varu[0 * G + 0] == Catch::Approx(var).margin(1e-15));
  }

  // group 1 is sample1 only: alpha0 = 3 + 1 = 4
  {
    const double alpha = 1.0 + a0;
    const double alpha0 = 3.0 + prior_mass;
    const double mean = alpha / alpha0;
    const double var = alpha * (alpha0 - alpha) / (alpha0 * alpha0 * (alpha0 + 1.0));

    REQUIRE(Eu[0 * G + 1] == Catch::Approx(mean).margin(1e-15));
    REQUIRE(varu[0 * G + 1] == Catch::Approx(var).margin(1e-15));
  }

  // Scalars: mean_Eu, var_g_Eu, Eg_varu, var_gu
  {
    const double x0 = Eu[0 * G + 0];
    const double x1 = Eu[0 * G + 1];

    const double m = 0.5 * (x0 + x1);
    const double ex2 = 0.5 * (x0 * x0 + x1 * x1);
    double v = ex2 - m * m;
    if (v < 0.0) v = 0.0;

    const double vu0 = varu[0 * G + 0];
    const double vu1 = varu[0 * G + 1];
    const double evu = 0.5 * (vu0 + vu1);

    REQUIRE(mean_Eu[0] == Catch::Approx(m).margin(1e-15));
    REQUIRE(var_g_Eu[0] == Catch::Approx(v).margin(1e-15));
    REQUIRE(Eg_varu[0] == Catch::Approx(evu).margin(1e-15));
    REQUIRE(var_gu[0] == Catch::Approx(v + evu).margin(1e-15));
  }

  // No NaN/Inf.
  REQUIRE(finite_all(Eu));
  REQUIRE(finite_all(varu));
  REQUIRE(finite_all(mean_Eu));
  REQUIRE(finite_all(var_g_Eu));
  REQUIRE(finite_all(Eg_varu));
  REQUIRE(finite_all(var_gu));
}

TEST_CASE("bayesian correlation: exact diagonal is 1, fast diagonal is < 1 when uncertainty exists") {
  const std::size_t rows = 4;
  const std::size_t cols = 2;
  const std::size_t G = 2;

  // All-zero counts: totals are zero for both samples
  const std::uint32_t counts[rows * cols] = {
      0, 0,
      0, 0,
      0, 0,
      0, 0,
  };

  std::uint64_t totals[cols] = {0ULL, 0ULL};
  brnperm::compute_sample_totals_into(counts, rows, cols, totals);

  const std::uint32_t group_offsets[G + 1] = {0, 1, 2};
  const std::uint32_t group_samples[2] = {0, 1};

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

  // Build self-edges and one cross edge
  const std::uint32_t edges_i[3] = {0, 1, 0};
  const std::uint32_t edges_j[3] = {0, 1, 1};
  const std::size_t E = 3;

  std::vector<double> r_fast(E, 0.0);
  std::vector<double> r_exact(E, 0.0);

  brnperm::bayesian_corr_candidates_fast_into(
      Eu.data(), mean_Eu.data(), var_gu.data(),
      rows, G,
      edges_i, edges_j, E,
      r_fast.data());

  brnperm::bayesian_corr_candidates_exact_into(
      Eu.data(), mean_Eu.data(), var_gu.data(),
      counts, rows, cols,
      totals,
      group_offsets, G, group_samples,
      prior_mass,
      scratch.data(),
      edges_i, edges_j, E,
      r_exact.data());

  // Exact diagonal must be 1 when var_gu > 0
  REQUIRE(r_exact[0] == Catch::Approx(1.0).margin(1e-15));
  REQUIRE(r_exact[1] == Catch::Approx(1.0).margin(1e-15));

  // Fast diagonal is var_g / var_gu. Here var_g is 0 (Eu constant), var_gu > 0, so fast diag is 0
  REQUIRE(r_fast[0] == Catch::Approx(0.0).margin(1e-15));
  REQUIRE(r_fast[1] == Catch::Approx(0.0).margin(1e-15));

  // For symmetric Dirichlet with all-zero counts, exact correlation between distinct entities
  // is -1/(m-1) when there is no across-group variance
  // rows=4 -> -1/3
  REQUIRE(r_exact[2] == Catch::Approx(-1.0 / 3.0).margin(1e-15));
  REQUIRE(r_fast[2] == Catch::Approx(0.0).margin(1e-15));

  // No NaN/Inf
  REQUIRE(std::isfinite(r_fast[0]));
  REQUIRE(std::isfinite(r_fast[1]));
  REQUIRE(std::isfinite(r_fast[2]));
  REQUIRE(std::isfinite(r_exact[0]));
  REQUIRE(std::isfinite(r_exact[1]));
  REQUIRE(std::isfinite(r_exact[2]));
}

TEST_CASE("bayesian_grouped_preprocess edge case n_g = 1 and tiny totals produces finite outputs") {
  const std::size_t rows = 2;
  const std::size_t cols = 1;
  const std::size_t G = 1;

  // Tiny total: one sample, one entity has 1 count, the other 0
  const std::uint32_t counts[rows * cols] = {
      1,
      0,
  };

  std::uint64_t totals[cols] = {0ULL};
  brnperm::compute_sample_totals_into(counts, rows, cols, totals);
  REQUIRE(totals[0] == 1ULL);

  const std::uint32_t group_offsets[G + 1] = {0, 1};
  const std::uint32_t group_samples[1] = {0};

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

  REQUIRE(finite_all(Eu));
  REQUIRE(finite_all(varu));
  REQUIRE(finite_all(mean_Eu));
  REQUIRE(finite_all(var_g_Eu));
  REQUIRE(finite_all(Eg_varu));
  REQUIRE(finite_all(var_gu));
}
