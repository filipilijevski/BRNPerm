#include "brnperm/correlation.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstddef>
#include <vector>

TEST_CASE("pearson_corr basic") {
  const double x[3] = {1.0, 2.0, 3.0};
  const double y[3] = {1.0, 2.0, 3.0};
  const double r = brnperm::pearson_corr(x, y, 3);
  REQUIRE(r == Catch::Approx(1.0));
}

TEST_CASE("center_and_normalize_rows makes dot equal pearson_corr") {
  const std::size_t rows = 2;
  const std::size_t cols = 4;

  const double A[rows * cols] = {
      1.0, 2.0, 3.0, 4.0,
      2.0, 0.0, 1.0, 3.0,
  };

  std::vector<double> Z(rows * cols);
  brnperm::center_and_normalize_rows(A, rows, cols, Z.data());

  const double* z0 = Z.data() + 0 * cols;
  const double* z1 = Z.data() + 1 * cols;

  const double r_dot = brnperm::dot_contiguous(z0, z1, cols);
  const double r_ref = brnperm::pearson_corr(A + 0 * cols, A + 1 * cols, cols);

  REQUIRE(r_dot == Catch::Approx(r_ref));

  // confirm each row is mean ~ 0 and L2 norm of 1 when variance > 0
  for (std::size_t r = 0; r < rows; ++r) {
    const double* zr = Z.data() + r * cols;

    double mean = 0.0;
    for (std::size_t k = 0; k < cols; ++k) {
      mean += zr[k];
    }
    mean /= static_cast<double>(cols);

    double norm2 = 0.0;
    for (std::size_t k = 0; k < cols; ++k) {
      norm2 += zr[k] * zr[k];
    }

    REQUIRE(mean == Catch::Approx(0.0).margin(1e-12));
    REQUIRE(norm2 == Catch::Approx(1.0).margin(1e-12));
  }
}

TEST_CASE("dot_perm_gather matches apply_permutation + dot_contiguous") {
  const std::size_t n = 5;

  const double a[n] = {1.0, 2.0, 3.0, 4.0, 5.0};
  const double b[n] = {10.0, 20.0, 30.0, 40.0, 50.0};
  const std::uint32_t perm[n] = {2, 0, 4, 1, 3};

  double b_perm[n];
  brnperm::apply_permutation(b, b_perm, perm, n);

  const double d1 = brnperm::dot_perm_gather(a, b, perm, n);
  const double d2 = brnperm::dot_contiguous(a, b_perm, n);

  REQUIRE(d1 == Catch::Approx(d2));
}

TEST_CASE("pearson_corr_precomp matches pearson_corr and permuted version") {
  const std::size_t n = 6;
  const double x[n] = {0.0, 1.0, 2.0, 3.0, 4.0, 5.0};
  const double y[n] = {5.0, 4.0, 3.0, 2.0, 1.0, 0.0};
  const std::uint32_t perm[n] = {1, 0, 2, 3, 5, 4};

  double x_centered[n];
  double y_centered[n];
  const auto px = brnperm::precompute_row_centered(x, x_centered, n);
  const auto py = brnperm::precompute_row_centered(y, y_centered, n);

  const double r1 = brnperm::pearson_corr(x, y, n);
  const double r2 = brnperm::pearson_corr_precomp(px, py, n);
  REQUIRE(r2 == Catch::Approx(r1));

  const double r3 = brnperm::pearson_corr_permuted_y(x, y, perm, n);
  const double r4 = brnperm::pearson_corr_precomp_permuted_y(px, py, perm, n);
  REQUIRE(r4 == Catch::Approx(r3));
}
