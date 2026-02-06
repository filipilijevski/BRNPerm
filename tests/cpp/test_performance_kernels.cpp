#include "brnperm/correlation.hpp"
#include "brnperm/deterministic_rng.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {

double rand_unit(brnperm::SplitMix64& rng) {
  const std::uint32_t x = rng.next_u32();
  const double u = (static_cast<double>(x) + 0.5) / 4294967296.0;
  return 2.0 * u - 1.0;
}

}  // namespace

TEST_CASE("corr_matrix_blocked_into matches naive dot products (double)") {
  const std::size_t rows = 17;
  const std::size_t cols = 32;

  brnperm::SplitMix64 rng(111);

  std::vector<double> A(rows * cols);
  for (std::size_t i = 0; i < rows * cols; ++i) {
    A[i] = rand_unit(rng);
  }

  std::vector<double> Z(rows * cols);
  brnperm::center_and_normalize_rows(A.data(), rows, cols, Z.data());

  std::vector<double> C_block(rows * rows, 0.0);
  std::vector<double> C_ref(rows * rows, 0.0);

  brnperm::corr_matrix_blocked_into(Z.data(), rows, cols, C_block.data(), 8);

  for (std::size_t i = 0; i < rows; ++i) {
    for (std::size_t j = 0; j < rows; ++j) {
      C_ref[i * rows + j] = brnperm::dot_contiguous(Z.data() + i * cols,
                                                    Z.data() + j * cols,
                                                    cols);
    }
  }

  for (std::size_t i = 0; i < rows * rows; ++i) {
    REQUIRE(C_block[i] == Catch::Approx(C_ref[i]).margin(1e-12));
  }
}

TEST_CASE("float32 Z correlations agree with float64 within tolerance") {
  const std::size_t rows = 64;
  const std::size_t cols = 64;

  brnperm::SplitMix64 rng(222);

  std::vector<double> A(rows * cols);
  for (std::size_t i = 0; i < rows * cols; ++i) {
    A[i] = rand_unit(rng);
  }

  std::vector<double> Z64(rows * cols);
  brnperm::center_and_normalize_rows(A.data(), rows, cols, Z64.data());

  std::vector<float> Z32(rows * cols);
  brnperm::center_and_normalize_rows_f32(A.data(), rows, cols, Z32.data());

  const std::size_t num_edges = 2000;
  std::vector<std::uint32_t> ei(num_edges);
  std::vector<std::uint32_t> ej(num_edges);

  for (std::size_t e = 0; e < num_edges; ++e) {
    const std::uint32_t i = static_cast<std::uint32_t>(brnperm::rand_bounded(rng, static_cast<std::uint32_t>(rows)));
    std::uint32_t j = static_cast<std::uint32_t>(brnperm::rand_bounded(rng, static_cast<std::uint32_t>(rows)));
    if (j == i) {
      j = (j + 1U) % static_cast<std::uint32_t>(rows);
    }
    ei[e] = i;
    ej[e] = j;
  }

  std::vector<double> r64(num_edges, 0.0);
  std::vector<float> r32(num_edges, 0.0f);

  brnperm::observed_corr_candidates_into(Z64.data(), cols, ei.data(), ej.data(), num_edges, r64.data());
  brnperm::observed_corr_candidates_into_f32(Z32.data(), cols, ei.data(), ej.data(), num_edges, r32.data());

  for (std::size_t e = 0; e < num_edges; ++e) {
    const double d = std::fabs(r64[e] - static_cast<double>(r32[e]));
    REQUIRE(d <= 5e-4);
  }
}

TEST_CASE("corr_matrix_blocked_into_f32 agrees with float64 within tolerance") {
  const std::size_t rows = 48;
  const std::size_t cols = 64;

  brnperm::SplitMix64 rng(333);

  std::vector<double> A(rows * cols);
  for (std::size_t i = 0; i < rows * cols; ++i) {
    A[i] = rand_unit(rng);
  }

  std::vector<double> Z64(rows * cols);
  brnperm::center_and_normalize_rows(A.data(), rows, cols, Z64.data());

  std::vector<float> Z32(rows * cols);
  brnperm::center_and_normalize_rows_f32(A.data(), rows, cols, Z32.data());

  std::vector<double> C64(rows * rows, 0.0);
  std::vector<float> C32(rows * rows, 0.0f);

  brnperm::corr_matrix_blocked_into(Z64.data(), rows, cols, C64.data(), 16);
  brnperm::corr_matrix_blocked_into_f32(Z32.data(), rows, cols, C32.data(), 16);

  for (std::size_t i = 0; i < rows * rows; ++i) {
    const double d = std::fabs(C64[i] - static_cast<double>(C32[i]));
    REQUIRE(d <= 5e-4);
  }
}
