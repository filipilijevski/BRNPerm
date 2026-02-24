#pragma once

#include <cstddef>
#include <cstdint>

namespace brnperm {

#if defined(_MSC_VER)
#define BRNPERM_FORCE_INLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define BRNPERM_FORCE_INLINE inline __attribute__((always_inline))
#else
#define BRNPERM_FORCE_INLINE inline
#endif

/*
  precomputed row vector
  centered: 
    centered[k] = x[k] - mu_x
  inv_sqrt_sxx:
    inv_sqrt_sxx = 1 / sqrt( sum_k centered[k]^2 )
    if row has zero variance (or n < 2), inv_sqrt_sxx is set to 0.0
*/
struct RowPrecomp {
  const double* centered = nullptr;
  double inv_sqrt_sxx = 0.0;
};

/*
  build a centered and L2-normalized copy of a row (float64 output)
    z_k = (x_k - mean(x)) / sqrt(sum_k (x_k - mean(x))^2)  if variance > 0
    0 otherwise
*/
void center_and_normalize_row(const double* x, std::size_t n,
                              double* out_z) noexcept;

/*
  center and normalize all rows of a row-major matrix (float64 output)
*/
void center_and_normalize_rows(const double* x, std::size_t rows, std::size_t cols,
                               double* out_z) noexcept;

/*
  optional float32 output path for Z storage
  input is still double so things stay stable upstream
*/
void center_and_normalize_row_f32(const double* x, std::size_t n,
                                  float* out_z) noexcept;

void center_and_normalize_rows_f32(const double* x, std::size_t rows, std::size_t cols,
                                   float* out_z) noexcept;

/*
  contiguous dot product (float64)
  inline for hot loop performance
*/
BRNPERM_FORCE_INLINE double dot_contiguous(const double* a, const double* b,
                                           std::size_t n) noexcept {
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

/*
  contiguous dot product (float32)
  fast storage mode -> accumulates in float for speed (I hope)
*/
BRNPERM_FORCE_INLINE float dot_contiguous_f32(const float* a, const float* b,
                                              std::size_t n) noexcept {
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  float acc2 = 0.0f;
  float acc3 = 0.0f;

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

/*
  permutation gather dot product (float64)
    dot = sum_k a[k] * b[perm[k]]
*/
BRNPERM_FORCE_INLINE double dot_perm_gather(const double* a, const double* b,
                                            const std::uint32_t* perm,
                                            std::size_t n) noexcept {
  double acc = 0.0;
  for (std::size_t k = 0; k < n; ++k) {
    acc += a[k] * b[perm[k]];
  }
  return acc;
}

/*
  permutation gather dot product (float32)
*/
BRNPERM_FORCE_INLINE float dot_perm_gather_f32(const float* a, const float* b,
                                               const std::uint32_t* perm,
                                               std::size_t n) noexcept {
  float acc = 0.0f;
  for (std::size_t k = 0; k < n; ++k) {
    acc += a[k] * b[perm[k]];
  }
  return acc;
}

/*
  materialize permuted copy:
    out[k] = in[perm[k]]
*/
BRNPERM_FORCE_INLINE void apply_permutation(const double* in, double* out,
                                            const std::uint32_t* perm,
                                            std::size_t n) noexcept {
  for (std::size_t k = 0; k < n; ++k) {
    out[k] = in[perm[k]];
  }
}

BRNPERM_FORCE_INLINE void apply_permutation_f32(const float* in, float* out,
                                                const std::uint32_t* perm,
                                                std::size_t n) noexcept {
  for (std::size_t k = 0; k < n; ++k) {
    out[k] = in[perm[k]];
  }
}

/*
  precompute mean-centering and inverse sqrt(S_xx) for a single row
*/
RowPrecomp precompute_row_centered(const double* x, double* centered_out,
                                   std::size_t n) noexcept;

/*
  center all rows of a row-major matrix (centered rows + inv sqrt Sxx scalars)
*/
void center_rows(const double* x, std::size_t rows, std::size_t cols,
                 double* centered_out, double* inv_sqrt_sxx_out) noexcept;

/*
  Pearson correlation given precomputed centered vectors
*/
double pearson_corr_precomp(const RowPrecomp& x, const RowPrecomp& y,
                            std::size_t n) noexcept;

/*
  Pearson correlation where y is permuted (precomputed centered vectors)
*/
double pearson_corr_precomp_permuted_y(const RowPrecomp& x, const RowPrecomp& y,
                                       const std::uint32_t* perm,
                                       std::size_t n) noexcept;

/*
  Pearson correlation directly from raw vectors (two-pass mean) (moreso for convenience/benchmarking)
*/
double pearson_corr(const double* x, const double* y, std::size_t n) noexcept;

/*
  Pearson correlation with a permuted y (raw vectors) (same deal with convenience/benchmarking)
*/
double pearson_corr_permuted_y(const double* x, const double* y,
                               const std::uint32_t* perm,
                               std::size_t n) noexcept;

/*
  candidate-only observed correlations
  fast path where we only care about selected pairs
*/
void observed_corr_candidates_into(const double* Z,
                                  std::size_t cols,
                                  const std::uint32_t* edges_i,
                                  const std::uint32_t* edges_j,
                                  std::size_t num_edges,
                                  double* out_r) noexcept;

void observed_corr_candidates_into_f32(const float* Z,
                                      std::size_t cols,
                                      const std::uint32_t* edges_i,
                                      const std::uint32_t* edges_j,
                                      std::size_t num_edges,
                                      float* out_r) noexcept;

/*
  blocked observed correlation matrix computation
  computes C = Z * Z^T 
*/
void corr_matrix_blocked_into(const double* Z,
                              std::size_t rows,
                              std::size_t cols,
                              double* out_C,
                              std::size_t block_rows) noexcept;

void corr_matrix_blocked_into_f32(const float* Z,
                                  std::size_t rows,
                                  std::size_t cols,
                                  float* out_C,
                                  std::size_t block_rows) noexcept;

}  // namespace brnperm
