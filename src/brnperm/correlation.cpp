#include "brnperm/correlation.hpp"

#include <cmath>

namespace brnperm {

static std::size_t min_size(std::size_t a, std::size_t b) noexcept {
  return (a < b) ? a : b;
}

void center_and_normalize_row(const double* x, std::size_t n,
                              double* out_z) noexcept {
  if (n < 2) {
    for (std::size_t k = 0; k < n; ++k) {
      out_z[k] = 0.0;
    }
    return;
  }

  // Welford's algo for mean and sum of square deviations
  double mean = 0.0;
  double m2 = 0.0;
  for (std::size_t k = 0; k < n; ++k) {
    const double v = x[k];
    const double delta = v - mean;
    mean += delta / static_cast<double>(k + 1);
    const double delta2 = v - mean;
    m2 += delta * delta2;
  }

  if (m2 <= 0.0) {
    for (std::size_t k = 0; k < n; ++k) {
      out_z[k] = 0.0;
    } 
    return;
  }

  const double inv = 1.0 / std::sqrt(m2);
  for (std::size_t k = 0; k < n; ++k) {
    out_z[k] = (x[k] - mean) * inv;
  }
}

void center_and_normalize_rows(const double* x, std::size_t rows, std::size_t cols,
                               double* out_z) noexcept {
  for (std::size_t r = 0; r < rows; ++r) {
    center_and_normalize_row(x + r * cols, cols, out_z + r * cols);
  }
}

void center_and_normalize_row_f32(const double* x, std::size_t n,
                                  float* out_z) noexcept {
  if (n < 2) {
    for (std::size_t k = 0; k < n; ++k) {
      out_z[k] = 0.0f;
    }
    return;
  }

  double mean = 0.0;
  double m2 = 0.0;
  for (std::size_t k = 0; k < n; ++k) {
    const double v = x[k];
    const double delta = v - mean;
    mean += delta / static_cast<double>(k + 1);
    const double delta2 = v - mean;
    m2 += delta * delta2;
  }

  if (m2 <= 0.0) {
    for (std::size_t k = 0; k < n; ++k) {
      out_z[k] = 0.0f;
    }
    return;
  }

  const double inv = 1.0 / std::sqrt(m2);
  for (std::size_t k = 0; k < n; ++k) {
    out_z[k] = static_cast<float>((x[k] - mean) * inv);
  }
}

void center_and_normalize_rows_f32(const double* x, std::size_t rows, std::size_t cols,
                                   float* out_z) noexcept {
  for (std::size_t r = 0; r < rows; ++r) {
    center_and_normalize_row_f32(x + r * cols, cols, out_z + r * cols);
  }
}

RowPrecomp precompute_row_centered(const double* x, double* centered_out,
                                   std::size_t n) noexcept {
  double mu = 0.0;
  for (std::size_t k = 0; k < n; ++k) {
    mu += x[k];
  }
  mu /= static_cast<double>(n);

  double sxx = 0.0;
  for (std::size_t k = 0; k < n; ++k) {
    const double dx = x[k] - mu;
    centered_out[k] = dx;
    sxx += dx * dx;
  }

  RowPrecomp out;
  out.centered = centered_out;
  out.inv_sqrt_sxx = (sxx <= 0.0) ? 0.0 : (1.0 / std::sqrt(sxx));
  return out;
}

void center_rows(const double* x, std::size_t rows, std::size_t cols,
                 double* centered_out, double* inv_sqrt_sxx_out) noexcept {
  for (std::size_t r = 0; r < rows; ++r) {
    const double* row = x + r * cols;
    double* out_row = centered_out + r * cols;

    double mu = 0.0;
    for (std::size_t k = 0; k < cols; ++k) {
      mu += row[k];
    }
    mu /= static_cast<double>(cols);

    double sxx = 0.0;
    for (std::size_t k = 0; k < cols; ++k) {
      const double dx = row[k] - mu;
      out_row[k] = dx;
      sxx += dx * dx;
    }

    inv_sqrt_sxx_out[r] = (sxx <= 0.0) ? 0.0 : (1.0 / std::sqrt(sxx));
  }
}

double pearson_corr_precomp(const RowPrecomp& x, const RowPrecomp& y,
                            std::size_t n) noexcept {
  if (x.inv_sqrt_sxx <= 0.0 || y.inv_sqrt_sxx <= 0.0) {
    return 0.0;
  }
  const double sxy = dot_contiguous(x.centered, y.centered, n);
  return sxy * x.inv_sqrt_sxx * y.inv_sqrt_sxx;
}

double pearson_corr_precomp_permuted_y(const RowPrecomp& x, const RowPrecomp& y,
                                       const std::uint32_t* perm,
                                       std::size_t n) noexcept {
  if (x.inv_sqrt_sxx <= 0.0 || y.inv_sqrt_sxx <= 0.0) {
    return 0.0;
  }
  const double sxy = dot_perm_gather(x.centered, y.centered, perm, n);
  return sxy * x.inv_sqrt_sxx * y.inv_sqrt_sxx;
}

double pearson_corr(const double* x, const double* y, std::size_t n) noexcept {
  double mx = 0.0;
  double my = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    mx += x[i];
    my += y[i];
  }
  mx /= static_cast<double>(n);
  my /= static_cast<double>(n);

  double sxx = 0.0;
  double syy = 0.0;
  double sxy = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double dx = x[i] - mx;
    const double dy = y[i] - my;
    sxx += dx * dx;
    syy += dy * dy;
    sxy += dx * dy;
  }

  if (sxx <= 0.0 || syy <= 0.0) {
    return 0.0;
  }
  return sxy / std::sqrt(sxx * syy);
}

double pearson_corr_permuted_y(const double* x, const double* y,
                               const std::uint32_t* perm, std::size_t n) noexcept {
  double mx = 0.0;
  double my = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    mx += x[i];
    my += y[perm[i]];
  }
  mx /= static_cast<double>(n);
  my /= static_cast<double>(n);

  double sxx = 0.0;
  double syy = 0.0;
  double sxy = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double dx = x[i] - mx;
    const double dy = y[perm[i]] - my;
    sxx += dx * dx;
    syy += dy * dy;
    sxy += dx * dy;
  }

  if (sxx <= 0.0 || syy <= 0.0) {
    return 0.0;
  }
  return sxy / std::sqrt(sxx * syy);
}

void observed_corr_candidates_into(const double* Z,
                                  std::size_t cols,
                                  const std::uint32_t* edges_i,
                                  const std::uint32_t* edges_j,
                                  std::size_t num_edges,
                                  double* out_r) noexcept {
  for (std::size_t e = 0; e < num_edges; ++e) {
    const std::size_t i = static_cast<std::size_t>(edges_i[e]);
    const std::size_t j = static_cast<std::size_t>(edges_j[e]);
    out_r[e] = dot_contiguous(Z + i * cols, Z + j * cols, cols);
  }
}

void observed_corr_candidates_into_f32(const float* Z,
                                      std::size_t cols,
                                      const std::uint32_t* edges_i,
                                      const std::uint32_t* edges_j,
                                      std::size_t num_edges,
                                      float* out_r) noexcept {
  for (std::size_t e = 0; e < num_edges; ++e) {
    const std::size_t i = static_cast<std::size_t>(edges_i[e]);
    const std::size_t j = static_cast<std::size_t>(edges_j[e]);
    out_r[e] = dot_contiguous_f32(Z + i * cols, Z + j * cols, cols);
  }
}

void corr_matrix_blocked_into(const double* Z,
                              std::size_t rows,
                              std::size_t cols,
                              double* out_C,
                              std::size_t block_rows) noexcept {
  if (rows == 0 || cols == 0) {
    return;
  }
  if (block_rows == 0) {
    block_rows = 64;
  }

  for (std::size_t i0 = 0; i0 < rows; i0 += block_rows) {
    const std::size_t i1 = min_size(i0 + block_rows, rows);

    for (std::size_t j0 = i0; j0 < rows; j0 += block_rows) {
      const std::size_t j1 = min_size(j0 + block_rows, rows);

      for (std::size_t i = i0; i < i1; ++i) {
        const double* zi = Z + i * cols;
        const std::size_t j_start = (j0 == i0) ? i : j0;

        for (std::size_t j = j_start; j < j1; ++j) {
          const double v = dot_contiguous(zi, Z + j * cols, cols);
          out_C[i * rows + j] = v;
          out_C[j * rows + i] = v;
        }
      }
    }
  }
}

void corr_matrix_blocked_into_f32(const float* Z,
                                  std::size_t rows,
                                  std::size_t cols,
                                  float* out_C,
                                  std::size_t block_rows) noexcept {
  if (rows == 0 || cols == 0) {
    return;
  }
  if (block_rows == 0) {
    block_rows = 64;
  }

  for (std::size_t i0 = 0; i0 < rows; i0 += block_rows) {
    const std::size_t i1 = min_size(i0 + block_rows, rows);

    for (std::size_t j0 = i0; j0 < rows; j0 += block_rows) {
      const std::size_t j1 = min_size(j0 + block_rows, rows);

      for (std::size_t i = i0; i < i1; ++i) {
        const float* zi = Z + i * cols;
        const std::size_t j_start = (j0 == i0) ? i : j0;

        for (std::size_t j = j_start; j < j1; ++j) {
          const float v = dot_contiguous_f32(zi, Z + j * cols, cols);
          out_C[i * rows + j] = v;
          out_C[j * rows + i] = v;
        }
      }
    }
  }
}

}  // namespace brnperm
