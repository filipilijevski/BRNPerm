#include "brnperm/bayesian_grouped.hpp"

#include "brnperm/correlation.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace brnperm {

void compute_sample_totals_into(const std::uint32_t* counts,
                                std::size_t rows,
                                std::size_t cols,
                                std::uint64_t* out_totals) noexcept {
  if (cols == 0) {
    return;
  }

  for (std::size_t s = 0; s < cols; ++s) {
    out_totals[s] = 0ULL;
  }

  for (std::size_t i = 0; i < rows; ++i) {
    const std::uint32_t* row = counts + i * cols;
    for (std::size_t s = 0; s < cols; ++s) {
      out_totals[s] += static_cast<std::uint64_t>(row[s]);
    }
  }
}

std::size_t bayesian_grouped_scratch_len(std::size_t cols) noexcept {
  return cols * 2U;
}

static void precompute_inv_arrays(const std::uint64_t* totals,
                                  std::size_t cols,
                                  double prior_mass,
                                  double* inv_alpha0,
                                  double* inv_denom) noexcept {
  for (std::size_t s = 0; s < cols; ++s) {
    const double alpha0 = static_cast<double>(totals[s]) + prior_mass;

    // for valid inputs and prior_mass > 0, alpha0 > 0
    const double inv0 = (alpha0 > 0.0) ? (1.0 / alpha0) : 0.0;
    inv_alpha0[s] = inv0;

    const double alpha0p1 = alpha0 + 1.0;
    const double invp1 = (alpha0p1 > 0.0) ? (1.0 / alpha0p1) : 0.0;

    inv_denom[s] = inv0 * inv0 * invp1;  // 1 / (alpha0^2 * (alpha0 + 1))
  }
}

void bayesian_grouped_preprocess_into(
    const std::uint32_t* counts,
    std::size_t rows,
    std::size_t cols,
    const std::uint64_t* totals,
    const std::uint32_t* group_offsets,
    std::size_t num_groups,
    const std::uint32_t* group_samples,
    double prior_mass,
    double* scratch,
    double* out_Eu,
    double* out_varu,
    double* out_mean_Eu,
    double* out_var_g_Eu,
    double* out_Eg_varu,
    double* out_var_gu) noexcept {

  if (rows == 0 || cols == 0 || num_groups == 0) {
    for (std::size_t i = 0; i < rows; ++i) {
      out_mean_Eu[i] = 0.0;
      out_var_g_Eu[i] = 0.0;
      out_Eg_varu[i] = 0.0;
      out_var_gu[i] = 0.0;
    }
    return;
  }

  // symmetric Dirichlet prior: alpha0_i = prior_mass / rows
  const double a0 = (rows > 0) ? (prior_mass / static_cast<double>(rows)) : 0.0;

  double* inv_alpha0 = scratch;
  double* inv_denom = scratch + cols;

  precompute_inv_arrays(totals, cols, prior_mass, inv_alpha0, inv_denom);

  // compute Eu and varu for each (i,g)
  for (std::size_t g = 0; g < num_groups; ++g) {
    const std::uint32_t start_u = group_offsets[g];
    const std::uint32_t end_u = group_offsets[g + 1];

    std::size_t start = static_cast<std::size_t>(start_u);
    std::size_t end = static_cast<std::size_t>(end_u);
    if (end < start) {
      start = end;
    }

    const std::size_t ng = end - start;
    const double inv_ng = (ng > 0) ? (1.0 / static_cast<double>(ng)) : 0.0;
    const double inv_ng2 = inv_ng * inv_ng;

    for (std::size_t i = 0; i < rows; ++i) {
      const std::uint32_t* row = counts + i * cols;

      double sum_E = 0.0;
      double sum_V = 0.0;

      for (std::size_t t = start; t < end; ++t) {
        const std::size_t s = static_cast<std::size_t>(group_samples[t]);

        const std::uint32_t c = row[s];
        const double alpha = static_cast<double>(c) + a0;

        // posterior mean: alpha / alpha0
        sum_E += alpha * inv_alpha0[s];

        // posterior variance: alpha * (alpha0 - alpha) / (alpha0^2 * (alpha0 + 1))
        // alpha0 - alpha = (totals[s] + prior_mass) - alpha.
        const double alpha0_minus_alpha =
            (static_cast<double>(totals[s]) + prior_mass) - alpha;

        sum_V += alpha * alpha0_minus_alpha * inv_denom[s];
      }

      out_Eu[i * num_groups + g] = sum_E * inv_ng;
      out_varu[i * num_groups + g] = sum_V * inv_ng2;
    }
  }

  // per-entity scalars across groups
  const double inv_G = 1.0 / static_cast<double>(num_groups);

  for (std::size_t i = 0; i < rows; ++i) {
    const double* eu_row = out_Eu + i * num_groups;
    const double* vu_row = out_varu + i * num_groups;

    double sum = 0.0;
    double sum2 = 0.0;
    double sum_vu = 0.0;

    for (std::size_t g = 0; g < num_groups; ++g) {
      const double x = eu_row[g];
      sum += x;
      sum2 += x * x;
      sum_vu += vu_row[g];
    }

    const double mean = sum * inv_G;
    const double ex2 = sum2 * inv_G;
    double var_g = ex2 - (mean * mean);
    if (var_g < 0.0) {
      // guard for very small negative due to rounding
      var_g = 0.0;
    }

    const double Eg_vu = sum_vu * inv_G;
    const double var_gu = var_g + Eg_vu;

    out_mean_Eu[i] = mean;
    out_var_g_Eu[i] = var_g;
    out_Eg_varu[i] = Eg_vu;
    out_var_gu[i] = var_gu;
  }
}

void bayesian_corr_candidates_fast_into(
    const double* Eu,
    const double* mean_Eu,
    const double* var_gu,
    std::size_t rows,
    std::size_t num_groups,
    const std::uint32_t* edges_i,
    const std::uint32_t* edges_j,
    std::size_t num_edges,
    double* out_r) noexcept {

  if (num_edges == 0 || rows == 0 || num_groups == 0) {
    return;
  }

  const double inv_G = 1.0 / static_cast<double>(num_groups);

  for (std::size_t e = 0; e < num_edges; ++e) {
    const std::size_t i = static_cast<std::size_t>(edges_i[e]);
    const std::size_t j = static_cast<std::size_t>(edges_j[e]);

    const double vi = var_gu[i];
    const double vj = var_gu[j];
    const double denom = std::sqrt(vi * vj);

    if (!(denom > 0.0)) {
      out_r[e] = 0.0;
      continue;
    }

    const double* xi = Eu + i * num_groups;
    const double* xj = Eu + j * num_groups;

    const double exy = dot_contiguous(xi, xj, num_groups) * inv_G;
    const double cov = exy - (mean_Eu[i] * mean_Eu[j]);

    out_r[e] = cov / denom;
  }
}

void bayesian_corr_candidates_exact_into(
    const double* Eu,
    const double* mean_Eu,
    const double* var_gu,
    const std::uint32_t* counts,
    std::size_t rows,
    std::size_t cols,
    const std::uint64_t* totals,
    const std::uint32_t* group_offsets,
    std::size_t num_groups,
    const std::uint32_t* group_samples,
    double prior_mass,
    double* scratch,
    const std::uint32_t* edges_i,
    const std::uint32_t* edges_j,
    std::size_t num_edges,
    double* out_r) noexcept {

  if (num_edges == 0 || rows == 0 || cols == 0 || num_groups == 0) {
    return;
  }

  const double a0 = (rows > 0) ? (prior_mass / static_cast<double>(rows)) : 0.0;

  double* inv_alpha0 = scratch;
  double* inv_denom = scratch + cols;
  precompute_inv_arrays(totals, cols, prior_mass, inv_alpha0, inv_denom);

  (void)inv_alpha0;  // inv_alpha0 not needed in exact correlation

  const double inv_G = 1.0 / static_cast<double>(num_groups);

  for (std::size_t e = 0; e < num_edges; ++e) {
    const std::size_t i = static_cast<std::size_t>(edges_i[e]);
    const std::size_t j = static_cast<std::size_t>(edges_j[e]);

    const double vi = var_gu[i];
    const double vj = var_gu[j];
    const double denom = std::sqrt(vi * vj);

    if (!(denom > 0.0)) {
      out_r[e] = 0.0;
      continue;
    }

    if (i == j) {
      // exact correlation must satisfy r(i,i) = 1 when var_gu[i] > 0
      out_r[e] = 1.0;
      continue;
    }

    // cov_g(Eu_i, Eu_j)
    const double* xi = Eu + i * num_groups;
    const double* xj = Eu + j * num_groups;

    const double exy = dot_contiguous(xi, xj, num_groups) * inv_G;
    const double cov_g = exy - (mean_Eu[i] * mean_Eu[j]);

    // Eg(covu(i,j,g)) 
    const std::uint32_t* row_i = counts + i * cols;
    const std::uint32_t* row_j = counts + j * cols;

    double sum_covu_over_g = 0.0;

    for (std::size_t g = 0; g < num_groups; ++g) {
      const std::size_t start = static_cast<std::size_t>(group_offsets[g]);
      const std::size_t end = static_cast<std::size_t>(group_offsets[g + 1]);
      if (end <= start) {
        continue;
      }

      const double ng = static_cast<double>(end - start);
      const double inv_ng2 = 1.0 / (ng * ng);

      double sum_cov_samples = 0.0;

      for (std::size_t t = start; t < end; ++t) {
        const std::size_t s = static_cast<std::size_t>(group_samples[t]);

        const double alpha_i = static_cast<double>(row_i[s]) + a0;
        const double alpha_j = static_cast<double>(row_j[s]) + a0;

        // Dirichlet covariance for i != j:
        // cov_u = - alpha_i alpha_j / (alpha0^2 (alpha0 + 1))
        sum_cov_samples += -(alpha_i * alpha_j) * inv_denom[s];
      }

      const double covu_g = sum_cov_samples * inv_ng2;
      sum_covu_over_g += covu_g;
    }

    const double Eg_covu = sum_covu_over_g * inv_G;

    const double numerator = cov_g + Eg_covu;
    out_r[e] = numerator / denom;
  }
}

}  // namespace brnperm
