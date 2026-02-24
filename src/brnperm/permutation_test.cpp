#include "brnperm/permutation_test.hpp"

#include "brnperm/correlation.hpp"
#include "brnperm/deterministic_rng.hpp"

#include <cmath>
#include <cstdint>
#include <cstddef>

#ifdef BRNPERM_HAS_OPENMP
#include <omp.h>
#endif

namespace brnperm {

void permutation_test_pearson_candidates_into(
    const double* Z,
    std::size_t rows,
    std::size_t cols,
    const std::uint32_t* edges_i,
    const std::uint32_t* edges_j,
    std::size_t num_edges,
    std::uint32_t K,
    std::uint64_t seed,
    TailMode tail_mode,
    std::uint32_t* perm_buf,
    double* out_r_obs,
    std::uint32_t* out_exceed,
    double* out_p_values) noexcept {

  (void)rows;

  if (num_edges == 0) {
    return;
  }

  // observed correlations (candidate-only fast path)
  observed_corr_candidates_into(Z, cols, edges_i, edges_j, num_edges, out_r_obs);

  for (std::size_t e = 0; e < num_edges; ++e) {
    out_exceed[e] = 0;
  }

  // for two-sided tests, stash |r_obs| in out_p_values as the comparison threshold
  if (tail_mode == TailMode::TwoSidedAbs) {
    for (std::size_t e = 0; e < num_edges; ++e) {
      out_p_values[e] = std::fabs(out_r_obs[e]);
    }
  }

  const std::uint32_t n = static_cast<std::uint32_t>(cols);
  fill_identity_permutation(perm_buf, n);
  SplitMix64 rng(seed);

  for (std::uint32_t k = 0; k < K; ++k) {
    shuffle_inplace(perm_buf, n, rng);

    if (tail_mode == TailMode::TwoSidedAbs) {
#ifdef BRNPERM_HAS_OPENMP
#pragma omp parallel for schedule(static)
      for (std::int64_t e64 = 0; e64 < static_cast<std::int64_t>(num_edges); ++e64) {
        const std::size_t e = static_cast<std::size_t>(e64);
#else
      for (std::size_t e = 0; e < num_edges; ++e) {
#endif
        const std::size_t i = static_cast<std::size_t>(edges_i[e]);
        const std::size_t j = static_cast<std::size_t>(edges_j[e]);

        const double r_perm = dot_perm_gather(Z + i * cols, Z + j * cols, perm_buf, cols);
        if (std::fabs(r_perm) >= out_p_values[e]) {
          out_exceed[e] += 1U;
        }
      }
    } else {
#ifdef BRNPERM_HAS_OPENMP
#pragma omp parallel for schedule(static)
      for (std::int64_t e64 = 0; e64 < static_cast<std::int64_t>(num_edges); ++e64) {
        const std::size_t e = static_cast<std::size_t>(e64);
#else
      for (std::size_t e = 0; e < num_edges; ++e) {
#endif
        const std::size_t i = static_cast<std::size_t>(edges_i[e]);
        const std::size_t j = static_cast<std::size_t>(edges_j[e]);

        const double r_perm = dot_perm_gather(Z + i * cols, Z + j * cols, perm_buf, cols);
        if (r_perm >= out_r_obs[e]) {
          out_exceed[e] += 1U;
        }
      }
    }
  }

  const double denom = static_cast<double>(K) + 1.0;
  for (std::size_t e = 0; e < num_edges; ++e) {
    out_p_values[e] = (1.0 + static_cast<double>(out_exceed[e])) / denom;
  }
}

std::size_t pooled_null_histogram_thread_buf_len(std::uint32_t num_bins) noexcept {
  if (num_bins == 0) {
    return 0;
  }
#ifdef BRNPERM_HAS_OPENMP
  const int t = omp_get_max_threads();
  if (t <= 0) {
    return static_cast<std::size_t>(num_bins);
  }
  return static_cast<std::size_t>(t) * static_cast<std::size_t>(num_bins);
#else
  return static_cast<std::size_t>(num_bins);
#endif
}

void pooled_null_histogram_pearson_candidates_into(
    const double* Z,
    std::size_t rows,
    std::size_t cols,
    const std::uint32_t* edges_i,
    const std::uint32_t* edges_j,
    std::size_t num_edges,
    std::uint32_t K,
    std::uint64_t seed,
    TailMode tail_mode,
    std::uint32_t* perm_buf,
    std::uint32_t num_bins,
    std::uint64_t* hist_thread_buf,
    std::uint64_t* out_hist_counts,
    double* out_r_obs) noexcept {
  (void)rows;

  if (num_edges == 0 || num_bins == 0) {
    return;
  }

  // observed correlations (candidate-only fast path)
  observed_corr_candidates_into(Z, cols, edges_i, edges_j, num_edges, out_r_obs);

  for (std::uint32_t b = 0; b < num_bins; ++b) {
    out_hist_counts[b] = 0ULL;
  }

  const std::size_t thread_buf_len = pooled_null_histogram_thread_buf_len(num_bins);
  for (std::size_t i = 0; i < thread_buf_len; ++i) {
    hist_thread_buf[i] = 0ULL;
  }

  const HistogramSpec spec = histogram_spec(tail_mode, num_bins);

  const std::uint32_t n = static_cast<std::uint32_t>(cols);
  fill_identity_permutation(perm_buf, n);
  SplitMix64 rng(seed);

  for (std::uint32_t k = 0; k < K; ++k) {
    shuffle_inplace(perm_buf, n, rng);

#ifdef BRNPERM_HAS_OPENMP
#pragma omp parallel
    {
      const int tid = omp_get_thread_num();
      std::uint64_t* local =
          hist_thread_buf + static_cast<std::size_t>(tid) * static_cast<std::size_t>(num_bins);

#pragma omp for schedule(static)
      for (std::int64_t e64 = 0; e64 < static_cast<std::int64_t>(num_edges); ++e64) {
        const std::size_t e = static_cast<std::size_t>(e64);
        const std::size_t i = static_cast<std::size_t>(edges_i[e]);
        const std::size_t j = static_cast<std::size_t>(edges_j[e]);

        const double r_perm = dot_perm_gather(Z + i * cols, Z + j * cols, perm_buf, cols);
        const double stat = (tail_mode == TailMode::TwoSidedAbs) ? std::fabs(r_perm) : r_perm;

        const std::uint32_t bin = histogram_bin_index_sample(stat, spec);
        local[bin] += 1ULL;
      }
    }
#else
    std::uint64_t* local = hist_thread_buf;
    for (std::size_t e = 0; e < num_edges; ++e) {
      const std::size_t i = static_cast<std::size_t>(edges_i[e]);
      const std::size_t j = static_cast<std::size_t>(edges_j[e]);

      const double r_perm = dot_perm_gather(Z + i * cols, Z + j * cols, perm_buf, cols);
      const double stat = (tail_mode == TailMode::TwoSidedAbs) ? std::fabs(r_perm) : r_perm;

      const std::uint32_t bin = histogram_bin_index_sample(stat, spec);
      local[bin] += 1ULL;
    }
#endif
  }

#ifdef BRNPERM_HAS_OPENMP
  const std::size_t max_threads = thread_buf_len / static_cast<std::size_t>(num_bins);
  for (std::uint32_t b = 0; b < num_bins; ++b) {
    std::uint64_t sum = 0ULL;
    for (std::size_t t = 0; t < max_threads; ++t) {
      sum += hist_thread_buf[t * static_cast<std::size_t>(num_bins) + static_cast<std::size_t>(b)];
    }
    out_hist_counts[b] = sum;
  }
#else
  for (std::uint32_t b = 0; b < num_bins; ++b) {
    out_hist_counts[b] = hist_thread_buf[b];
  }
#endif
}

// ---------------------------------------------------------------------------
// Bayesian permutation testing
// ---------------------------------------------------------------------------

static void bayesian_denom_inv_candidates_into(
    const double* var_gu,
    const std::uint32_t* edges_i,
    const std::uint32_t* edges_j,
    std::size_t num_edges,
    double* out_denom_inv) noexcept {
  for (std::size_t e = 0; e < num_edges; ++e) {
    const std::size_t i = static_cast<std::size_t>(edges_i[e]);
    const std::size_t j = static_cast<std::size_t>(edges_j[e]);

    const double vi = var_gu[i];
    const double vj = var_gu[j];
    const double denom = std::sqrt(vi * vj);
    out_denom_inv[e] = (denom > 0.0) ? (1.0 / denom) : 0.0;
  }
}

static void precompute_inv_arrays_exact(const std::uint64_t* totals,
                                        std::size_t cols,
                                        double prior_mass,
                                        double* inv_alpha0,
                                        double* inv_denom) noexcept {
  for (std::size_t s = 0; s < cols; ++s) {
    const double alpha0 = static_cast<double>(totals[s]) + prior_mass;

    const double inv0 = (alpha0 > 0.0) ? (1.0 / alpha0) : 0.0;
    inv_alpha0[s] = inv0;

    const double alpha0p1 = alpha0 + 1.0;
    const double invp1 = (alpha0p1 > 0.0) ? (1.0 / alpha0p1) : 0.0;

    inv_denom[s] = inv0 * inv0 * invp1;  // 1 / (alpha0^2 * (alpha0 + 1))
  }
}

static void bayesian_Eg_covu_candidates_into(
    const std::uint32_t* counts,
    std::size_t rows,
    std::size_t cols,
    const std::uint64_t* totals,
    const std::uint32_t* group_offsets,
    std::size_t num_groups,
    const std::uint32_t* group_samples,
    double prior_mass,
    const std::uint32_t* edges_i,
    const std::uint32_t* edges_j,
    std::size_t num_edges,
    const double* inv_denom,   // length cols
    double* out_Eg_covu) noexcept {

  if (num_edges == 0 || rows == 0 || cols == 0 || num_groups == 0) {
    return;
  }

  const double inv_G = 1.0 / static_cast<double>(num_groups);
  const double a0 = prior_mass / static_cast<double>(rows);

  for (std::size_t e = 0; e < num_edges; ++e) {
    const std::size_t i = static_cast<std::size_t>(edges_i[e]);
    const std::size_t j = static_cast<std::size_t>(edges_j[e]);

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

        if (i == j) {
          const double alpha0 = static_cast<double>(totals[s]) + prior_mass;
          const double alpha0_minus_alpha = alpha0 - alpha_i;
          sum_cov_samples += alpha_i * alpha0_minus_alpha * inv_denom[s];
        } else {
          const double alpha_j = static_cast<double>(row_j[s]) + a0;
          sum_cov_samples += -(alpha_i * alpha_j) * inv_denom[s];
        }
      }

      sum_covu_over_g += sum_cov_samples * inv_ng2;
    }

    out_Eg_covu[e] = sum_covu_over_g * inv_G;
  }
}

void permutation_test_bayesian_candidates_fast_into(
    const double* Eu,
    const double* mean_Eu,
    const double* var_gu,
    std::size_t rows,
    std::size_t num_groups,
    const std::uint32_t* edges_i,
    const std::uint32_t* edges_j,
    std::size_t num_edges,
    std::uint32_t K,
    std::uint64_t seed,
    TailMode tail_mode,
    std::uint32_t* perm_buf,
    double* denom_inv_buf,
    double* out_r_obs,
    std::uint32_t* out_exceed,
    double* out_p_values) noexcept {

  if (num_edges == 0) {
    return;
  }

  if (rows == 0 || num_groups == 0) {
    for (std::size_t e = 0; e < num_edges; ++e) {
      out_r_obs[e] = 0.0;
      out_exceed[e] = 0U;
      out_p_values[e] = 1.0;
    }
    return;
  }

  // precompute denom_inv per edge (fixed across permutations)
  bayesian_denom_inv_candidates_into(var_gu, edges_i, edges_j, num_edges, denom_inv_buf);

  const double inv_G = 1.0 / static_cast<double>(num_groups);

  // observed correlations
  for (std::size_t e = 0; e < num_edges; ++e) {
    out_exceed[e] = 0U;

    const double denom_inv = denom_inv_buf[e];
    if (!(denom_inv > 0.0)) {
      out_r_obs[e] = 0.0;
      continue;
    }

    const std::size_t i = static_cast<std::size_t>(edges_i[e]);
    const std::size_t j = static_cast<std::size_t>(edges_j[e]);

    const double* xi = Eu + i * num_groups;
    const double* xj = Eu + j * num_groups;

    const double exy = dot_contiguous(xi, xj, num_groups) * inv_G;
    const double cov = exy - (mean_Eu[i] * mean_Eu[j]);
    out_r_obs[e] = cov * denom_inv;
  }

  // for two-sided tests, stash |r_obs| in out_p_values as the comparison threshold
  if (tail_mode == TailMode::TwoSidedAbs) {
    for (std::size_t e = 0; e < num_edges; ++e) {
      out_p_values[e] = std::fabs(out_r_obs[e]);
    }
  }

  const std::uint32_t n = static_cast<std::uint32_t>(num_groups);
  fill_identity_permutation(perm_buf, n);
  SplitMix64 rng(seed);

  for (std::uint32_t k = 0; k < K; ++k) {
    shuffle_inplace(perm_buf, n, rng);

    if (tail_mode == TailMode::TwoSidedAbs) {
#ifdef BRNPERM_HAS_OPENMP
#pragma omp parallel for schedule(static)
      for (std::int64_t e64 = 0; e64 < static_cast<std::int64_t>(num_edges); ++e64) {
        const std::size_t e = static_cast<std::size_t>(e64);
#else
      for (std::size_t e = 0; e < num_edges; ++e) {
#endif
        const double denom_inv = denom_inv_buf[e];
        if (!(denom_inv > 0.0)) {
          continue;
        }

        const std::size_t i = static_cast<std::size_t>(edges_i[e]);
        const std::size_t j = static_cast<std::size_t>(edges_j[e]);

        const double* xi = Eu + i * num_groups;
        const double* xj = Eu + j * num_groups;

        const double exy = dot_perm_gather(xi, xj, perm_buf, num_groups) * inv_G;
        const double cov = exy - (mean_Eu[i] * mean_Eu[j]);
        const double r_perm = cov * denom_inv;

        if (std::fabs(r_perm) >= out_p_values[e]) {
          out_exceed[e] += 1U;
        }
      }
    } else {
#ifdef BRNPERM_HAS_OPENMP
#pragma omp parallel for schedule(static)
      for (std::int64_t e64 = 0; e64 < static_cast<std::int64_t>(num_edges); ++e64) {
        const std::size_t e = static_cast<std::size_t>(e64);
#else
      for (std::size_t e = 0; e < num_edges; ++e) {
#endif
        const double denom_inv = denom_inv_buf[e];
        if (!(denom_inv > 0.0)) {
          continue;
        }

        const std::size_t i = static_cast<std::size_t>(edges_i[e]);
        const std::size_t j = static_cast<std::size_t>(edges_j[e]);

        const double* xi = Eu + i * num_groups;
        const double* xj = Eu + j * num_groups;

        const double exy = dot_perm_gather(xi, xj, perm_buf, num_groups) * inv_G;
        const double cov = exy - (mean_Eu[i] * mean_Eu[j]);
        const double r_perm = cov * denom_inv;

        if (r_perm >= out_r_obs[e]) {
          out_exceed[e] += 1U;
        }
      }
    }
  }

  const double denom = static_cast<double>(K) + 1.0;
  for (std::size_t e = 0; e < num_edges; ++e) {
    out_p_values[e] = (1.0 + static_cast<double>(out_exceed[e])) / denom;
  }
}

void pooled_null_histogram_bayesian_candidates_fast_into(
    const double* Eu,
    const double* mean_Eu,
    const double* var_gu,
    std::size_t rows,
    std::size_t num_groups,
    const std::uint32_t* edges_i,
    const std::uint32_t* edges_j,
    std::size_t num_edges,
    std::uint32_t K,
    std::uint64_t seed,
    TailMode tail_mode,
    std::uint32_t* perm_buf,
    double* denom_inv_buf,
    std::uint32_t num_bins,
    std::uint64_t* hist_thread_buf,
    std::uint64_t* out_hist_counts,
    double* out_r_obs) noexcept {

  if (num_edges == 0 || num_bins == 0) {
    return;
  }

  if (rows == 0 || num_groups == 0) {
    for (std::size_t e = 0; e < num_edges; ++e) {
      out_r_obs[e] = 0.0;
    }
    for (std::uint32_t b = 0; b < num_bins; ++b) {
      out_hist_counts[b] = 0ULL;
    }
    return;
  }

  bayesian_denom_inv_candidates_into(var_gu, edges_i, edges_j, num_edges, denom_inv_buf);

  const double inv_G = 1.0 / static_cast<double>(num_groups);

  // observed correlations
  for (std::size_t e = 0; e < num_edges; ++e) {
    const double denom_inv = denom_inv_buf[e];
    if (!(denom_inv > 0.0)) {
      out_r_obs[e] = 0.0;
      continue;
    }

    const std::size_t i = static_cast<std::size_t>(edges_i[e]);
    const std::size_t j = static_cast<std::size_t>(edges_j[e]);

    const double* xi = Eu + i * num_groups;
    const double* xj = Eu + j * num_groups;

    const double exy = dot_contiguous(xi, xj, num_groups) * inv_G;
    const double cov = exy - (mean_Eu[i] * mean_Eu[j]);
    out_r_obs[e] = cov * denom_inv;
  }

  for (std::uint32_t b = 0; b < num_bins; ++b) {
    out_hist_counts[b] = 0ULL;
  }

  const std::size_t thread_buf_len = pooled_null_histogram_thread_buf_len(num_bins);
  for (std::size_t i = 0; i < thread_buf_len; ++i) {
    hist_thread_buf[i] = 0ULL;
  }

  const HistogramSpec spec = histogram_spec(tail_mode, num_bins);

  const std::uint32_t n = static_cast<std::uint32_t>(num_groups);
  fill_identity_permutation(perm_buf, n);
  SplitMix64 rng(seed);

  for (std::uint32_t k = 0; k < K; ++k) {
    shuffle_inplace(perm_buf, n, rng);

#ifdef BRNPERM_HAS_OPENMP
#pragma omp parallel
    {
      const int tid = omp_get_thread_num();
      std::uint64_t* local =
          hist_thread_buf + static_cast<std::size_t>(tid) * static_cast<std::size_t>(num_bins);

#pragma omp for schedule(static)
      for (std::int64_t e64 = 0; e64 < static_cast<std::int64_t>(num_edges); ++e64) {
        const std::size_t e = static_cast<std::size_t>(e64);

        const double denom_inv = denom_inv_buf[e];
        if (!(denom_inv > 0.0)) {
          const std::uint32_t bin = histogram_bin_index_sample(0.0, spec);
          local[bin] += 1ULL;
          continue;
        }

        const std::size_t i = static_cast<std::size_t>(edges_i[e]);
        const std::size_t j = static_cast<std::size_t>(edges_j[e]);

        const double* xi = Eu + i * num_groups;
        const double* xj = Eu + j * num_groups;

        const double exy = dot_perm_gather(xi, xj, perm_buf, num_groups) * inv_G;
        const double cov = exy - (mean_Eu[i] * mean_Eu[j]);
        const double r_perm = cov * denom_inv;

        const double stat = (tail_mode == TailMode::TwoSidedAbs) ? std::fabs(r_perm) : r_perm;
        const std::uint32_t bin = histogram_bin_index_sample(stat, spec);
        local[bin] += 1ULL;
      }
    }
#else
    std::uint64_t* local = hist_thread_buf;
    for (std::size_t e = 0; e < num_edges; ++e) {
      const double denom_inv = denom_inv_buf[e];
      if (!(denom_inv > 0.0)) {
        const std::uint32_t bin = histogram_bin_index_sample(0.0, spec);
        local[bin] += 1ULL;
        continue;
      }

      const std::size_t i = static_cast<std::size_t>(edges_i[e]);
      const std::size_t j = static_cast<std::size_t>(edges_j[e]);

      const double* xi = Eu + i * num_groups;
      const double* xj = Eu + j * num_groups;

      const double exy = dot_perm_gather(xi, xj, perm_buf, num_groups) * inv_G;
      const double cov = exy - (mean_Eu[i] * mean_Eu[j]);
      const double r_perm = cov * denom_inv;

      const double stat = (tail_mode == TailMode::TwoSidedAbs) ? std::fabs(r_perm) : r_perm;
      const std::uint32_t bin = histogram_bin_index_sample(stat, spec);
      local[bin] += 1ULL;
    }
#endif
  }

#ifdef BRNPERM_HAS_OPENMP
  const std::size_t max_threads = thread_buf_len / static_cast<std::size_t>(num_bins);
  for (std::uint32_t b = 0; b < num_bins; ++b) {
    std::uint64_t sum = 0ULL;
    for (std::size_t t = 0; t < max_threads; ++t) {
      sum += hist_thread_buf[t * static_cast<std::size_t>(num_bins) + static_cast<std::size_t>(b)];
    }
    out_hist_counts[b] = sum;
  }
#else
  for (std::uint32_t b = 0; b < num_bins; ++b) {
    out_hist_counts[b] = hist_thread_buf[b];
  }
#endif
}

void permutation_test_bayesian_candidates_exact_into(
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
    const std::uint32_t* edges_i,
    const std::uint32_t* edges_j,
    std::size_t num_edges,
    std::uint32_t K,
    std::uint64_t seed,
    TailMode tail_mode,
    std::uint32_t* perm_buf,
    double* denom_inv_buf,
    double* Eg_covu_buf,
    double* scratch,
    double* out_r_obs,
    std::uint32_t* out_exceed,
    double* out_p_values) noexcept {

  if (num_edges == 0) {
    return;
  }

  if (rows == 0 || cols == 0 || num_groups == 0) {
    for (std::size_t e = 0; e < num_edges; ++e) {
      out_r_obs[e] = 0.0;
      out_exceed[e] = 0U;
      out_p_values[e] = 1.0;
    }
    return;
  }

  bayesian_denom_inv_candidates_into(var_gu, edges_i, edges_j, num_edges, denom_inv_buf);

  // precompute inv_denom from totals + prior_mass
  double* inv_alpha0 = scratch;
  double* inv_denom = scratch + cols;
  precompute_inv_arrays_exact(totals, cols, prior_mass, inv_alpha0, inv_denom);
  (void)inv_alpha0;

  // precompute Eg(covu(i,j,g)) per edge (not permuted)
  bayesian_Eg_covu_candidates_into(
      counts, rows, cols, totals,
      group_offsets, num_groups, group_samples,
      prior_mass,
      edges_i, edges_j, num_edges,
      inv_denom,
      Eg_covu_buf);

  const double inv_G = 1.0 / static_cast<double>(num_groups);

  // observed correlations
  for (std::size_t e = 0; e < num_edges; ++e) {
    out_exceed[e] = 0U;

    const double denom_inv = denom_inv_buf[e];
    if (!(denom_inv > 0.0)) {
      out_r_obs[e] = 0.0;
      continue;
    }

    const std::size_t i = static_cast<std::size_t>(edges_i[e]);
    const std::size_t j = static_cast<std::size_t>(edges_j[e]);

    const double* xi = Eu + i * num_groups;
    const double* xj = Eu + j * num_groups;

    const double exy = dot_contiguous(xi, xj, num_groups) * inv_G;
    const double cov_g = exy - (mean_Eu[i] * mean_Eu[j]);
    const double numerator = cov_g + Eg_covu_buf[e];
    double r = numerator * denom_inv;

    if (i == j) {
      r = 1.0;
    }
    out_r_obs[e] = r;
  }

  if (tail_mode == TailMode::TwoSidedAbs) {
    for (std::size_t e = 0; e < num_edges; ++e) {
      out_p_values[e] = std::fabs(out_r_obs[e]);
    }
  }

  const std::uint32_t n = static_cast<std::uint32_t>(num_groups);
  fill_identity_permutation(perm_buf, n);
  SplitMix64 rng(seed);

  for (std::uint32_t k = 0; k < K; ++k) {
    shuffle_inplace(perm_buf, n, rng);

    if (tail_mode == TailMode::TwoSidedAbs) {
#ifdef BRNPERM_HAS_OPENMP
#pragma omp parallel for schedule(static)
      for (std::int64_t e64 = 0; e64 < static_cast<std::int64_t>(num_edges); ++e64) {
        const std::size_t e = static_cast<std::size_t>(e64);
#else
      for (std::size_t e = 0; e < num_edges; ++e) {
#endif
        const double denom_inv = denom_inv_buf[e];
        if (!(denom_inv > 0.0)) {
          continue;
        }

        const std::size_t i = static_cast<std::size_t>(edges_i[e]);
        const std::size_t j = static_cast<std::size_t>(edges_j[e]);

        const double* xi = Eu + i * num_groups;
        const double* xj = Eu + j * num_groups;

        const double exy = dot_perm_gather(xi, xj, perm_buf, num_groups) * inv_G;
        const double cov_g = exy - (mean_Eu[i] * mean_Eu[j]);
        const double numerator = cov_g + Eg_covu_buf[e];
        const double r_perm = numerator * denom_inv;

        if (std::fabs(r_perm) >= out_p_values[e]) {
          out_exceed[e] += 1U;
        }
      }
    } else {
#ifdef BRNPERM_HAS_OPENMP
#pragma omp parallel for schedule(static)
      for (std::int64_t e64 = 0; e64 < static_cast<std::int64_t>(num_edges); ++e64) {
        const std::size_t e = static_cast<std::size_t>(e64);
#else
      for (std::size_t e = 0; e < num_edges; ++e) {
#endif
        const double denom_inv = denom_inv_buf[e];
        if (!(denom_inv > 0.0)) {
          continue;
        }

        const std::size_t i = static_cast<std::size_t>(edges_i[e]);
        const std::size_t j = static_cast<std::size_t>(edges_j[e]);

        const double* xi = Eu + i * num_groups;
        const double* xj = Eu + j * num_groups;

        const double exy = dot_perm_gather(xi, xj, perm_buf, num_groups) * inv_G;
        const double cov_g = exy - (mean_Eu[i] * mean_Eu[j]);
        const double numerator = cov_g + Eg_covu_buf[e];
        const double r_perm = numerator * denom_inv;

        if (r_perm >= out_r_obs[e]) {
          out_exceed[e] += 1U;
        }
      }
    }
  }

  const double denom = static_cast<double>(K) + 1.0;
  for (std::size_t e = 0; e < num_edges; ++e) {
    out_p_values[e] = (1.0 + static_cast<double>(out_exceed[e])) / denom;
  }
}

void pooled_null_histogram_bayesian_candidates_exact_into(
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
    const std::uint32_t* edges_i,
    const std::uint32_t* edges_j,
    std::size_t num_edges,
    std::uint32_t K,
    std::uint64_t seed,
    TailMode tail_mode,
    std::uint32_t* perm_buf,
    double* denom_inv_buf,
    double* Eg_covu_buf,
    double* scratch,
    std::uint32_t num_bins,
    std::uint64_t* hist_thread_buf,
    std::uint64_t* out_hist_counts,
    double* out_r_obs) noexcept {

  if (num_edges == 0 || num_bins == 0) {
    return;
  }

  if (rows == 0 || cols == 0 || num_groups == 0) {
    for (std::size_t e = 0; e < num_edges; ++e) {
      out_r_obs[e] = 0.0;
    }
    for (std::uint32_t b = 0; b < num_bins; ++b) {
      out_hist_counts[b] = 0ULL;
    }
    return;
  }

  bayesian_denom_inv_candidates_into(var_gu, edges_i, edges_j, num_edges, denom_inv_buf);

  double* inv_alpha0 = scratch;
  double* inv_denom = scratch + cols;
  precompute_inv_arrays_exact(totals, cols, prior_mass, inv_alpha0, inv_denom);
  (void)inv_alpha0;

  bayesian_Eg_covu_candidates_into(
      counts, rows, cols, totals,
      group_offsets, num_groups, group_samples,
      prior_mass,
      edges_i, edges_j, num_edges,
      inv_denom,
      Eg_covu_buf);

  const double inv_G = 1.0 / static_cast<double>(num_groups);

  // observed correlations
  for (std::size_t e = 0; e < num_edges; ++e) {
    const double denom_inv = denom_inv_buf[e];
    if (!(denom_inv > 0.0)) {
      out_r_obs[e] = 0.0;
      continue;
    }

    const std::size_t i = static_cast<std::size_t>(edges_i[e]);
    const std::size_t j = static_cast<std::size_t>(edges_j[e]);

    const double* xi = Eu + i * num_groups;
    const double* xj = Eu + j * num_groups;

    const double exy = dot_contiguous(xi, xj, num_groups) * inv_G;
    const double cov_g = exy - (mean_Eu[i] * mean_Eu[j]);
    const double numerator = cov_g + Eg_covu_buf[e];
    double r = numerator * denom_inv;

    if (i == j) {
      r = 1.0;
    }
    out_r_obs[e] = r;
  }

  for (std::uint32_t b = 0; b < num_bins; ++b) {
    out_hist_counts[b] = 0ULL;
  }

  const std::size_t thread_buf_len = pooled_null_histogram_thread_buf_len(num_bins);
  for (std::size_t i = 0; i < thread_buf_len; ++i) {
    hist_thread_buf[i] = 0ULL;
  }

  const HistogramSpec spec = histogram_spec(tail_mode, num_bins);

  const std::uint32_t n = static_cast<std::uint32_t>(num_groups);
  fill_identity_permutation(perm_buf, n);
  SplitMix64 rng(seed);

  for (std::uint32_t k = 0; k < K; ++k) {
    shuffle_inplace(perm_buf, n, rng);

#ifdef BRNPERM_HAS_OPENMP
#pragma omp parallel
    {
      const int tid = omp_get_thread_num();
      std::uint64_t* local =
          hist_thread_buf + static_cast<std::size_t>(tid) * static_cast<std::size_t>(num_bins);

#pragma omp for schedule(static)
      for (std::int64_t e64 = 0; e64 < static_cast<std::int64_t>(num_edges); ++e64) {
        const std::size_t e = static_cast<std::size_t>(e64);

        const double denom_inv = denom_inv_buf[e];
        if (!(denom_inv > 0.0)) {
          const std::uint32_t bin = histogram_bin_index_sample(0.0, spec);
          local[bin] += 1ULL;
          continue;
        }

        const std::size_t i = static_cast<std::size_t>(edges_i[e]);
        const std::size_t j = static_cast<std::size_t>(edges_j[e]);

        const double* xi = Eu + i * num_groups;
        const double* xj = Eu + j * num_groups;

        const double exy = dot_perm_gather(xi, xj, perm_buf, num_groups) * inv_G;
        const double cov_g = exy - (mean_Eu[i] * mean_Eu[j]);
        const double numerator = cov_g + Eg_covu_buf[e];
        const double r_perm = numerator * denom_inv;

        const double stat = (tail_mode == TailMode::TwoSidedAbs) ? std::fabs(r_perm) : r_perm;
        const std::uint32_t bin = histogram_bin_index_sample(stat, spec);
        local[bin] += 1ULL;
      }
    }
#else
    std::uint64_t* local = hist_thread_buf;
    for (std::size_t e = 0; e < num_edges; ++e) {
      const double denom_inv = denom_inv_buf[e];
      if (!(denom_inv > 0.0)) {
        const std::uint32_t bin = histogram_bin_index_sample(0.0, spec);
        local[bin] += 1ULL;
        continue;
      }

      const std::size_t i = static_cast<std::size_t>(edges_i[e]);
      const std::size_t j = static_cast<std::size_t>(edges_j[e]);

      const double* xi = Eu + i * num_groups;
      const double* xj = Eu + j * num_groups;

      const double exy = dot_perm_gather(xi, xj, perm_buf, num_groups) * inv_G;
      const double cov_g = exy - (mean_Eu[i] * mean_Eu[j]);
      const double numerator = cov_g + Eg_covu_buf[e];
      const double r_perm = numerator * denom_inv;

      const double stat = (tail_mode == TailMode::TwoSidedAbs) ? std::fabs(r_perm) : r_perm;
      const std::uint32_t bin = histogram_bin_index_sample(stat, spec);
      local[bin] += 1ULL;
    }
#endif
  }

#ifdef BRNPERM_HAS_OPENMP
  const std::size_t max_threads = thread_buf_len / static_cast<std::size_t>(num_bins);
  for (std::uint32_t b = 0; b < num_bins; ++b) {
    std::uint64_t sum = 0ULL;
    for (std::size_t t = 0; t < max_threads; ++t) {
      sum += hist_thread_buf[t * static_cast<std::size_t>(num_bins) + static_cast<std::size_t>(b)];
    }
    out_hist_counts[b] = sum;
  }
#else
  for (std::uint32_t b = 0; b < num_bins; ++b) {
    out_hist_counts[b] = hist_thread_buf[b];
  }
#endif
}

}  // namespace brnperm
