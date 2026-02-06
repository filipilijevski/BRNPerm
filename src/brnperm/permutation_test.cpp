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

}  // namespace brnperm
