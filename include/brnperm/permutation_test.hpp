#pragma once

#include <cstddef>
#include <cstdint>

namespace brnperm {

/*
  TailMode determines how to count when our perm corr >= obs corr
  when converting a permutation distribution into a p-value
  or when pooling null stats
*/
enum class TailMode : std::uint8_t {
  OneSidedPositive = 0,
  TwoSidedAbs = 1,
};

/*
  NullMode to show how permutation testing results are summarized
  - PairwisePvalues maintain counts in excess per edge and output p-values per edge
  - PooledNull pools permuted correlations across all edges and permutations into a single
  null histogram and then uses this to estimate tail probabilities and FDR(t)
*/
enum class NullMode : std::uint8_t {
  PairwisePvalues = 0,
  PooledNull = 1,
};

/*
  CorrelationMode defines which correlation statistic is used
  - Pearson: standard Pearson correlation on centered+normalized rows Z
  - BayesianFast: Bayesian correlation omitting within-group covariance term
  - BayesianExact: Bayesian correlation including within-group covariance term
*/
enum class CorrelationMode : std::uint8_t {
  Pearson = 0,
  BayesianFast = 1,
  BayesianExact = 2,
};

/*
  defines a uniform binning of a test statistic
  test statistic s defined by tail_mode

  histogram has num_bins uniform bins over [min_value, max_value]
  scale = num_bins / (max_value - min_value)
*/
struct HistogramSpec {
  double min_value = 0.0;
  double max_value = 1.0;
  double scale = 0.0;
  std::uint32_t num_bins = 0;
};

inline HistogramSpec histogram_spec(TailMode tail_mode,
                                    std::uint32_t num_bins) noexcept {
  HistogramSpec spec;
  spec.num_bins = num_bins;

  if (tail_mode == TailMode::OneSidedPositive) {
    spec.min_value = -1.0;
    spec.max_value = 1.0;
  } else {
    spec.min_value = 0.0;
    spec.max_value = 1.0;
  }

  const double width = spec.max_value - spec.min_value;
  spec.scale = (num_bins > 0 && width > 0.0) ? (static_cast<double>(num_bins) / width) : 0.0;
  return spec;
}

/*
  bin mapping for samples (values from computations) clamps into [0, num_bins-1]
*/
inline std::uint32_t histogram_bin_index_sample(double value,
                                                const HistogramSpec& spec) noexcept {
  if (spec.num_bins == 0) {
    return 0;
  }

  // value <= min or value is NaN
  if (!(value > spec.min_value)) {
    return 0;
  }
  // value >= max or value is NaN
  if (!(value < spec.max_value)) {
    return spec.num_bins - 1;
  }

  const double x = (value - spec.min_value) * spec.scale;
  std::uint32_t idx = static_cast<std::uint32_t>(x);
  if (idx >= spec.num_bins) {
    idx = spec.num_bins - 1;
  }
  return idx;
}

/*
  bin mapping for thresholds t
  if t > max_value, we return num_bins as a sentinel since the tail is empty
  if t is NaN, we set to 0 (like t <= min) to avoid undefined behavior
*/
inline std::uint32_t histogram_bin_index_threshold(double t,
                                                   const HistogramSpec& spec) noexcept {
  if (spec.num_bins == 0) {
    return 0;
  }

  // t <= min OR t is NaN
  if (!(t > spec.min_value)) {
    return 0;
  }
  // t > max OR t is NaN
  if (!(t <= spec.max_value)) {
    return spec.num_bins;  // sentinel -> empty tail
  }

  const double x = (t - spec.min_value) * spec.scale;
  std::uint32_t idx = static_cast<std::uint32_t>(x);
  if (idx >= spec.num_bins) {
    // if t == max_value due to rounding
    idx = spec.num_bins - 1;
  }
  return idx;
}

/*
  core permutation test for candidate edges using pre-normalized rows Z
*/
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
    double* out_p_values) noexcept;

/*
  helper for required length of hist_thread_buf for pooled null histogram
    if OpenMP is enabled this is: omp_get_max_threads() * num_bins
    otherwise: num_bins
*/
std::size_t pooled_null_histogram_thread_buf_len(std::uint32_t num_bins) noexcept;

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
    double* out_r_obs) noexcept;

// ---------------------------------------------------------------------------
// Bayesian permutation testing
// Permute group indices in the cross-group covariance term only
// Denominator uses var_gu[i] and var_gu[j] (fixed across permutations)
// ---------------------------------------------------------------------------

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
    std::uint32_t* perm_buf,      // length = num_groups
    double* denom_inv_buf,        // length = num_edges
    double* out_r_obs,            // length = num_edges
    std::uint32_t* out_exceed,    // length = num_edges
    double* out_p_values) noexcept;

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
    std::uint32_t* perm_buf,      // length = num_groups
    double* denom_inv_buf,        // length = num_edges
    std::uint32_t num_bins,
    std::uint64_t* hist_thread_buf,
    std::uint64_t* out_hist_counts,
    double* out_r_obs) noexcept;

/*
  Exact Bayesian permutation mode:
  Adds Eg(covu(i,j,g)) term without permutation
  Only the cross-group covariance term uses the permuted group index mapping

  scratch must have length >= 2 * cols (e.g. bayesian_grouped_scratch_len(cols))
*/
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
    std::uint32_t* perm_buf,      // length = num_groups
    double* denom_inv_buf,        // length = num_edges
    double* Eg_covu_buf,          // length = num_edges
    double* scratch,              // length >= 2 * cols
    double* out_r_obs,            // length = num_edges
    std::uint32_t* out_exceed,    // length = num_edges
    double* out_p_values) noexcept;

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
    std::uint32_t* perm_buf,      // length = num_groups
    double* denom_inv_buf,        // length = num_edges
    double* Eg_covu_buf,          // length = num_edges
    double* scratch,              // length >= 2 * cols
    std::uint32_t num_bins,
    std::uint64_t* hist_thread_buf,
    std::uint64_t* out_hist_counts,
    double* out_r_obs) noexcept;

}  // namespace brnperm
