#include "brnperm/multiple_testing.hpp"

#include <cmath> // for std::fabs

namespace brnperm {

void histogram_tail_sums_into(const std::uint64_t* hist_counts,
                              std::uint32_t num_bins,
                              std::uint64_t* out_tail_sums) noexcept {
  if (num_bins == 0) {
    return;
  }

  std::uint64_t acc = 0ULL;
  for (std::uint32_t b = num_bins; b-- > 0;) {
    acc += hist_counts[b];
    out_tail_sums[b] = acc;
  }
}

double pooled_null_prob_geq_from_tail_sums(double t,
                                           TailMode tail_mode,
                                           const std::uint64_t* tail_sums,
                                           std::uint32_t num_bins,
                                           std::uint64_t total_count) noexcept {
  if (num_bins == 0 || total_count == 0ULL) {
    return 0.0;
  }

  const HistogramSpec spec = histogram_spec(tail_mode, num_bins);
  const std::uint32_t idx = histogram_bin_index_threshold(t, spec);
  if (idx >= num_bins) {
    return 0.0;
  }

  const std::uint64_t tail_count = tail_sums[idx];
  return static_cast<double>(tail_count) / static_cast<double>(total_count);
}

void fdr_curve_from_pooled_null_tail_sums_into(
    const double* r_obs,
    std::size_t num_edges,
    TailMode tail_mode,
    const std::uint64_t* null_tail_sums,
    std::uint32_t num_bins,
    std::uint32_t K,
    const double* thresholds,
    std::size_t num_thresholds,
    std::uint64_t* out_N_t,
    double* out_FP_t,
    double* out_TP_t,
    double* out_FDR_t) noexcept {
  if (num_thresholds == 0) {
    return;
  }

  const HistogramSpec spec = histogram_spec(tail_mode, num_bins);

  for (std::size_t qi = 0; qi < num_thresholds; ++qi) {
    const double t = thresholds[qi];

    // N_t is number of observed edges with stat >= t
    std::uint64_t N = 0ULL;
    for (std::size_t e = 0; e < num_edges; ++e) {
      const double stat = (tail_mode == TailMode::TwoSidedAbs) ? std::fabs(r_obs[e]) : r_obs[e];
      if (stat >= t) {
        N += 1ULL;
      }
    }
    out_N_t[qi] = N;

    // FP_t is expected false positives
    double FP = 0.0;
    if (K > 0 && num_bins > 0) {
      const std::uint32_t idx = histogram_bin_index_threshold(t, spec);
      const std::uint64_t tail_count = (idx >= num_bins) ? 0ULL : null_tail_sums[idx];

      // when pooled across all pairs for each permutation:
      //   P_null(stat >= t) = tail_count / (K * num_pairs)
      //   FP_t = P_null * num_pairs = tail_count / K
      FP = static_cast<double>(tail_count) / static_cast<double>(K);
    }
    out_FP_t[qi] = FP;

    // TP_t is estimated true positives
    double TP = static_cast<double>(N) - FP;
    if (TP < 0.0) {
      TP = 0.0;
    }
    out_TP_t[qi] = TP;

    // FDR_t is estimated false discovery rate
    double FDR = 0.0;
    if (N > 0ULL) {
      FDR = FP / static_cast<double>(N);
      if (FDR > 1.0) {
        FDR = 1.0;
      }
    }
    out_FDR_t[qi] = FDR;
  }
}

}  // namespace brnperm
