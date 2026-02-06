#pragma once

#include "brnperm/permutation_test.hpp"

#include <cstddef>
#include <cstdint>

namespace brnperm {

/*
  compute tail sums for histogram:
    out_tail[b] = sum_{k=b..num_bins-1} hist[k]
  makes repeated tail probability queries O(1)
*/
void histogram_tail_sums_into(const std::uint64_t* hist_counts,
                              std::uint32_t num_bins,
                              std::uint64_t* out_tail_sums) noexcept;

/*
  estimate pooled null tail probability:
    P_null(stat >= t) ~= tail_sums[bin(t)] / total_count
  where total_count = K * num_pairs (when pooled across num_pairs edges) (should be the case)
*/
double pooled_null_prob_geq_from_tail_sums(double t,
                                           TailMode tail_mode,
                                           const std::uint64_t* tail_sums,
                                           std::uint32_t num_bins,
                                           std::uint64_t total_count) noexcept;

/*
  compute FDR curve at a set of thresholds t using pooled null distribution:
*/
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
    double* out_FDR_t) noexcept;

}  // namespace brnperm
