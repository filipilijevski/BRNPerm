#pragma once

#include <cstddef>
#include <cstdint>

namespace brnperm {

/*
  Compute per-sample totals (column sums) from a counts matrix
  with shape (rows=m entities, cols=S samples)

*/
void compute_sample_totals_into(const std::uint32_t* counts,
                                std::size_t rows,
                                std::size_t cols,
                                std::uint64_t* out_totals) noexcept;

/*
  Scratch buffer length required by bayesian_grouped_preprocess_into and
  bayesian_corr_candidates_exact_into
*/
std::size_t bayesian_grouped_scratch_len(std::size_t cols) noexcept;

/*
  Bayesian grouped preprocessing
  
  E_g is implemented as a simple average over groups:
      E_g[x] = (1/G) sum until g of x_g
      var_g[x] = E_g[x^2] - (E_g[x])^2
*/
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
    double* out_var_gu) noexcept;

/*
  Bayesian correlation for candidate edges: fast mode (omit within-group covariance term)
  rB_fast(i,j) = cov_g(Eu_i, Eu_j) / sqrt(var_gu[i] * var_gu[j])
*/
void bayesian_corr_candidates_fast_into(
    const double* Eu,
    const double* mean_Eu,
    const double* var_gu,
    std::size_t rows,
    std::size_t num_groups,
    const std::uint32_t* edges_i,
    const std::uint32_t* edges_j,
    std::size_t num_edges,
    double* out_r) noexcept;

/*
  Bayesian correlation for candidate edges: exact mode (include within-group covariance term)
*/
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
    double* out_r) noexcept;

}  // namespace brnperm
