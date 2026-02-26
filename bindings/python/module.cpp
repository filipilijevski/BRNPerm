#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include "brnperm/bayesian_grouped.hpp"
#include "brnperm/correlation.hpp"
#include "brnperm/deterministic_rng.hpp"
#include "brnperm/multiple_testing.hpp"
#include "brnperm/permutation_test.hpp"
#include "brnperm/version.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include <algorithm>

#ifdef BRNPERM_HAS_OPENMP
#include <omp.h>
#endif

namespace py = pybind11;

PYBIND11_MODULE(_brnperm_ext, m) {
  m.doc() = "brnperm C++ extension module";

  m.def("version", []() { return brnperm::version(); });

  py::enum_<brnperm::TailMode>(m, "TailMode")
      .value("OneSidedPositive", brnperm::TailMode::OneSidedPositive)
      .value("TwoSidedAbs", brnperm::TailMode::TwoSidedAbs);

  py::enum_<brnperm::NullMode>(m, "NullMode")
      .value("PairwisePvalues", brnperm::NullMode::PairwisePvalues)
      .value("PooledNull", brnperm::NullMode::PooledNull);

  py::enum_<brnperm::CorrelationMode>(m, "CorrelationMode")
      .value("Pearson", brnperm::CorrelationMode::Pearson)
      .value("BayesianFast", brnperm::CorrelationMode::BayesianFast)
      .value("BayesianExact", brnperm::CorrelationMode::BayesianExact);

  m.def(
      "pearson_corr",
      [](py::array_t<double, py::array::c_style | py::array::forcecast> x,
         py::array_t<double, py::array::c_style | py::array::forcecast> y) {
        if (x.ndim() != 1 || y.ndim() != 1) {
          throw std::runtime_error("x and y must be 1D arrays");
        }
        if (x.shape(0) != y.shape(0)) {
          throw std::runtime_error("x and y must have the same length");
        }
        const std::size_t n = static_cast<std::size_t>(x.shape(0));
        return brnperm::pearson_corr(x.data(), y.data(), n);
      });

  m.def("make_permutation", [](std::uint32_t n, std::uint64_t seed) {
    const auto perm = brnperm::make_permutation(n, seed);
    py::array_t<std::uint32_t> out(static_cast<py::ssize_t>(n));
    auto r = out.mutable_unchecked<1>();
    for (std::uint32_t i = 0; i < n; ++i) {
      r(static_cast<py::ssize_t>(i)) = perm[i];
    }
    return out;
  });

  m.def(
      "center_and_normalize_rows",
      [](py::array_t<double, py::array::c_style | py::array::forcecast> x) {
        if (x.ndim() != 2) {
          throw std::runtime_error("x must be a 2D array (rows x cols)");
        }
        const std::size_t rows = static_cast<std::size_t>(x.shape(0));
        const std::size_t cols = static_cast<std::size_t>(x.shape(1));

        py::array_t<double> out(
            {static_cast<py::ssize_t>(rows), static_cast<py::ssize_t>(cols)});

        brnperm::center_and_normalize_rows(x.data(), rows, cols, out.mutable_data());
        return out;
      });

  m.def(
      "permutation_test_pearson_candidates",
      [](py::array_t<double, py::array::c_style | py::array::forcecast> Z,
         py::array_t<std::uint32_t, py::array::c_style | py::array::forcecast> edges_i,
         py::array_t<std::uint32_t, py::array::c_style | py::array::forcecast> edges_j,
         std::uint32_t K,
         std::uint64_t seed,
         brnperm::TailMode tail_mode) {
        if (Z.ndim() != 2) {
          throw std::runtime_error("Z must be a 2D array (rows x cols)");
        }
        if (edges_i.ndim() != 1 || edges_j.ndim() != 1) {
          throw std::runtime_error("edges_i and edges_j must be 1D arrays");
        }
        if (edges_i.shape(0) != edges_j.shape(0)) {
          throw std::runtime_error("edges_i and edges_j must have the same length");
        }

        const std::size_t rows = static_cast<std::size_t>(Z.shape(0));
        const std::size_t cols = static_cast<std::size_t>(Z.shape(1));
        const std::size_t num_edges = static_cast<std::size_t>(edges_i.shape(0));

        const std::uint32_t* ei = edges_i.data();
        const std::uint32_t* ej = edges_j.data();
        for (std::size_t e = 0; e < num_edges; ++e) {
          if (static_cast<std::size_t>(ei[e]) >= rows ||
              static_cast<std::size_t>(ej[e]) >= rows) {
            throw std::runtime_error("edge index out of range for Z rows");
          }
        }

        py::array_t<double> out_r_obs(static_cast<py::ssize_t>(num_edges));
        py::array_t<std::uint32_t> out_exceed(static_cast<py::ssize_t>(num_edges));
        py::array_t<double> out_p_values(static_cast<py::ssize_t>(num_edges));

        std::vector<std::uint32_t> perm(cols);

        brnperm::permutation_test_pearson_candidates_into(
            Z.data(), rows, cols,
            edges_i.data(), edges_j.data(), num_edges,
            K, seed, tail_mode,
            perm.data(),
            out_r_obs.mutable_data(),
            out_exceed.mutable_data(),
            out_p_values.mutable_data());

        return py::make_tuple(out_r_obs, out_exceed, out_p_values);
      });

  m.def(
      "pooled_null_histogram_pearson_candidates",
      [](py::array_t<double, py::array::c_style | py::array::forcecast> Z,
         py::array_t<std::uint32_t, py::array::c_style | py::array::forcecast> edges_i,
         py::array_t<std::uint32_t, py::array::c_style | py::array::forcecast> edges_j,
         std::uint32_t K,
         std::uint64_t seed,
         brnperm::TailMode tail_mode,
         std::uint32_t num_bins) {
        if (num_bins == 0) {
          throw std::runtime_error("num_bins must be > 0");
        }
        if (Z.ndim() != 2) {
          throw std::runtime_error("Z must be a 2D array (rows x cols)");
        }
        if (edges_i.ndim() != 1 || edges_j.ndim() != 1) {
          throw std::runtime_error("edges_i and edges_j must be 1D arrays");
        }
        if (edges_i.shape(0) != edges_j.shape(0)) {
          throw std::runtime_error("edges_i and edges_j must have the same length");
        }

        const std::size_t rows = static_cast<std::size_t>(Z.shape(0));
        const std::size_t cols = static_cast<std::size_t>(Z.shape(1));
        const std::size_t num_edges = static_cast<std::size_t>(edges_i.shape(0));

        const std::uint32_t* ei = edges_i.data();
        const std::uint32_t* ej = edges_j.data();
        for (std::size_t e = 0; e < num_edges; ++e) {
          if (static_cast<std::size_t>(ei[e]) >= rows ||
              static_cast<std::size_t>(ej[e]) >= rows) {
            throw std::runtime_error("edge index out of range for Z rows");
          }
        }

        py::array_t<double> out_r_obs(static_cast<py::ssize_t>(num_edges));
        py::array_t<std::uint64_t> out_hist(static_cast<py::ssize_t>(num_bins));

        std::vector<std::uint32_t> perm(cols);

        const std::size_t thread_len =
            brnperm::pooled_null_histogram_thread_buf_len(num_bins);
        std::vector<std::uint64_t> hist_thread(thread_len, 0ULL);

        brnperm::pooled_null_histogram_pearson_candidates_into(
            Z.data(), rows, cols,
            edges_i.data(), edges_j.data(), num_edges,
            K, seed, tail_mode,
            perm.data(),
            num_bins,
            hist_thread.data(),
            out_hist.mutable_data(),
            out_r_obs.mutable_data());

        return py::make_tuple(out_r_obs, out_hist);
      },
      py::arg("Z"),
      py::arg("edges_i"),
      py::arg("edges_j"),
      py::arg("K"),
      py::arg("seed"),
      py::arg("tail_mode"),
      py::arg("num_bins") = 2001);

  m.def(
      "fdr_curve_from_pooled_null_histogram",
      [](py::array_t<double, py::array::c_style | py::array::forcecast> r_obs,
         py::array_t<std::uint64_t, py::array::c_style | py::array::forcecast> hist_counts,
         std::uint32_t K,
         brnperm::TailMode tail_mode,
         py::array_t<double, py::array::c_style | py::array::forcecast> thresholds) {
        if (r_obs.ndim() != 1) {
          throw std::runtime_error("r_obs must be a 1D array");
        }
        if (hist_counts.ndim() != 1) {
          throw std::runtime_error("hist_counts must be a 1D array");
        }
        if (thresholds.ndim() != 1) {
          throw std::runtime_error("thresholds must be a 1D array");
        }

        const std::size_t num_edges = static_cast<std::size_t>(r_obs.shape(0));
        const std::uint32_t num_bins = static_cast<std::uint32_t>(hist_counts.shape(0));
        const std::size_t num_thresholds = static_cast<std::size_t>(thresholds.shape(0));

        py::array_t<std::uint64_t> out_N(static_cast<py::ssize_t>(num_thresholds));
        py::array_t<double> out_FP(static_cast<py::ssize_t>(num_thresholds));
        py::array_t<double> out_TP(static_cast<py::ssize_t>(num_thresholds));
        py::array_t<double> out_FDR(static_cast<py::ssize_t>(num_thresholds));

        std::vector<std::uint64_t> tail_sums(num_bins, 0ULL);
        brnperm::histogram_tail_sums_into(hist_counts.data(), num_bins, tail_sums.data());

        brnperm::fdr_curve_from_pooled_null_tail_sums_into(
            r_obs.data(), num_edges,
            tail_mode,
            tail_sums.data(), num_bins, K,
            thresholds.data(), num_thresholds,
            out_N.mutable_data(),
            out_FP.mutable_data(),
            out_TP.mutable_data(),
            out_FDR.mutable_data());

        return py::make_tuple(out_N, out_FP, out_TP, out_FDR);
      });

  // ---------------------------------------------------------------------------
  // Bayesian grouped preprocessing + Bayesian correlation
  // ---------------------------------------------------------------------------

  m.def(
      "bayesian_grouped_preprocess",
      [](py::array_t<std::uint32_t, py::array::c_style | py::array::forcecast> counts,
         py::array_t<std::uint32_t, py::array::c_style | py::array::forcecast> group_offsets,
         py::array_t<std::uint32_t, py::array::c_style | py::array::forcecast> group_samples,
         py::object totals_obj,
         double prior_mass) {
        if (counts.ndim() != 2) {
          throw std::runtime_error("counts must be a 2D array (rows x samples)");
        }
        if (group_offsets.ndim() != 1) {
          throw std::runtime_error("group_offsets must be a 1D uint32 array");
        }
        if (group_samples.ndim() != 1) {
          throw std::runtime_error("group_samples must be a 1D uint32 array");
        }
        if (prior_mass <= 0.0) {
          throw std::runtime_error("prior_mass must be > 0");
        }

        const std::size_t rows = static_cast<std::size_t>(counts.shape(0));
        const std::size_t cols = static_cast<std::size_t>(counts.shape(1));

        if (rows == 0 || cols == 0) {
          throw std::runtime_error("counts must have non-zero shape");
        }

        const std::size_t off_len = static_cast<std::size_t>(group_offsets.shape(0));
        if (off_len < 2) {
          throw std::runtime_error("group_offsets must have length >= 2 (num_groups + 1)");
        }
        const std::size_t num_groups = off_len - 1;

        const std::size_t samples_len = static_cast<std::size_t>(group_samples.shape(0));

        // Validate offsets: non-decreasing and last offset == len(group_samples)
        const std::uint32_t* offs = group_offsets.data();
        std::uint32_t prev = offs[0];
        if (prev != 0U) {
          throw std::runtime_error("group_offsets[0] must be 0");
        }
        for (std::size_t k = 1; k < off_len; ++k) {
          const std::uint32_t cur = offs[k];
          if (cur < prev) {
            throw std::runtime_error("group_offsets must be non-decreasing");
          }
          prev = cur;
        }
        const std::size_t last = static_cast<std::size_t>(offs[num_groups]);
        if (last != samples_len) {
          throw std::runtime_error("group_offsets[last] must equal len(group_samples)");
        }

        // Validate sample indices are in range [0, cols)
        const std::uint32_t* gs = group_samples.data();
        for (std::size_t t = 0; t < samples_len; ++t) {
          const std::size_t s = static_cast<std::size_t>(gs[t]);
          if (s >= cols) {
            throw std::runtime_error("group_samples contains an index out of range for counts columns");
          }
        }

        // Totals: optional
        // If None then compute totals from counts
        py::array_t<std::uint64_t> totals_arr;
        if (totals_obj.is_none()) {
          totals_arr = py::array_t<std::uint64_t>(static_cast<py::ssize_t>(cols));
          brnperm::compute_sample_totals_into(
              counts.data(), rows, cols, totals_arr.mutable_data());
        } else {
          totals_arr = totals_obj.cast<py::array_t<std::uint64_t, py::array::c_style | py::array::forcecast>>();
          if (totals_arr.ndim() != 1) {
            throw std::runtime_error("totals must be a 1D uint64 array");
          }
          if (static_cast<std::size_t>(totals_arr.shape(0)) != cols) {
            throw std::runtime_error("totals length must match counts.shape[1]");
          }
        }

        py::array_t<double> out_Eu(
            {static_cast<py::ssize_t>(rows), static_cast<py::ssize_t>(num_groups)});
        py::array_t<double> out_varu(
            {static_cast<py::ssize_t>(rows), static_cast<py::ssize_t>(num_groups)});

        py::array_t<double> out_mean_Eu(static_cast<py::ssize_t>(rows));
        py::array_t<double> out_var_g_Eu(static_cast<py::ssize_t>(rows));
        py::array_t<double> out_Eg_varu(static_cast<py::ssize_t>(rows));
        py::array_t<double> out_var_gu(static_cast<py::ssize_t>(rows));

        std::vector<double> scratch(brnperm::bayesian_grouped_scratch_len(cols), 0.0);

        brnperm::bayesian_grouped_preprocess_into(
            counts.data(), rows, cols,
            totals_arr.data(),
            group_offsets.data(), num_groups, group_samples.data(),
            prior_mass,
            scratch.data(),
            out_Eu.mutable_data(),
            out_varu.mutable_data(),
            out_mean_Eu.mutable_data(),
            out_var_g_Eu.mutable_data(),
            out_Eg_varu.mutable_data(),
            out_var_gu.mutable_data());

        return py::make_tuple(out_Eu, out_varu, out_mean_Eu, out_var_g_Eu, out_Eg_varu, out_var_gu);
      },
      py::arg("counts"),
      py::arg("group_offsets"),
      py::arg("group_samples"),
      py::arg("totals") = py::none(),
      py::arg("prior_mass") = 1.0);

  m.def(
      "bayesian_corr_candidates_fast",
      [](py::array_t<double, py::array::c_style | py::array::forcecast> Eu,
         py::array_t<double, py::array::c_style | py::array::forcecast> mean_Eu,
         py::array_t<double, py::array::c_style | py::array::forcecast> var_gu,
         py::array_t<std::uint32_t, py::array::c_style | py::array::forcecast> edges_i,
         py::array_t<std::uint32_t, py::array::c_style | py::array::forcecast> edges_j) {
        if (Eu.ndim() != 2) {
          throw std::runtime_error("Eu must be a 2D float64 array (rows x groups)");
        }
        if (mean_Eu.ndim() != 1 || var_gu.ndim() != 1) {
          throw std::runtime_error("mean_Eu and var_gu must be 1D float64 arrays");
        }
        if (edges_i.ndim() != 1 || edges_j.ndim() != 1) {
          throw std::runtime_error("edges_i and edges_j must be 1D uint32 arrays");
        }
        if (edges_i.shape(0) != edges_j.shape(0)) {
          throw std::runtime_error("edges_i and edges_j must have the same length");
        }

        const std::size_t rows = static_cast<std::size_t>(Eu.shape(0));
        const std::size_t groups = static_cast<std::size_t>(Eu.shape(1));
        const std::size_t num_edges = static_cast<std::size_t>(edges_i.shape(0));

        if (static_cast<std::size_t>(mean_Eu.shape(0)) != rows ||
            static_cast<std::size_t>(var_gu.shape(0)) != rows) {
          throw std::runtime_error("mean_Eu and var_gu must have length equal to Eu.shape[0]");
        }

        const std::uint32_t* ei = edges_i.data();
        const std::uint32_t* ej = edges_j.data();
        for (std::size_t e = 0; e < num_edges; ++e) {
          if (static_cast<std::size_t>(ei[e]) >= rows ||
              static_cast<std::size_t>(ej[e]) >= rows) {
            throw std::runtime_error("edge index out of range for Eu rows");
          }
        }

        py::array_t<double> out_r(static_cast<py::ssize_t>(num_edges));

        brnperm::bayesian_corr_candidates_fast_into(
            Eu.data(), mean_Eu.data(), var_gu.data(),
            rows, groups,
            edges_i.data(), edges_j.data(), num_edges,
            out_r.mutable_data());

        return out_r;
      });

  m.def(
      "bayesian_corr_candidates_exact",
      [](py::array_t<double, py::array::c_style | py::array::forcecast> Eu,
         py::array_t<double, py::array::c_style | py::array::forcecast> mean_Eu,
         py::array_t<double, py::array::c_style | py::array::forcecast> var_gu,
         py::array_t<std::uint32_t, py::array::c_style | py::array::forcecast> counts,
         py::array_t<std::uint32_t, py::array::c_style | py::array::forcecast> group_offsets,
         py::array_t<std::uint32_t, py::array::c_style | py::array::forcecast> group_samples,
         py::array_t<std::uint32_t, py::array::c_style | py::array::forcecast> edges_i,
         py::array_t<std::uint32_t, py::array::c_style | py::array::forcecast> edges_j,
         py::object totals_obj,
         double prior_mass) {
        if (Eu.ndim() != 2) {
          throw std::runtime_error("Eu must be a 2D float64 array (rows x groups)");
        }
        if (mean_Eu.ndim() != 1 || var_gu.ndim() != 1) {
          throw std::runtime_error("mean_Eu and var_gu must be 1D float64 arrays");
        }
        if (counts.ndim() != 2) {
          throw std::runtime_error("counts must be a 2D uint32 array (rows x samples)");
        }
        if (group_offsets.ndim() != 1 || group_samples.ndim() != 1) {
          throw std::runtime_error("group_offsets and group_samples must be 1D uint32 arrays");
        }
        if (edges_i.ndim() != 1 || edges_j.ndim() != 1) {
          throw std::runtime_error("edges_i and edges_j must be 1D uint32 arrays");
        }
        if (edges_i.shape(0) != edges_j.shape(0)) {
          throw std::runtime_error("edges_i and edges_j must have the same length");
        }
        if (prior_mass <= 0.0) {
          throw std::runtime_error("prior_mass must be > 0");
        }

        const std::size_t rows = static_cast<std::size_t>(counts.shape(0));
        const std::size_t cols = static_cast<std::size_t>(counts.shape(1));

        if (static_cast<std::size_t>(Eu.shape(0)) != rows) {
          throw std::runtime_error("Eu.shape[0] must match counts.shape[0]");
        }
        if (static_cast<std::size_t>(mean_Eu.shape(0)) != rows ||
            static_cast<std::size_t>(var_gu.shape(0)) != rows) {
          throw std::runtime_error("mean_Eu and var_gu must have length equal to counts.shape[0]");
        }

        const std::size_t off_len = static_cast<std::size_t>(group_offsets.shape(0));
        if (off_len < 2) {
          throw std::runtime_error("group_offsets must have length >= 2 (num_groups + 1)");
        }
        const std::size_t num_groups = off_len - 1;

        const std::size_t Eu_groups = static_cast<std::size_t>(Eu.shape(1));
        if (Eu_groups != num_groups) {
          throw std::runtime_error("Eu.shape[1] must match (len(group_offsets) - 1)");
        }

        const std::size_t samples_len = static_cast<std::size_t>(group_samples.shape(0));

        const std::uint32_t* offs = group_offsets.data();
        if (offs[0] != 0U) {
          throw std::runtime_error("group_offsets[0] must be 0");
        }
        for (std::size_t k = 1; k < off_len; ++k) {
          if (offs[k] < offs[k - 1]) {
            throw std::runtime_error("group_offsets must be non-decreasing");
          }
        }
        const std::size_t last = static_cast<std::size_t>(offs[num_groups]);
        if (last != samples_len) {
          throw std::runtime_error("group_offsets[last] must equal len(group_samples)");
        }

        const std::uint32_t* gs = group_samples.data();
        for (std::size_t t = 0; t < samples_len; ++t) {
          const std::size_t s = static_cast<std::size_t>(gs[t]);
          if (s >= cols) {
            throw std::runtime_error("group_samples contains an index out of range for counts columns");
          }
        }

        const std::size_t num_edges = static_cast<std::size_t>(edges_i.shape(0));
        const std::uint32_t* ei = edges_i.data();
        const std::uint32_t* ej = edges_j.data();
        for (std::size_t e = 0; e < num_edges; ++e) {
          if (static_cast<std::size_t>(ei[e]) >= rows ||
              static_cast<std::size_t>(ej[e]) >= rows) {
            throw std::runtime_error("edge index out of range for counts rows");
          }
        }

        // Totals: optional
        // If None compute totals from counts
        py::array_t<std::uint64_t> totals_arr;
        if (totals_obj.is_none()) {
          totals_arr = py::array_t<std::uint64_t>(static_cast<py::ssize_t>(cols));
          brnperm::compute_sample_totals_into(
              counts.data(), rows, cols, totals_arr.mutable_data());
        } else {
          totals_arr = totals_obj.cast<py::array_t<std::uint64_t, py::array::c_style | py::array::forcecast>>();
          if (totals_arr.ndim() != 1) {
            throw std::runtime_error("totals must be a 1D uint64 array");
          }
          if (static_cast<std::size_t>(totals_arr.shape(0)) != cols) {
            throw std::runtime_error("totals length must match counts.shape[1]");
          }
        }

        std::vector<double> scratch(brnperm::bayesian_grouped_scratch_len(cols), 0.0);

        py::array_t<double> out_r(static_cast<py::ssize_t>(num_edges));

        brnperm::bayesian_corr_candidates_exact_into(
            Eu.data(), mean_Eu.data(), var_gu.data(),
            counts.data(), rows, cols,
            totals_arr.data(),
            group_offsets.data(), num_groups, group_samples.data(),
            prior_mass,
            scratch.data(),
            edges_i.data(), edges_j.data(), num_edges,
            out_r.mutable_data());

        return out_r;
      },
      py::arg("Eu"),
      py::arg("mean_Eu"),
      py::arg("var_gu"),
      py::arg("counts"),
      py::arg("group_offsets"),
      py::arg("group_samples"),
      py::arg("edges_i"),
      py::arg("edges_j"),
      py::arg("totals") = py::none(),
      py::arg("prior_mass") = 1.0);

  // ---------------------------------------------------------------------------
  // Bayesian permutation testing (fast + exact)
  // ---------------------------------------------------------------------------

  m.def(
      "permutation_test_bayesian_candidates_fast",
      [](py::array_t<double, py::array::c_style | py::array::forcecast> Eu,
         py::array_t<double, py::array::c_style | py::array::forcecast> mean_Eu,
         py::array_t<double, py::array::c_style | py::array::forcecast> var_gu,
         py::array_t<std::uint32_t, py::array::c_style | py::array::forcecast> edges_i,
         py::array_t<std::uint32_t, py::array::c_style | py::array::forcecast> edges_j,
         std::uint32_t K,
         std::uint64_t seed,
         brnperm::TailMode tail_mode) {
        if (Eu.ndim() != 2) {
          throw std::runtime_error("Eu must be a 2D float64 array (rows x groups)");
        }
        if (mean_Eu.ndim() != 1 || var_gu.ndim() != 1) {
          throw std::runtime_error("mean_Eu and var_gu must be 1D float64 arrays");
        }
        if (edges_i.ndim() != 1 || edges_j.ndim() != 1) {
          throw std::runtime_error("edges_i and edges_j must be 1D uint32 arrays");
        }
        if (edges_i.shape(0) != edges_j.shape(0)) {
          throw std::runtime_error("edges_i and edges_j must have the same length");
        }

        const std::size_t rows = static_cast<std::size_t>(Eu.shape(0));
        const std::size_t groups = static_cast<std::size_t>(Eu.shape(1));
        const std::size_t num_edges = static_cast<std::size_t>(edges_i.shape(0));

        if (rows == 0 || groups == 0) {
          throw std::runtime_error("Eu must have non-zero shape");
        }
        if (static_cast<std::size_t>(mean_Eu.shape(0)) != rows ||
            static_cast<std::size_t>(var_gu.shape(0)) != rows) {
          throw std::runtime_error("mean_Eu and var_gu must have length equal to Eu.shape[0]");
        }

        const std::uint32_t* ei = edges_i.data();
        const std::uint32_t* ej = edges_j.data();
        for (std::size_t e = 0; e < num_edges; ++e) {
          if (static_cast<std::size_t>(ei[e]) >= rows ||
              static_cast<std::size_t>(ej[e]) >= rows) {
            throw std::runtime_error("edge index out of range for Eu rows");
          }
        }

        py::array_t<double> out_r_obs(static_cast<py::ssize_t>(num_edges));
        py::array_t<std::uint32_t> out_exceed(static_cast<py::ssize_t>(num_edges));
        py::array_t<double> out_p_values(static_cast<py::ssize_t>(num_edges));

        std::vector<std::uint32_t> perm(groups);
        std::vector<double> denom_inv(num_edges, 0.0);

        brnperm::permutation_test_bayesian_candidates_fast_into(
            Eu.data(), mean_Eu.data(), var_gu.data(),
            rows, groups,
            edges_i.data(), edges_j.data(), num_edges,
            K, seed, tail_mode,
            perm.data(),
            denom_inv.data(),
            out_r_obs.mutable_data(),
            out_exceed.mutable_data(),
            out_p_values.mutable_data());

        return py::make_tuple(out_r_obs, out_exceed, out_p_values);
      });

  m.def(
      "pooled_null_histogram_bayesian_candidates_fast",
      [](py::array_t<double, py::array::c_style | py::array::forcecast> Eu,
         py::array_t<double, py::array::c_style | py::array::forcecast> mean_Eu,
         py::array_t<double, py::array::c_style | py::array::forcecast> var_gu,
         py::array_t<std::uint32_t, py::array::c_style | py::array::forcecast> edges_i,
         py::array_t<std::uint32_t, py::array::c_style | py::array::forcecast> edges_j,
         std::uint32_t K,
         std::uint64_t seed,
         brnperm::TailMode tail_mode,
         std::uint32_t num_bins) {
        if (num_bins == 0) {
          throw std::runtime_error("num_bins must be > 0");
        }
        if (Eu.ndim() != 2) {
          throw std::runtime_error("Eu must be a 2D float64 array (rows x groups)");
        }
        if (mean_Eu.ndim() != 1 || var_gu.ndim() != 1) {
          throw std::runtime_error("mean_Eu and var_gu must be 1D float64 arrays");
        }
        if (edges_i.ndim() != 1 || edges_j.ndim() != 1) {
          throw std::runtime_error("edges_i and edges_j must be 1D uint32 arrays");
        }
        if (edges_i.shape(0) != edges_j.shape(0)) {
          throw std::runtime_error("edges_i and edges_j must have the same length");
        }

        const std::size_t rows = static_cast<std::size_t>(Eu.shape(0));
        const std::size_t groups = static_cast<std::size_t>(Eu.shape(1));
        const std::size_t num_edges = static_cast<std::size_t>(edges_i.shape(0));

        if (rows == 0 || groups == 0) {
          throw std::runtime_error("Eu must have non-zero shape");
        }
        if (static_cast<std::size_t>(mean_Eu.shape(0)) != rows ||
            static_cast<std::size_t>(var_gu.shape(0)) != rows) {
          throw std::runtime_error("mean_Eu and var_gu must have length equal to Eu.shape[0]");
        }

        const std::uint32_t* ei = edges_i.data();
        const std::uint32_t* ej = edges_j.data();
        for (std::size_t e = 0; e < num_edges; ++e) {
          if (static_cast<std::size_t>(ei[e]) >= rows ||
              static_cast<std::size_t>(ej[e]) >= rows) {
            throw std::runtime_error("edge index out of range for Eu rows");
          }
        }

        py::array_t<double> out_r_obs(static_cast<py::ssize_t>(num_edges));
        py::array_t<std::uint64_t> out_hist(static_cast<py::ssize_t>(num_bins));

        std::vector<std::uint32_t> perm(groups);
        std::vector<double> denom_inv(num_edges, 0.0);

        const std::size_t thread_len = brnperm::pooled_null_histogram_thread_buf_len(num_bins);
        std::vector<std::uint64_t> hist_thread(thread_len, 0ULL);

        brnperm::pooled_null_histogram_bayesian_candidates_fast_into(
            Eu.data(), mean_Eu.data(), var_gu.data(),
            rows, groups,
            edges_i.data(), edges_j.data(), num_edges,
            K, seed, tail_mode,
            perm.data(),
            denom_inv.data(),
            num_bins,
            hist_thread.data(),
            out_hist.mutable_data(),
            out_r_obs.mutable_data());

        return py::make_tuple(out_r_obs, out_hist);
      },
      py::arg("Eu"),
      py::arg("mean_Eu"),
      py::arg("var_gu"),
      py::arg("edges_i"),
      py::arg("edges_j"),
      py::arg("K"),
      py::arg("seed"),
      py::arg("tail_mode"),
      py::arg("num_bins") = 2001);

  m.def(
      "permutation_test_bayesian_candidates_exact",
      [](py::array_t<double, py::array::c_style | py::array::forcecast> Eu,
         py::array_t<double, py::array::c_style | py::array::forcecast> mean_Eu,
         py::array_t<double, py::array::c_style | py::array::forcecast> var_gu,
         py::array_t<std::uint32_t, py::array::c_style | py::array::forcecast> counts,
         py::array_t<std::uint32_t, py::array::c_style | py::array::forcecast> group_offsets,
         py::array_t<std::uint32_t, py::array::c_style | py::array::forcecast> group_samples,
         py::array_t<std::uint32_t, py::array::c_style | py::array::forcecast> edges_i,
         py::array_t<std::uint32_t, py::array::c_style | py::array::forcecast> edges_j,
         std::uint32_t K,
         std::uint64_t seed,
         brnperm::TailMode tail_mode,
         py::object totals_obj,
         double prior_mass) {
        if (Eu.ndim() != 2) {
          throw std::runtime_error("Eu must be a 2D float64 array (rows x groups)");
        }
        if (mean_Eu.ndim() != 1 || var_gu.ndim() != 1) {
          throw std::runtime_error("mean_Eu and var_gu must be 1D float64 arrays");
        }
        if (counts.ndim() != 2) {
          throw std::runtime_error("counts must be a 2D uint32 array (rows x samples)");
        }
        if (group_offsets.ndim() != 1 || group_samples.ndim() != 1) {
          throw std::runtime_error("group_offsets and group_samples must be 1D uint32 arrays");
        }
        if (edges_i.ndim() != 1 || edges_j.ndim() != 1) {
          throw std::runtime_error("edges_i and edges_j must be 1D uint32 arrays");
        }
        if (edges_i.shape(0) != edges_j.shape(0)) {
          throw std::runtime_error("edges_i and edges_j must have the same length");
        }
        if (prior_mass <= 0.0) {
          throw std::runtime_error("prior_mass must be > 0");
        }

        const std::size_t rows = static_cast<std::size_t>(counts.shape(0));
        const std::size_t cols = static_cast<std::size_t>(counts.shape(1));

        if (static_cast<std::size_t>(Eu.shape(0)) != rows) {
          throw std::runtime_error("Eu.shape[0] must match counts.shape[0]");
        }
        if (static_cast<std::size_t>(mean_Eu.shape(0)) != rows ||
            static_cast<std::size_t>(var_gu.shape(0)) != rows) {
          throw std::runtime_error("mean_Eu and var_gu must have length equal to counts.shape[0]");
        }

        const std::size_t off_len = static_cast<std::size_t>(group_offsets.shape(0));
        if (off_len < 2) {
          throw std::runtime_error("group_offsets must have length >= 2 (num_groups + 1)");
        }
        const std::size_t num_groups = off_len - 1;

        const std::size_t Eu_groups = static_cast<std::size_t>(Eu.shape(1));
        if (Eu_groups != num_groups) {
          throw std::runtime_error("Eu.shape[1] must match (len(group_offsets) - 1)");
        }

        const std::size_t samples_len = static_cast<std::size_t>(group_samples.shape(0));

        const std::uint32_t* offs = group_offsets.data();
        if (offs[0] != 0U) {
          throw std::runtime_error("group_offsets[0] must be 0");
        }
        for (std::size_t k = 1; k < off_len; ++k) {
          if (offs[k] < offs[k - 1]) {
            throw std::runtime_error("group_offsets must be non-decreasing");
          }
        }
        const std::size_t last = static_cast<std::size_t>(offs[num_groups]);
        if (last != samples_len) {
          throw std::runtime_error("group_offsets[last] must equal len(group_samples)");
        }

        const std::uint32_t* gs = group_samples.data();
        for (std::size_t t = 0; t < samples_len; ++t) {
          const std::size_t s = static_cast<std::size_t>(gs[t]);
          if (s >= cols) {
            throw std::runtime_error("group_samples contains an index out of range for counts columns");
          }
        }

        const std::size_t num_edges = static_cast<std::size_t>(edges_i.shape(0));
        const std::uint32_t* ei = edges_i.data();
        const std::uint32_t* ej = edges_j.data();
        for (std::size_t e = 0; e < num_edges; ++e) {
          if (static_cast<std::size_t>(ei[e]) >= rows ||
              static_cast<std::size_t>(ej[e]) >= rows) {
            throw std::runtime_error("edge index out of range for counts rows");
          }
        }

        // Totals optional
        // If None compute totals from counts
        py::array_t<std::uint64_t> totals_arr;
        if (totals_obj.is_none()) {
          totals_arr = py::array_t<std::uint64_t>(static_cast<py::ssize_t>(cols));
          brnperm::compute_sample_totals_into(
              counts.data(), rows, cols, totals_arr.mutable_data());
        } else {
          totals_arr = totals_obj.cast<py::array_t<std::uint64_t, py::array::c_style | py::array::forcecast>>();
          if (totals_arr.ndim() != 1) {
            throw std::runtime_error("totals must be a 1D uint64 array");
          }
          if (static_cast<std::size_t>(totals_arr.shape(0)) != cols) {
            throw std::runtime_error("totals length must match counts.shape[1]");
          }
        }

        py::array_t<double> out_r_obs(static_cast<py::ssize_t>(num_edges));
        py::array_t<std::uint32_t> out_exceed(static_cast<py::ssize_t>(num_edges));
        py::array_t<double> out_p_values(static_cast<py::ssize_t>(num_edges));

        std::vector<std::uint32_t> perm(num_groups);
        std::vector<double> denom_inv(num_edges, 0.0);
        std::vector<double> Eg_covu(num_edges, 0.0);
        std::vector<double> scratch(brnperm::bayesian_grouped_scratch_len(cols), 0.0);

        brnperm::permutation_test_bayesian_candidates_exact_into(
            Eu.data(), mean_Eu.data(), var_gu.data(),
            counts.data(), rows, cols,
            totals_arr.data(),
            group_offsets.data(), num_groups, group_samples.data(),
            prior_mass,
            edges_i.data(), edges_j.data(), num_edges,
            K, seed, tail_mode,
            perm.data(),
            denom_inv.data(),
            Eg_covu.data(),
            scratch.data(),
            out_r_obs.mutable_data(),
            out_exceed.mutable_data(),
            out_p_values.mutable_data());

        return py::make_tuple(out_r_obs, out_exceed, out_p_values);
      },
      py::arg("Eu"),
      py::arg("mean_Eu"),
      py::arg("var_gu"),
      py::arg("counts"),
      py::arg("group_offsets"),
      py::arg("group_samples"),
      py::arg("edges_i"),
      py::arg("edges_j"),
      py::arg("K"),
      py::arg("seed"),
      py::arg("tail_mode"),
      py::arg("totals") = py::none(),
      py::arg("prior_mass") = 1.0);

  m.def(
      "pooled_null_histogram_bayesian_candidates_exact",
      [](py::array_t<double, py::array::c_style | py::array::forcecast> Eu,
         py::array_t<double, py::array::c_style | py::array::forcecast> mean_Eu,
         py::array_t<double, py::array::c_style | py::array::forcecast> var_gu,
         py::array_t<std::uint32_t, py::array::c_style | py::array::forcecast> counts,
         py::array_t<std::uint32_t, py::array::c_style | py::array::forcecast> group_offsets,
         py::array_t<std::uint32_t, py::array::c_style | py::array::forcecast> group_samples,
         py::array_t<std::uint32_t, py::array::c_style | py::array::forcecast> edges_i,
         py::array_t<std::uint32_t, py::array::c_style | py::array::forcecast> edges_j,
         std::uint32_t K,
         std::uint64_t seed,
         brnperm::TailMode tail_mode,
         std::uint32_t num_bins,
         py::object totals_obj,
         double prior_mass) {
        if (num_bins == 0) {
          throw std::runtime_error("num_bins must be > 0");
        }
        if (Eu.ndim() != 2) {
          throw std::runtime_error("Eu must be a 2D float64 array (rows x groups)");
        }
        if (mean_Eu.ndim() != 1 || var_gu.ndim() != 1) {
          throw std::runtime_error("mean_Eu and var_gu must be 1D float64 arrays");
        }
        if (counts.ndim() != 2) {
          throw std::runtime_error("counts must be a 2D uint32 array (rows x samples)");
        }
        if (group_offsets.ndim() != 1 || group_samples.ndim() != 1) {
          throw std::runtime_error("group_offsets and group_samples must be 1D uint32 arrays");
        }
        if (edges_i.ndim() != 1 || edges_j.ndim() != 1) {
          throw std::runtime_error("edges_i and edges_j must be 1D uint32 arrays");
        }
        if (edges_i.shape(0) != edges_j.shape(0)) {
          throw std::runtime_error("edges_i and edges_j must have the same length");
        }
        if (prior_mass <= 0.0) {
          throw std::runtime_error("prior_mass must be > 0");
        }

        const std::size_t rows = static_cast<std::size_t>(counts.shape(0));
        const std::size_t cols = static_cast<std::size_t>(counts.shape(1));

        if (static_cast<std::size_t>(Eu.shape(0)) != rows) {
          throw std::runtime_error("Eu.shape[0] must match counts.shape[0]");
        }
        if (static_cast<std::size_t>(mean_Eu.shape(0)) != rows ||
            static_cast<std::size_t>(var_gu.shape(0)) != rows) {
          throw std::runtime_error("mean_Eu and var_gu must have length equal to counts.shape[0]");
        }

        const std::size_t off_len = static_cast<std::size_t>(group_offsets.shape(0));
        if (off_len < 2) {
          throw std::runtime_error("group_offsets must have length >= 2 (num_groups + 1)");
        }
        const std::size_t num_groups = off_len - 1;

        const std::size_t Eu_groups = static_cast<std::size_t>(Eu.shape(1));
        if (Eu_groups != num_groups) {
          throw std::runtime_error("Eu.shape[1] must match (len(group_offsets) - 1)");
        }

        const std::size_t samples_len = static_cast<std::size_t>(group_samples.shape(0));

        const std::uint32_t* offs = group_offsets.data();
        if (offs[0] != 0U) {
          throw std::runtime_error("group_offsets[0] must be 0");
        }
        for (std::size_t k = 1; k < off_len; ++k) {
          if (offs[k] < offs[k - 1]) {
            throw std::runtime_error("group_offsets must be non-decreasing");
          }
        }
        const std::size_t last = static_cast<std::size_t>(offs[num_groups]);
        if (last != samples_len) {
          throw std::runtime_error("group_offsets[last] must equal len(group_samples)");
        }

        const std::uint32_t* gs = group_samples.data();
        for (std::size_t t = 0; t < samples_len; ++t) {
          const std::size_t s = static_cast<std::size_t>(gs[t]);
          if (s >= cols) {
            throw std::runtime_error("group_samples contains an index out of range for counts columns");
          }
        }

        const std::size_t num_edges = static_cast<std::size_t>(edges_i.shape(0));
        const std::uint32_t* ei = edges_i.data();
        const std::uint32_t* ej = edges_j.data();
        for (std::size_t e = 0; e < num_edges; ++e) {
          if (static_cast<std::size_t>(ei[e]) >= rows ||
              static_cast<std::size_t>(ej[e]) >= rows) {
            throw std::runtime_error("edge index out of range for counts rows");
          }
        }

        // Totals optional
        // If None compute totals from counts
        py::array_t<std::uint64_t> totals_arr;
        if (totals_obj.is_none()) {
          totals_arr = py::array_t<std::uint64_t>(static_cast<py::ssize_t>(cols));
          brnperm::compute_sample_totals_into(
              counts.data(), rows, cols, totals_arr.mutable_data());
        } else {
          totals_arr = totals_obj.cast<py::array_t<std::uint64_t, py::array::c_style | py::array::forcecast>>();
          if (totals_arr.ndim() != 1) {
            throw std::runtime_error("totals must be a 1D uint64 array");
          }
          if (static_cast<std::size_t>(totals_arr.shape(0)) != cols) {
            throw std::runtime_error("totals length must match counts.shape[1]");
          }
        }

        py::array_t<double> out_r_obs(static_cast<py::ssize_t>(num_edges));
        py::array_t<std::uint64_t> out_hist(static_cast<py::ssize_t>(num_bins));

        std::vector<std::uint32_t> perm(num_groups);
        std::vector<double> denom_inv(num_edges, 0.0);
        std::vector<double> Eg_covu(num_edges, 0.0);
        std::vector<double> scratch(brnperm::bayesian_grouped_scratch_len(cols), 0.0);

        const std::size_t thread_len = brnperm::pooled_null_histogram_thread_buf_len(num_bins);
        std::vector<std::uint64_t> hist_thread(thread_len, 0ULL);

        brnperm::pooled_null_histogram_bayesian_candidates_exact_into(
            Eu.data(), mean_Eu.data(), var_gu.data(),
            counts.data(), rows, cols,
            totals_arr.data(),
            group_offsets.data(), num_groups, group_samples.data(),
            prior_mass,
            edges_i.data(), edges_j.data(), num_edges,
            K, seed, tail_mode,
            perm.data(),
            denom_inv.data(),
            Eg_covu.data(),
            scratch.data(),
            num_bins,
            hist_thread.data(),
            out_hist.mutable_data(),
            out_r_obs.mutable_data());

        return py::make_tuple(out_r_obs, out_hist);
      },
      py::arg("Eu"),
      py::arg("mean_Eu"),
      py::arg("var_gu"),
      py::arg("counts"),
      py::arg("group_offsets"),
      py::arg("group_samples"),
      py::arg("edges_i"),
      py::arg("edges_j"),
      py::arg("K"),
      py::arg("seed"),
      py::arg("tail_mode"),
      py::arg("num_bins") = 2001,
      py::arg("totals") = py::none(),
      py::arg("prior_mass") = 1.0);

  // OpenMP helpers for Python demo script
  m.def("openmp_info", []() {
    py::dict d;

#ifdef BRNPERM_HAS_OPENMP
    d["enabled"] = py::bool_(true);

#ifdef _OPENMP
    d["openmp_macro"] = py::int_(_OPENMP);
#else
    d["openmp_macro"] = py::int_(0);
#endif

    d["max_threads"] = py::int_(omp_get_max_threads());
    d["num_procs"] = py::int_(omp_get_num_procs());
    d["thread_limit"] = py::int_(omp_get_thread_limit());
    d["dynamic"] = py::bool_(omp_get_dynamic() != 0);
    d["nested"] = py::bool_(omp_get_nested() != 0);
#else
    d["enabled"] = py::bool_(false);
    d["openmp_macro"] = py::int_(0);
    d["max_threads"] = py::int_(1);
    d["num_procs"] = py::int_(1);
    d["thread_limit"] = py::int_(1);
    d["dynamic"] = py::bool_(false);
    d["nested"] = py::bool_(false);
#endif

    return d;
  });

  m.def("openmp_set_num_threads", [](int n) {
#ifdef BRNPERM_HAS_OPENMP
    if (n <= 0) {
      throw std::runtime_error("num_threads must be > 0");
    }
    omp_set_num_threads(n);
#else
    (void)n;
    throw std::runtime_error("OpenMP is not enabled in this build");
#endif
  });
}
