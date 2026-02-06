#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include "brnperm/correlation.hpp"
#include "brnperm/deterministic_rng.hpp"
#include "brnperm/multiple_testing.hpp"
#include "brnperm/permutation_test.hpp"
#include "brnperm/version.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef BRNPERM_HAS_OPENMP
#include <omp.h>
#endif

namespace py = pybind11;

namespace {

bool getenv_string(const char* key, std::string& out) {
  const char* v = std::getenv(key);
  if (v && v[0] != '\0') {
    out.assign(v);
    return true;
  }
  return false;
}

#ifdef BRNPERM_HAS_OPENMP
const char* omp_schedule_kind_to_cstr(omp_sched_t kind) noexcept {
  switch (kind) {
    case omp_sched_static:
      return "static";
    case omp_sched_dynamic:
      return "dynamic";
    case omp_sched_guided:
      return "guided";
    case omp_sched_auto:
      return "auto";
    default:
      return "unknown";
  }
}

const char* omp_proc_bind_to_cstr(omp_proc_bind_t pb) noexcept {
  switch (pb) {
    case omp_proc_bind_false:
      return "false";
    case omp_proc_bind_true:
      return "true";
    case omp_proc_bind_master:
      return "master";
    case omp_proc_bind_close:
      return "close";
    case omp_proc_bind_spread:
      return "spread";
    default:
      return "unknown";
  }
}
#endif

}  // namespace

PYBIND11_MODULE(_brnperm_ext, m) {
  m.doc() = "brnperm C++ extension module";

  m.def("version", []() { return brnperm::version(); });

  m.def(
      "openmp_info",
      [](bool verbose) {
        py::dict d;

        bool compiled = false;
        int openmp_version = 0;

        int max_threads = 1;
        int thread_limit = 1;
        int num_procs = 1;
        int dynamic = 0;
        int nested = 0;
        int max_active_levels = 1;
        int in_parallel = 0;
        int num_threads = 1;

        std::string schedule = "n/a";
        int schedule_modifier = 0;
        std::string proc_bind = "n/a";

        std::string env_omp_num_threads;
        std::string env_omp_thread_limit;
        std::string env_omp_dynamic;
        std::string env_omp_proc_bind;
        std::string env_omp_places;
        std::string env_omp_schedule;

#ifdef _OPENMP
        openmp_version = static_cast<int>(_OPENMP);
#endif

#ifdef BRNPERM_HAS_OPENMP
        compiled = true;

        max_threads = omp_get_max_threads();
        thread_limit = omp_get_thread_limit();
        num_procs = omp_get_num_procs();
        dynamic = omp_get_dynamic();
        nested = omp_get_nested();
        max_active_levels = omp_get_max_active_levels();
        in_parallel = omp_in_parallel();
        num_threads = omp_get_num_threads();

        omp_sched_t kind;
        int modifier;
        omp_get_schedule(&kind, &modifier);
        schedule = omp_schedule_kind_to_cstr(kind);
        schedule_modifier = modifier;

        proc_bind = omp_proc_bind_to_cstr(omp_get_proc_bind());

        (void)getenv_string("OMP_NUM_THREADS", env_omp_num_threads);
        (void)getenv_string("OMP_THREAD_LIMIT", env_omp_thread_limit);
        (void)getenv_string("OMP_DYNAMIC", env_omp_dynamic);
        (void)getenv_string("OMP_PROC_BIND", env_omp_proc_bind);
        (void)getenv_string("OMP_PLACES", env_omp_places);
        (void)getenv_string("OMP_SCHEDULE", env_omp_schedule);
#endif

        d["compiled_with_openmp"] = compiled;
        d["openmp_version"] = openmp_version;

        d["max_threads"] = max_threads;
        d["thread_limit"] = thread_limit;
        d["num_procs"] = num_procs;
        d["dynamic"] = dynamic;
        d["nested"] = nested;
        d["max_active_levels"] = max_active_levels;
        d["in_parallel"] = in_parallel;
        d["num_threads"] = num_threads;

        d["schedule"] = schedule;
        d["schedule_modifier"] = schedule_modifier;
        d["proc_bind"] = proc_bind;

        if (!env_omp_num_threads.empty()) {
          d["env_OMP_NUM_THREADS"] = env_omp_num_threads;
        }
        if (!env_omp_thread_limit.empty()) {
          d["env_OMP_THREAD_LIMIT"] = env_omp_thread_limit;
        }
        if (!env_omp_dynamic.empty()) {
          d["env_OMP_DYNAMIC"] = env_omp_dynamic;
        }
        if (!env_omp_proc_bind.empty()) {
          d["env_OMP_PROC_BIND"] = env_omp_proc_bind;
        }
        if (!env_omp_places.empty()) {
          d["env_OMP_PLACES"] = env_omp_places;
        }
        if (!env_omp_schedule.empty()) {
          d["env_OMP_SCHEDULE"] = env_omp_schedule;
        }

        if (verbose) {
          py::print("OpenMP info");
          py::print("  compiled_with_openmp:", compiled ? 1 : 0);
          py::print("  openmp_version:", openmp_version);
          py::print("  omp_get_num_procs:", num_procs);
          py::print("  omp_get_max_threads:", max_threads);
          py::print("  omp_get_thread_limit:", thread_limit);
          py::print("  omp_get_dynamic:", dynamic);
          py::print("  omp_get_nested:", nested);
          py::print("  omp_get_max_active_levels:", max_active_levels);
          py::print("  omp_in_parallel:", in_parallel);
          py::print("  omp_get_num_threads:", num_threads);
          py::print("  omp_get_schedule:", schedule, "modifier:", schedule_modifier);
          py::print("  omp_get_proc_bind:", proc_bind);

          if (!env_omp_num_threads.empty()) {
            py::print("  env_OMP_NUM_THREADS:", env_omp_num_threads);
          }
          if (!env_omp_thread_limit.empty()) {
            py::print("  env_OMP_THREAD_LIMIT:", env_omp_thread_limit);
          }
          if (!env_omp_dynamic.empty()) {
            py::print("  env_OMP_DYNAMIC:", env_omp_dynamic);
          }
          if (!env_omp_proc_bind.empty()) {
            py::print("  env_OMP_PROC_BIND:", env_omp_proc_bind);
          }
          if (!env_omp_places.empty()) {
            py::print("  env_OMP_PLACES:", env_omp_places);
          }
          if (!env_omp_schedule.empty()) {
            py::print("  env_OMP_SCHEDULE:", env_omp_schedule);
          }
        }

        return d;
      },
      py::arg("verbose") = true);

  py::enum_<brnperm::TailMode>(m, "TailMode")
      .value("OneSidedPositive", brnperm::TailMode::OneSidedPositive)
      .value("TwoSidedAbs", brnperm::TailMode::TwoSidedAbs);

  py::enum_<brnperm::NullMode>(m, "NullMode")
      .value("PairwisePvalues", brnperm::NullMode::PairwisePvalues)
      .value("PooledNull", brnperm::NullMode::PooledNull);

  m.def("pearson_corr", [](py::array_t<double, py::array::c_style | py::array::forcecast> x,
                           py::array_t<double, py::array::c_style | py::array::forcecast> y) {
    if (x.ndim() != 1 || y.ndim() != 1) {
      throw std::runtime_error("x and y must be 1D arrays");
    }
    if (x.shape(0) != y.shape(0)) {
      throw std::runtime_error("x and y must have the same length");
    }
    const auto n = static_cast<std::size_t>(x.shape(0));
    return brnperm::pearson_corr(x.data(), y.data(), n);
  });

  m.def("make_permutation", [](std::uint32_t n, std::uint64_t seed) {
    auto perm = brnperm::make_permutation(n, seed);
    py::array_t<std::uint32_t> out(n); // Numpy array
    auto r = out.mutable_unchecked<1>();
    for (std::uint32_t i = 0; i < n; ++i) {
      r(i) = perm[i];
    }
    return out;
  });

  m.def("center_and_normalize_rows",
        [](py::array_t<double, py::array::c_style | py::array::forcecast> x) {
          if (x.ndim() != 2) {
            throw std::runtime_error("x must be a 2D array (rows x cols)");
          }
          const std::size_t rows = static_cast<std::size_t>(x.shape(0));
          const std::size_t cols = static_cast<std::size_t>(x.shape(1));

          py::array_t<double> out({static_cast<py::ssize_t>(rows),
                                  static_cast<py::ssize_t>(cols)});

          brnperm::center_and_normalize_rows(x.data(), rows, cols, out.mutable_data());
          return out;
        });

  m.def("permutation_test_pearson_candidates",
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

  m.def("pooled_null_histogram_pearson_candidates",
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

          const std::size_t thread_len = brnperm::pooled_null_histogram_thread_buf_len(num_bins);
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

  m.def("fdr_curve_from_pooled_null_histogram",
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
}
