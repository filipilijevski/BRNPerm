#include "brnperm/correlation.hpp"
#include "brnperm/multiple_testing.hpp"
#include "brnperm/permutation_test.hpp"
#include "brnperm/version.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {

void print_usage() {
  std::cout << "brnperm (version " << brnperm::version() << ")\n";
  std::cout << "Usage:\n";
  std::cout << "  brnperm_cli version\n";
  std::cout << "  brnperm_cli permute-pearson-demo\n";
  std::cout << "  brnperm_cli pooled-null\n";
}

struct EdgeResult {
  std::uint32_t i = 0;
  std::uint32_t j = 0;
  double r = 0.0;
  double p = 1.0;
};

std::vector<std::uint32_t> make_all_pairs_i(std::size_t rows) {
  const std::size_t E = (rows * (rows - 1)) / 2;
  std::vector<std::uint32_t> ei(E);
  std::vector<std::uint32_t> ej(E);

  std::size_t k = 0;
  for (std::uint32_t i = 0; i < static_cast<std::uint32_t>(rows); ++i) {
    for (std::uint32_t j = i + 1; j < static_cast<std::uint32_t>(rows); ++j) {
      ei[k] = i;
      ej[k] = j;
      k += 1;
    }
  }

  // pack into one vector (ei followed by ej) to avoid returning a pair
  ei.insert(ei.end(), ej.begin(), ej.end());
  return ei;
}

void build_demo_matrix(std::size_t rows, std::size_t cols, std::vector<double>& out_A) {
  out_A.assign(rows * cols, 0.0);

  auto set_row = [&](std::size_t r, const std::vector<double>& v) {
    for (std::size_t c = 0; c < cols; ++c) {
      out_A[r * cols + c] = v[c];
    }
  };

  // 10x10 synthetic example 
  set_row(0, {1,2,3,4,5,6,7,8,9,10});
  set_row(1, {2,4,6,8,10,12,14,16,18,20});
  set_row(2, {10,9,8,7,6,5,4,3,2,1});
  set_row(3, {1,1,2,2,3,3,4,4,5,5});
  set_row(4, {5,4,3,2,1,0,-1,-2,-3,-4});
  set_row(5, {1,0,1,0,1,0,1,0,1,0});
  set_row(6, {0,1,0,1,0,1,0,1,0,1});
  set_row(7, {7,7,7,7,7,7,7,7,7,7});
  set_row(8, {1,3,5,7,9,11,13,15,17,19});
  set_row(9, {1,2,1,2,1,2,1,2,1,2});
}

int permute_pearson_demo() {
  const std::size_t rows = 10;
  const std::size_t cols = 10;

  std::vector<double> A;
  build_demo_matrix(rows, cols, A);

  std::vector<double> Z(rows * cols);
  brnperm::center_and_normalize_rows(A.data(), rows, cols, Z.data());

  // build all pairs i < j
  std::vector<std::uint32_t> packed = make_all_pairs_i(rows);
  const std::size_t E = (rows * (rows - 1)) / 2;

  const std::uint32_t* edges_i = packed.data();
  const std::uint32_t* edges_j = packed.data() + E;

  const std::uint32_t K = 500;
  const std::uint64_t seed = 123;

  std::vector<double> r_obs(E, 0.0);
  std::vector<std::uint32_t> exceed(E, 0U);
  std::vector<double> p_values(E, 1.0);
  std::vector<std::uint32_t> perm(cols, 0U);

  brnperm::permutation_test_pearson_candidates_into(
      Z.data(), rows, cols,
      edges_i, edges_j, E,
      K, seed,
      brnperm::TailMode::OneSidedPositive,
      perm.data(),
      r_obs.data(), exceed.data(), p_values.data());

  std::vector<EdgeResult> results;
  results.reserve(E);
  for (std::size_t e = 0; e < E; ++e) {
    EdgeResult er;
    er.i = edges_i[e];
    er.j = edges_j[e];
    er.r = r_obs[e];
    er.p = p_values[e];
    results.push_back(er);
  }

  std::sort(results.begin(), results.end(),
            [](const EdgeResult& a, const EdgeResult& b) {
              if (a.p != b.p) return a.p < b.p;
              return a.r > b.r;
            });

  std::cout << "permute-pearson-demo results\n";
  std::cout << "rows=" << rows << " cols=" << cols << "\n";
  std::cout << "K=" << K << " seed=" << seed << "\n";
  std::cout << "TailMode=OneSidedPositive\n\n";

  const std::size_t to_print = std::min<std::size_t>(10, results.size());
  std::cout << "Top edges by smallest p-value\n";
  for (std::size_t k = 0; k < to_print; ++k) {
    const auto& e = results[k];
    std::cout << "edge (" << e.i << "," << e.j << "): "
              << "r_obs=" << e.r
              << " p=" << e.p << "\n";
  }

  return 0;
}

int pooled_null_demo() {
  const std::size_t rows = 10;
  const std::size_t cols = 10;

  std::vector<double> A;
  build_demo_matrix(rows, cols, A);

  std::vector<double> Z(rows * cols);
  brnperm::center_and_normalize_rows(A.data(), rows, cols, Z.data());

  // all pairs i < j
  std::vector<std::uint32_t> packed = make_all_pairs_i(rows);
  const std::size_t E = (rows * (rows - 1)) / 2;

  const std::uint32_t* edges_i = packed.data();
  const std::uint32_t* edges_j = packed.data() + E;

  const std::uint32_t K = 500;
  const std::uint64_t seed = 123;
  const brnperm::TailMode tail_mode = brnperm::TailMode::OneSidedPositive;
  const std::uint32_t num_bins = 201;

  std::vector<double> r_obs(E, 0.0);
  std::vector<std::uint64_t> hist(num_bins, 0ULL);
  std::vector<std::uint32_t> perm(cols, 0U);

  const std::size_t thread_len = brnperm::pooled_null_histogram_thread_buf_len(num_bins);
  std::vector<std::uint64_t> hist_thread(thread_len, 0ULL);

  brnperm::pooled_null_histogram_pearson_candidates_into(
      Z.data(), rows, cols,
      edges_i, edges_j, E,
      K, seed, tail_mode,
      perm.data(),
      num_bins,
      hist_thread.data(),
      hist.data(),
      r_obs.data());

  std::vector<std::uint64_t> tail_sums(num_bins, 0ULL);
  brnperm::histogram_tail_sums_into(hist.data(), num_bins, tail_sums.data());

  // thresholds for a small printed curve
  const double thresholds[] = {
      0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0
  };
  const std::size_t T = sizeof(thresholds) / sizeof(thresholds[0]);

  std::vector<std::uint64_t> N_t(T, 0ULL);
  std::vector<double> FP_t(T, 0.0);
  std::vector<double> TP_t(T, 0.0);
  std::vector<double> FDR_t(T, 0.0);

  brnperm::fdr_curve_from_pooled_null_tail_sums_into(
      r_obs.data(), E, tail_mode,
      tail_sums.data(), num_bins, K,
      thresholds, T,
      N_t.data(), FP_t.data(), TP_t.data(), FDR_t.data());

  std::cout << "pooled-null results\n";
  std::cout << "rows=" << rows << " cols=" << cols << "\n";
  std::cout << "K=" << K << " seed=" << seed << " num_bins=" << num_bins << "\n";
  std::cout << "Total pooled samples = " << (static_cast<std::uint64_t>(K) * static_cast<std::uint64_t>(E)) << "\n\n";

  std::cout << "t\tN_t\tFP_t\tTP_t\tFDR_t\n";
  for (std::size_t i = 0; i < T; ++i) {
    std::cout << thresholds[i] << "\t"
              << N_t[i] << "\t"
              << FP_t[i] << "\t"
              << TP_t[i] << "\t"
              << FDR_t[i] << "\n";
  }

  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    print_usage();
    return 0;
  }

  const std::string cmd = argv[1];

  if (cmd == "version" || cmd == "--version") {
    std::cout << brnperm::version() << "\n";
    return 0;
  }

  if (cmd == "permute-pearson-demo") {
    return permute_pearson_demo();
  }

  if (cmd == "pooled-null") {
    return pooled_null_demo();
  }

  print_usage();
  return 1;
}
