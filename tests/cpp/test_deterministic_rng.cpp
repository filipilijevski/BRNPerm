#include "brnperm/deterministic_rng.hpp"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cstdint>
#include <vector>

TEST_CASE("rand_bounded always returns < bound") {
  brnperm::SplitMix64 rng(1234567);

  struct Case {
    std::uint32_t bound;
    std::uint32_t iters;
  };

  const Case cases[] = {
      {1U, 200000U},
      {2U, 200000U},
      {3U, 200000U},
      {10U, 200000U},
      {97U, 200000U},
      {256U, 200000U},
      {1000U, 200000U},
      {1000000000U, 50000U},
      {0xFFFFFFFFU, 50000U},
  };

  for (const auto& c : cases) {
    for (std::uint32_t i = 0; i < c.iters; ++i) {
      const std::uint32_t r = brnperm::rand_bounded(rng, c.bound);
      REQUIRE(r < c.bound);
    }
  }
}

TEST_CASE("make_permutation deterministic") {
  const auto p1 = brnperm::make_permutation(10, 123);
  const auto p2 = brnperm::make_permutation(10, 123);
  REQUIRE(p1 == p2);

  auto sorted = p1;
  std::sort(sorted.begin(), sorted.end());
  for (std::uint32_t i = 0; i < 10; ++i) {
    REQUIRE(sorted[i] == i);
  }
}

TEST_CASE("shuffle_inplace deterministic given same seed and same start state") {
  std::vector<std::uint32_t> a(16);
  std::vector<std::uint32_t> b(16);

  brnperm::fill_identity_permutation(a.data(), static_cast<std::uint32_t>(a.size()));
  brnperm::fill_identity_permutation(b.data(), static_cast<std::uint32_t>(b.size()));

  brnperm::SplitMix64 rng1(999);
  brnperm::SplitMix64 rng2(999);

  brnperm::shuffle_inplace(a.data(), static_cast<std::uint32_t>(a.size()), rng1);
  brnperm::shuffle_inplace(b.data(), static_cast<std::uint32_t>(b.size()), rng2);

  REQUIRE(a == b);

  auto sorted = a;
  std::sort(sorted.begin(), sorted.end());
  for (std::uint32_t i = 0; i < sorted.size(); ++i) {
    REQUIRE(sorted[i] == i);
  }
}
