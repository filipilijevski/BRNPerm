#pragma once

#include <cstdint>
#include <vector>

namespace brnperm {

// deterministic RNG helper that should be stable across various platforms
// splitmix reference : 'https://rosettacode.org/wiki/Pseudo-random_numbers/Splitmix64'
class SplitMix64 {
 public:
  explicit SplitMix64(std::uint64_t seed) : state_(seed) {}

  // returns 64-bit pseudo-random number
  std::uint64_t next_u64() noexcept;

  // returns 32-bit pseudo-random number from next_u64()
  std::uint32_t next_u32() noexcept;

 private:
  std::uint64_t state_;
};

// unbiased random integer in [0, bound)
// does not rely on std::uniform_int_distribution (implementation specific on different platforms)
std::uint32_t rand_bounded(SplitMix64& rng, std::uint32_t bound) noexcept;

// fill perm[0..n-1] = 0..n-1.
void fill_identity_permutation(std::uint32_t* perm, std::uint32_t n) noexcept;

// Fisher-Yates shuffle
void shuffle_inplace(std::uint32_t* perm, std::uint32_t n, SplitMix64& rng) noexcept;

// helper that allocates and returns a permutation
std::vector<std::uint32_t> make_permutation(std::uint32_t n, std::uint64_t seed);

}  // namespace brnperm
