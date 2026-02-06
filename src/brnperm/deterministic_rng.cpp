#include "brnperm/deterministic_rng.hpp"

namespace brnperm {

std::uint64_t SplitMix64::next_u64() noexcept {
  // splitmix64 reference implementation
  std::uint64_t z = (state_ += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

std::uint32_t SplitMix64::next_u32() noexcept {
  // use the high 32 bits (although low bits would also be fine here)
  return static_cast<std::uint32_t>(next_u64() >> 32);
}

std::uint32_t rand_bounded(SplitMix64& rng, std::uint32_t bound) noexcept {
  // Lemire's method with rejection for unbiased mapping
  if (bound == 0) {
    return 0;
  }

  const std::uint32_t threshold = static_cast<std::uint32_t>(-bound) % bound;

  while (true) {
    const std::uint32_t x = rng.next_u32();
    const std::uint64_t m = static_cast<std::uint64_t>(x) * static_cast<std::uint64_t>(bound);
    const std::uint32_t l = static_cast<std::uint32_t>(m);  // low 32 bits

    // if l is in the rejection zone, retry
    // ensures unbiased mapping even when bound does not divide 2^32
    if (l < threshold) {
      continue;
    }

    // high 32 bits are in [0, bound) after unbiased mapping
    return static_cast<std::uint32_t>(m >> 32);
  }
}

void fill_identity_permutation(std::uint32_t* perm, std::uint32_t n) noexcept {
  for (std::uint32_t i = 0; i < n; ++i) {
    perm[i] = i;
  }
}

void shuffle_inplace(std::uint32_t* perm, std::uint32_t n, SplitMix64& rng) noexcept {
  // Fisher-Yates shuffle
  for (std::uint32_t i = n; i > 1; --i) {
    const std::uint32_t j = rand_bounded(rng, i);
    const std::uint32_t a = perm[i - 1];
    perm[i - 1] = perm[j];
    perm[j] = a;
  }
}

std::vector<std::uint32_t> make_permutation(std::uint32_t n, std::uint64_t seed) {
  std::vector<std::uint32_t> perm(n);
  fill_identity_permutation(perm.data(), n);

  SplitMix64 rng(seed);
  shuffle_inplace(perm.data(), n, rng);
  return perm;
}

}  // namespace brnperm
