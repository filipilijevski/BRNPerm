from __future__ import annotations

from dataclasses import dataclass
from typing import List

MASK64 = (1 << 64) - 1
MASK32 = (1 << 32) - 1


@dataclass
class SplitMix64:
    """
    Deterministic RNG matching the C++ implementation (SplitMix64)
    Reference: https://rosettacode.org/wiki/Pseudo-random_numbers/Splitmix64
    """

    state: int

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        z = (z ^ (z >> 31)) & MASK64
        return z

    def next_u32(self) -> int:
        return (self.next_u64() >> 32) & MASK32


def rand_bounded(rng: SplitMix64, bound: int) -> int:
    """
    implementation matching brnperm::rand_bounded
    we clamp to 32-bit to match the C++ implementation
    """
    bound_u32 = int(bound) & MASK32
    if bound_u32 == 0:
        return 0

    # threshold = uint32(-bound) % bound
    # uint32(-bound) == 2^32 - bound (mod 2^32)
    threshold = ((1 << 32) - bound_u32) % bound_u32

    while True:
        x = rng.next_u32()
        m = (x * bound_u32) & MASK64
        l = m & MASK32  # low 32 bits
        if l < threshold:
            continue
        return (m >> 32) & MASK32  # high 32 bits in [0, bound)


def fill_identity_permutation(n: int) -> List[int]:
    return list(range(int(n)))


def shuffle_inplace(perm: List[int], rng: SplitMix64) -> None:
    """
    Fisher-Yates shuffle matching C++ implementation
    """
    n = len(perm)
    # for i = n; i > 1; --i
    for i in range(n, 1, -1):
        j = rand_bounded(rng, i)
        perm[i - 1], perm[j] = perm[j], perm[i - 1]


def make_permutation(n: int, seed: int) -> List[int]:
    perm = fill_identity_permutation(n)
    rng = SplitMix64(int(seed) & MASK64)
    shuffle_inplace(perm, rng)
    return perm