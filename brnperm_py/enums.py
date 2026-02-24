from __future__ import annotations

from enum import IntEnum


class NullMode(IntEnum):
    """
    Matches brnperm::NullMode
    """

    PairwisePvalues = 0
    PooledNull = 1


class CorrelationMode(IntEnum):
    """
    Matches brnperm::CorrelationMode (note Pearson is not yet implemented)
    """

    Pearson = 0
    BayesianFast = 1
    BayesianExact = 2