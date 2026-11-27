"""Immutable positional indices, always relative to the original input rows."""
from dataclasses import dataclass

@dataclass(frozen=True)
class InnerSplit:
    fold: int
    train: tuple[int, ...]
    validation: tuple[int, ...]

@dataclass(frozen=True)
class OuterSplit:
    fold: int
    train: tuple[int, ...]
    test: tuple[int, ...]
    inner: tuple[InnerSplit, ...]

@dataclass(frozen=True)
class NestedPlan:
    n_rows: int
    outer_folds: int
    inner_folds: int
    seed: int
    outer: tuple[OuterSplit, ...]
