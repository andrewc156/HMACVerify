"""Validated experiment plans. Built-in JSON files are installed with the package."""

import json
from collections.abc import Iterator
from dataclasses import dataclass
from importlib.resources import files
from itertools import product
from pathlib import Path

from hmacverify.serialization import DTYPES, STORAGES


@dataclass(frozen=True)
class Condition:
    """One matrix input and wire-format combination."""

    dimension: int
    dtype: str
    storage: str
    layout: str
    order: str
    byteorder: str
    mode: str


@dataclass(frozen=True)
class Profile:
    """All quantities needed to reconstruct a randomized schedule."""

    dimensions: list[int]
    dtypes: list[str]
    storages: list[str]
    layouts: list[str]
    orders: list[str]
    byteorders: list[str]
    mode: str
    warmups: int
    repetitions: int
    seed: int
    density: float
    memory_fraction: float

    def __post_init__(self) -> None:
        for name, allowed in (
            ("dtypes", DTYPES),
            ("storages", STORAGES),
            ("layouts", ("C", "F")),
            ("orders", ("C", "F")),
            ("byteorders", ("little", "big")),
        ):
            values = getattr(self, name)
            if (
                not isinstance(values, list)
                or not values
                or any(v not in allowed for v in values)
                or len(set(values)) != len(values)
            ):
                raise ValueError(
                    f"{name} must be a nonempty list of distinct values from {allowed}"
                )
        if (
            not isinstance(self.dimensions, list)
            or not self.dimensions
            or any(type(n) is not int or n <= 0 for n in self.dimensions)
            or len(set(self.dimensions)) != len(self.dimensions)
        ):
            raise ValueError("Expected distinct positive integer dimensions")
        if self.mode not in ("canonical", "raw"):
            raise ValueError("Choose raw or canonical mode")
        if (
            any(type(v) is not int or v < 0 for v in (self.seed, self.warmups, self.repetitions))
            or self.repetitions < 1
        ):
            raise ValueError("Seed and warmups must be nonnegative integers, repetitions positive")
        if any(
            type(v) not in (int, float) or not 0 < v <= 1
            for v in (self.density, self.memory_fraction)
        ):
            raise ValueError("Density and memory fraction must lie in (0, 1]")

    def conditions(self) -> Iterator[Condition]:
        """Vary physical layout only for dense arrays, independent of traversal."""
        for size, dtype, storage in product(self.dimensions, self.dtypes, self.storages):
            layouts = self.layouts if storage == "dense" else ["C"]
            for layout, order, endian in product(layouts, self.orders, self.byteorders):
                yield Condition(size, dtype, storage, layout, order, endian, self.mode)


def load_profile(name: str = "quick", path: Path | None = None) -> Profile:
    """Load an editable file or a named packaged experiment."""
    if path is None:
        if name not in ("quick", "standard", "full"):
            raise ValueError("Choose quick, standard or full")
        contents = files("hmacverify").joinpath(f"data/{name}.json").read_text(encoding="utf-8")
    else:
        contents = path.read_text(encoding="utf-8")
    try:
        return Profile(**json.loads(contents))
    except TypeError as exc:
        raise ValueError(f"Invalid experiment configuration — {exc}") from exc
