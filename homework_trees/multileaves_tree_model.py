from __future__ import annotations
from dataclasses import dataclass
from typing import Any

@dataclass(frozen = False, slots = True)
class CategoricalRoute:
    feature: int
    mapping: tuple[tuple[Any, int],...]

@dataclass(frozen = False, slots = True)
class ContinuousRoute:
    feature: int
    thresholds: tuple[float,...]

Route = CategoricalRoute | ContinuousRoute

@dataclass(frozen = False, slots = True)
class Split:
    route: Route
    children : tuple[Node,...]
    n_samples : int
    impurity : float

    @property
    def left(self) -> Node:
        """Только для бинарного случая: children = (left, right)."""
        return self.children[0]

    @property
    def right(self) -> Node:
        return self.children[1]

@dataclass(frozen = False, slots = True)
class Leaf:
    prediction: int|float
    n_samples : int
    impurity : float

Node = Split|Leaf

