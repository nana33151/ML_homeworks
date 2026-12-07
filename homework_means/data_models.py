from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Callable

@dataclass(frozen = False, slots = True)
class Configuration:
    center_init: Callable
    center_update: Callable
    loss: Callable 
