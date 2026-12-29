"""What a solver is called and what was measured about it."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Method:
    """A solver and what was measured about it. ``error_db`` is for the main-beam gain."""

    name: str
    error_db: float
    evidence: str
    approximations: tuple[str, ...] = ()
    pointing: str = ""
