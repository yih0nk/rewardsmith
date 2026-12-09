"""How scored candidates are ordered: the success check first, the critic's band, then margins.

The critic scores in whole points and whole rounds tie (six rough-terrain runs walking 0.49 to
0.96 m/s all got 7.0), so its score only sorts a run into a band: not done, sloppy, good.
Inside a band the measurements decide: the run whose worst clause clears the success check by
the most wins, then the mean margin, and only then the critic's exact score.
"""

from typing import Any

GOOD, SLOPPY = 7.0, 5.0  # the critic's "does it reliably" and "clearly attempts it" lines

Key = tuple[bool, int, float, float, float]


def band(score: float) -> int:
    """2 good, 1 sloppy, 0 not done (the critic caps falls, hacking and failed tasks at 4 or less)."""
    return 2 if score >= GOOD else 1 if score >= SLOPPY else 0


def margins(check: dict[str, Any] | None) -> tuple[float, float]:
    """(worst clause margin, mean margin) of a check result; (0, 0) without clauses."""
    values = [float(c["margin"]) for c in (check or {}).get("clauses") or () if c.get("margin") is not None]
    if not values:
        return 0.0, 0.0
    return min(values), sum(values) / len(values)


def key(passed: bool, score: float, check: dict[str, Any] | None = None) -> Key:
    """Sort key, larger is better. Margins come from checker.evaluate (rows stored before it
    wrote them rank on band and score alone)."""
    worst, mean = margins(check)
    return (bool(passed), band(score), worst, mean, float(score))


def why(a: Key, b: Key) -> str:
    """One plain sentence on why key a ranks above key b, for the board's log."""
    if a[0] != b[0]:
        return "it passes the success check"
    if a[1] != b[1]:
        return "the critic put it in a higher band"
    if a[2] != b[2] or a[3] != b[3]:
        return "it clears the success check by more"
    return "the critic scored it higher"
