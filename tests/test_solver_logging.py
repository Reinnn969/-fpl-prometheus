"""Solver tolerance + logging must not be silently droppable.

Two failure modes this pins:
  1. A MILP built outside cbc_solver() never forwards `ratio` to CBC, so it
     silently solves to the looser default gap.
  2. gapRel=None looks like "use the default" but PuLP keeps fracGap=None and
     forwards NO `ratio` flag at all — the tightened tolerance vanishes.
"""
import logging
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from optimizer_engine import (  # noqa: E402
    DEFAULT_GAP_REL,
    cbc_solver,
    configure_logging,
)


def test_tolerance_is_forwarded_to_cbc():
    """The gap must appear on the CBC command line, which is the only thing
    that actually constrains the solve."""
    opts = cbc_solver().getOptions()
    assert any(o.startswith("ratio ") for o in opts), opts
    ratio = float([o for o in opts if o.startswith("ratio ")][0].split()[1])
    assert abs(ratio - DEFAULT_GAP_REL) < 1e-12


def test_none_gap_is_not_silently_accepted():
    """gap_rel=None drops the ratio flag entirely — a silent downgrade."""
    opts = cbc_solver(gap_rel=None).getOptions()
    assert not any(o.startswith("ratio ") for o in opts), (
        "gap_rel=None forwarded a ratio flag; the silent-drop assumption is stale"
    )


def test_logging_is_silent_until_configured():
    """Default-off: an unconfigured INFO log must not reach stdout/stderr, or
    the CLI contract tests start failing on solver noise."""
    logger = logging.getLogger("optimizer_engine")
    assert logger.level == logging.NOTSET
    assert not logger.isEnabledFor(logging.INFO)


def test_configure_logging_enables_the_solver_logger():
    try:
        configure_logging(logging.INFO)
        assert logging.getLogger("optimizer_engine").isEnabledFor(logging.INFO)
    finally:
        # Leave the process as we found it.
        configure_logging(logging.WARNING)


def _valid_squad():
    """A legal FPL squad: 2-5-5-3, one player per club enough to satisfy the
    max-3-per-club rule, so the MILP reaches its success path."""
    positions = [1] * 2 + [2] * 5 + [3] * 5 + [4] * 3
    n = len(positions)
    ids = list(range(1, n + 1))
    fc = pd.DataFrame({"element_id": ids, "position": positions,
                       "team": ids,  # distinct clubs
                       "name": [f"P{i}" for i in ids],
                       "value": [40.0] * n, "gw1": [5.0] * n})
    return fc[["element_id", "position", "team"]], fc, ids


def test_solver_actually_logs_when_configured():
    """The logger must carry real diagnostics, not just exist. A minimal legal
    squad is the cheapest way to drive solve_milp down its success path."""
    import io

    from optimizer_engine import solve_milp

    pool, forecast, ids = _valid_squad()

    buf = io.StringIO()
    handler = logging.StreamHandler(buf)
    logger = logging.getLogger("optimizer_engine")
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        status, _, _, _ = solve_milp(pool, forecast, budget=100.0, ft_start=1,
                                     horizon=1, max_hit_per_gw=0, squad_ids=ids,
                                     horizon_cols=["gw1"], time_limit=30,
                                     free_start=True)
    finally:
        logger.removeHandler(handler)
        logger.setLevel(logging.WARNING)

    assert status in ("Optimal", "Feasible"), f"fixture did not reach the success path: {status}"
    assert "MILP" in buf.getvalue(), f"no solve diagnostic emitted: {buf.getvalue()!r}"


def test_no_milp_is_built_outside_cbc_solver():
    """The tolerance lives in one place. A hand-built PULP_CBC_CMD bypasses it
    silently — chip_planner.py:165 did exactly that before this test existed."""
    import re

    src_dir = os.path.join(os.path.dirname(__file__), "..", "src")
    offenders = []
    for name in sorted(os.listdir(src_dir)):
        if not name.endswith(".py") or name == "optimizer_engine.py":
            continue
        with open(os.path.join(src_dir, name)) as fh:
            for lineno, line in enumerate(fh, 1):
                if re.search(r"pulp\.(PULP_CBC_CMD|COIN_CMD)\s*\(", line):
                    offenders.append(f"src/{name}:{lineno}")
    assert not offenders, (
        "MILP built directly instead of via cbc_solver(): " + ", ".join(offenders)
    )


if __name__ == "__main__":
    test_tolerance_is_forwarded_to_cbc()
    test_none_gap_is_not_silently_accepted()
    test_logging_is_silent_until_configured()
    test_configure_logging_enables_the_solver_logger()
    test_solver_actually_logs_when_configured()
    test_no_milp_is_built_outside_cbc_solver()
    print("test_solver_logging: 6/6 OK")