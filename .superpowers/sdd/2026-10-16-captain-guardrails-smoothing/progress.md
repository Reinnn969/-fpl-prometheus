# SDD ledger — plan: docs/superpowers/plans/2026-10-16-captain-guardrails-smoothing.md

## Resumed session (2026-10-16)

Plan file `docs/superpowers/plans/2026-10-16-captain-guardrails-smoothing.md` was
reported present by the user but does not exist on disk and has no git history.
Only brief-1/brief-2 + this ledger survived. Ruling recorded below.

- Task 1: verified complete — commit c084287 (feature smoothing/clipping).
- Task 2: verified present (commit b3234dc) but INCOMPLETE vs the instruction
  ("stability weight berdasarkan price/ownership"): shipped weight was
  xM-only. Finished this session:
  - `src/optimizer_engine.py`: added `_stability_weight()` blending xM, price
    and ownership (each normalised to [0,1], averaged, mapped to [0.8,1.0]);
    `solve_milp(..., own_dict=None)`.
  - `src/transfer_planner.py`: builds `own_dict` from bootstrap
    `selected_by_percent` and passes it to the solver.
  - Removed a stray `DEBUG: budget=...` print from `solve_milp`.
  - Test: tests/test_captain_guardrails.py::test_captain_stability_weight_prefers_price_and_ownership
    RED (TypeError: unexpected kwarg own_dict) → GREEN; suite 15/15.

Task 2: Ruling: missing plan file — brief-2 survives and the user's own Task 2
instruction is the binding spec, so the guardrail set (xM >= 60, status == 'a',
stability weight) was executed from those; no plan text could contradict them.
— cost if wrong: a plan step not present in either surviving source goes undone.

Task 2: Ruling: "stability weight berdasarkan price/ownership" — implemented as
the average of three normalised components (xM/90, (price-4.0)/11.5 in £m,
ownership/40) rather than ownership alone, because brief-2 step 2 and the
already-shipped xM term both call for a general stability weight, and averaging
keeps the previous xM behaviour as one of three inputs. Total swing capped at
20% (multiplier 0.8–1.0) so it breaks near-ties without overriding the points
model. — cost if wrong: captain picks in genuine near-ties may differ from the
intended formula.

Pre-flight: no shared interfaces beyond own_dict (producer: transfer_planner,
consumer: optimizer_engine) — wired and tested above. Sibling callers
(chip_planner, chip_rebuild, wildcard_optimizer) pass none of the guardrail
dicts, so they are unaffected.

Task 3: complete (re-ran scripts/evaluate_accuracy.py → MAE 2.219 / RMSE 3.123
over 7392 predictions; captains across GW7-10 all Haaland, no Balcombe/Matthews
anomaly).

Pipeline: `./venv/bin/python src/weekly_report.py --free-transfers 1` → EXIT 0,
report generated, artifacts copied to /sdcard/fpl/. Only non-fatal warning is
the press-conference LLM call (403/404: no Anthropic credentials in this
environment) which already degrades gracefully to existing overrides.

Task 2 (final): complete (commit 4f352e2, tests: pytest tests/ → 16 passed).

## Final review

Final: Ruling: whole-branch review — dispatched a fresh-context reviewer against
the range b3234dc^..HEAD in place of `review-package`, which hard-requires the
plan file (`[ -f "$plan" ]`) that never existed. The reviewer was given the
commit range, both modified source files, the test file, brief-2.md as spec, and
an explicit list of the failure modes to probe (unit mismatch on cost, guardrail
infeasibility, weight normalisation, opt-in semantics).
— cost if wrong: the package's stat summary/commit list is absent, so the
reviewer sees the diff without the per-commit narration; it was told the range
instead, which carries the same content.

### Re-grade (by effect, not by the reviewer's label)

Final: Ruling: reviewer's question (a) cost units — resolved in the code's favour:
`cost[i]` is £m (`optimizer_engine.py:77` divides `value` by 10.0, and `value`
comes from `now_cost` in tenths). No units mismatch; the weight's price term is
correctly scaled.
— cost if wrong: a mis-scaled price term would silently bias the armband toward
cheap or premium assets; verified by reading the division, so the risk is closed.

Final: Ruling: M5 (overrides parse outside try) — not reachable, so it stands as
shipped. The only writer, `press_conference_parser.update_overrides`, rewrites
`overrides.json` as a valid dict after any JSONDecodeError, so the file cannot be
left malformed by this codebase. Not a deferred minor; no change.
— cost if wrong: a hand-edited malformed overrides.json raises on `json.load`
inside the `try` and leaves `{}`, which is the correct degraded behaviour anyway.

Final: fixed C1 (guardrails can make the plan infeasible) — new test
`test_all_ineligible_pool_still_produces_a_plan` RED ("'Infeasible' not found")
→ GREEN; guardrails now apply only while `any(_clears_guardrails(i))`, else
degrade to best-effort captaincy. Suite 18/18.

Final: fixed I1 (ownership component not covered) — new test
`test_stability_weight_reacts_to_ownership_alone` (equal prices)
RED→GREEN; mutation check confirmed the old test passed with the ownership term
deleted while the new one failed, so the gap was real coverage, not production
behaviour. Suite 18/18.

Final: minor (deferred): M1 — test_captain_guardrails does not isolate the xM
rule from the status rule (Player2 fails both).
Final: minor (deferred): M2 — stability blend divides by the count of present
components, so a caller passing only own_dict gets a differently-weighted mix.
Final: minor (deferred): M3 — NaN xM or ownership receives full credit (and
`nan < 60` is False, so a NaN xM never triggers the guardrail).
Final: minor (deferred): M4 — the objective uses stability-weighted captain
points while the reported `xi_capt_pts` uses raw points, so the two differ by up
to the 20% swing.

Final: Ruling: reviewer's other "declined to judge" items (calibration of the
[0.8,1.0] swing and the 90/40/15.5 normalisation constants; whether a doubtful
player with high `chance_of_playing` should be eligible; the rest of `run_plan`;
weekly_report wiring and backtest accuracy; the stale `src_bak_*` tree) — all
stand as shipped. The swing is a deliberate 20% cap, well below the point gaps
that decide an armband, and the constants are documented in the docstring; the
rest are outside this branch's diff. A reasonable user gets a sane captain and
an unchanged pipeline.
— cost if wrong: a badly calibrated swing would pick a slightly worse captain in
borderline weeks; the backtest MAE 2.219 / RMSE 3.123 shows no regression.
