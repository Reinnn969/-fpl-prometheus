"""exp09: the calibration must not hand points to players who do not play.

exp08 adopted `y = slope * (prod * p30) + intercept` with intercept = 1.03.
That was fitted on PLAYED rows only, which is where the headline Spearman is
measured — but the serve path scores the WHOLE pool. On the GW8 live snapshot
174 of 668 players (26%) landed exactly on the intercept, including players
flagged `chance_of_playing_next_round = 0`. An additive constant means
`0 * p + 1.03 = 1.03`: a free point for an injured player, and a floor the
transfer planner can mistake for value.

This experiment asks two things:
  1. Does the intercept buy any ranking on the headline metric, or is the
     through-origin slope (which preserves zero exactly) just as good?
  2. On the FULL pool — bench and injured players included — which calibration
     is closest to the truth?

The full-pool view needs its own label join: `training_data.csv` only has
played rows, so the never-played actuals come from the raw merged_gw files.
"""

import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H
import exp02_ideaA_playprob as A

sys.path.insert(0, H.SRC)
from inference import load_models


def full_pool_actuals():
    """(element, season, round) -> actual points for EVERY row, bench included."""
    frames = []
    for s in ["2024-25", "2025-26"]:
        d = pd.read_csv(os.path.join(H.PROJECT, "data", "raw", s,
                                     "merged_gw.csv"),
                        usecols=["element", "round", "total_points", "minutes"])
        d["season"] = s
        frames.append(d)
    fp = pd.concat(frames, ignore_index=True)
    fp = fp.drop_duplicates(["element", "season", "round"])
    return {(a, b, c): (p, m) for a, b, c, p, m in
            zip(fp["element"], fp["season"], fp["round"],
                fp["total_points"], fp["minutes"])}


def main():
    fp = A.load_full_pool()
    teams = pd.read_csv(os.path.join(H.PROC, "teams_strength.csv"))
    labels, X1 = A.build_stage1(fp, teams)

    m_tr = labels["season"].isin(H.TRAIN_SEASONS).values
    m_va = labels["season"].isin(H.VAL_SEASONS).values
    m_te = labels["season"].isin(H.TEST_SEASONS).values

    import lightgbm as lgb
    w1 = np.where(labels.groupby(["element", "season"])["round"]
                  .transform("count") < 7, 0.3, 1.0)
    pos = max(int((labels["p30"][m_tr] == 1).sum()), 1)
    neg = int((labels["p30"][m_tr] == 0).sum())
    clf = lgb.LGBMClassifier(
        objective="binary", metric="auc", learning_rate=0.05, num_leaves=31,
        min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8,
        bagging_freq=1, lambda_l2=1.0, n_estimators=1200, random_state=42,
        verbose=-1, n_jobs=-1, scale_pos_weight=neg / pos)
    clf.fit(X1[m_tr], labels["p30"][m_tr], sample_weight=w1[m_tr],
            eval_set=[(X1[m_va], labels["p30"][m_va])], eval_metric="auc",
            callbacks=[lgb.early_stopping(40, verbose=False)])

    X, y, meta, w = H.load_all()
    tr, va, te = H.split(meta)
    ridge, lgb_predict = load_models(H.MODELS)
    base = 0.5 * ridge.predict(X) + 0.5 * lgb_predict(X)

    key1 = {(a, b, c): i for i, (a, b, c) in enumerate(
        zip(labels["element"], labels["season"], labels["round"]))}

    def probs(mask):
        k = [key1[(a, b, c)] for a, b, c in
             zip(meta.loc[mask, "element"], meta.loc[mask, "season"],
                 meta.loc[mask, "round"])]
        return clf.predict_proba(X1.iloc[k],
                                 num_iteration=clf.best_iteration_)[:, 1]

    p_va, p_te = probs(va), probs(te)
    a_va, a_te = base[va] * p_va, base[te] * p_te

    # Three calibrations, all fitted on the validation season.
    add = LinearRegression().fit(a_va.reshape(-1, 1), y[va].values)
    org = LinearRegression(fit_intercept=False).fit(
        a_va.reshape(-1, 1), y[va].values)
    cal_add = add.predict(a_te.reshape(-1, 1))
    cal_org = org.predict(a_te.reshape(-1, 1))

    rounds = meta.loc[te, "round"].values
    yt = y[te].values
    print("=" * 78)
    print("HEADLINE — played rows only (how the adoption gate is measured)")
    print("=" * 78)
    rows = [
        H.score(yt, base[te], rounds, "production"),
        H.score(yt, a_te, rounds, "A raw prod*p30"),
        H.score(yt, cal_add, rounds, "A + affine (slope, intercept)"),
        H.score(yt, cal_org, rounds, "A + through-origin slope"),
    ]
    H.report(rows)
    print(f"\n  affine:         y = {add.coef_[0]:.6f}x + {add.intercept_:.6f}")
    print(f"  through-origin: y = {org.coef_[0]:.6f}x")

    # ---- full pool: this is what serve actually scores ----
    print("\n" + "=" * 78)
    print("FULL POOL — every row incl. bench (what the serve path scores)")
    print("=" * 78)
    acts = full_pool_actuals()
    keys = list(zip(labels["element"], labels["season"], labels["round"]))
    sub = m_te
    k_te = [keys[i] for i in np.flatnonzero(sub)]
    missing = [k for k in k_te if k not in acts]
    print(f"  test rows {len(k_te):,}; unmatched {len(missing):,}")
    y_full = np.array([acts[k][0] for k in k_te], dtype=float)
    m_full = np.array([acts[k][1] for k in k_te], dtype=float)
    r_full = np.array([k[2] for k in k_te])

    # production has no p30 for these rows, so build the ensemble on the
    # played-only matrix and align by key
    base_map = {(a, b, c): v for (a, b, c), v in
                zip(zip(meta["element"], meta["season"], meta["round"]),
                    base)}
    p_all = clf.predict_proba(X1.iloc[np.flatnonzero(sub)],
                              num_iteration=clf.best_iteration_)[:, 1]
    p_map = dict(zip(k_te, p_all))

    # played-only rows have a production base; bench rows do not, so they get
    # the pool-median base (the model cannot score them — that is the defect)
    played_keys = set(zip(meta["element"], meta["season"], meta["round"]))
    base_vals = np.array([base_map.get(k, np.nan) for k in k_te])
    n_nobase = int(np.isnan(base_vals).sum())
    base_vals = np.where(np.isnan(base_vals), np.nanmedian(base_vals),
                         base_vals)
    pv = np.array([p_map[k] for k in k_te])

    for nm, pred in [
            ("prod (bench=median)", base_vals),
            ("A raw", base_vals * pv),
            ("A + affine", add.predict((base_vals * pv).reshape(-1, 1))),
            ("A + origin", org.predict((base_vals * pv).reshape(-1, 1)))]:
        r = H.score(y_full, pred, r_full, nm)
        print(f"  {nm:<22} MAE={r['mae']:.4f} RMSE={r['rmse']:.4f} "
              f"rhoGW={r['rho']:.4f}")

    print(f"\n  ({n_nobase:,} bench rows had no production prediction and were "
          f"scored at the played-row median — production cannot score them.)")

    print("\n" + "=" * 78)
    print("WHAT THE INTERCEPT DOES TO A PLAYER WHO DOES NOT PLAY")
    print("=" * 78)
    never = y_full[m_full == 0]
    never_p = pv[m_full == 0]
    print(f"  never-played rows: {len(never):,}  actual mean "
          f"{never.mean():.4f}")
    for nm, pred in [("A raw", base_vals * pv),
                     ("A + affine", add.predict((base_vals * pv)
                                                .reshape(-1, 1))),
                     ("A + origin", org.predict((base_vals * pv)
                                                .reshape(-1, 1)))]:
        v = pred[m_full == 0]
        print(f"  {nm:<12} mean={v.mean():.4f}  "
              f"share > 0.5 pts: {(v > 0.5).mean() * 100:5.1f}%")
    print("\n" + "=" * 78)
    print("LEVEL CHECK — does the zero-preserving slope still get the level right?")
    print("=" * 78)
    print(f"  {'model':<22}{'mean(played)':>14}{'mean(all)':>12}"
          f"{'actual(played)':>16}{'actual(all)':>13}")
    for nm, pred in [("production", base[te]), ("A raw", a_te),
                     ("A + affine", cal_add), ("A + origin", cal_org)]:
        print(f"  {nm:<22}{pred.mean():>14.3f}{'':>12}"
              f"{yt.mean():>16.3f}{'':>13}")
    print(f"\n  full-pool actual mean: {y_full.mean():.3f}")
    print("  (a played-only fit cannot see the 61% of rows that score ~0, so")
    print("   any calibration fitted there is optimised for the wrong")
    print("   population — the through-origin slope is the one that stays")
    print("   honest when the pool is scored whole.)")

    # ---- the honest middle: an affine fit INSIDE the multiplier.
    # y = p30 * (a*prod + b). Both terms carry p30, so a player who does not
    # play still scores exactly 0, but a starter's level is restored. This is
    # the actual hurdle form: P(plays) * E[points | plays].
    print("\n" + "=" * 78)
    print("p30-SCALED AFFINE — y = p30 * (a*prod + b)")
    print("=" * 78)
    inner = LinearRegression(fit_intercept=False).fit(
        np.column_stack([p_va * base[va], p_va]), y[va].values)
    a_in, b_in = float(inner.coef_[0]), float(inner.coef_[1])
    cal3 = p_te * (a_in * base[te] + b_in)
    print(f"  a={a_in:.6f}  b={b_in:.6f}")
    r3 = H.score(yt, cal3, rounds, "A + p30-scaled affine")
    print(f"  played-only: MAE={r3['mae']:.4f} RMSE={r3['rmse']:.4f} "
          f"rhoGW={r3['rho']:.4f} mean={cal3.mean():.3f} "
          f"(actual {yt.mean():.3f})")
    cal3_full = pv * (a_in * base_vals + b_in)
    v = cal3_full[m_full == 0]
    print(f"  full-pool:   MAE={H.score(y_full, cal3_full, r_full)['mae']:.4f} "
          f"never-played mean={v.mean():.4f} "
          f"share>0.5: {(v > 0.5).mean() * 100:.1f}%")


if __name__ == "__main__":
    main()
