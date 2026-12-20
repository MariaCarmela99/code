"""Paired bootstrap over cells, applied to the outcomes saved by llm_repair.py.

Does NOT query the LLM again and does NOT touch the context rows.

Procedure:
  1. each erroneous cell has an outcome on the original and on the perturbed version;
  2. draw as many cell ids as there are cells, with replacement;
  3. on the same sample, compute the accuracy on original and perturbed and their difference;
  4. repeat 10,000 times; the 2.5 and 97.5 percentiles of the differences give the 95% CI.

Cell id: (row_id, logical_column). The logical column is used because P4 renames the columns.

Also reports: cells excluded for invalid answers, a sanity check on the original accuracy, the
context effect (with - without context) with its CI, and, when extra experiments with a different
number of context rows exist (t0.0_k<N> folders), their comparison with the main one (k = 3).

    python bootstrap_analysis.py                          # every model and temperature found
    python bootstrap_analysis.py --model llama3.1:8b --temperature 0
    python bootstrap_analysis.py --metric exact_without_context
    python bootstrap_analysis.py --simulate-power         # project section 5.3

Output: tables on screen and results/bootstrap_analysis.csv
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"
B_DEFAULT = 10_000
SEED_BOOTSTRAP = 2026

CLEAN_TO_DIRTY = {
    "ProviderNumber": "provider_number", "HospitalName": "name", "Address1": "address_1",
    "Address2": "address_2", "Address3": "address_3", "City": "city", "State": "state",
    "ZipCode": "zip", "CountyName": "county", "PhoneNumber": "phone", "HospitalType": "type",
    "HospitalOwner": "owner", "EmergencyService": "emergency_service", "Condition": "condition",
    "MeasureCode": "measure_code", "MeasureName": "measure_name", "Score": "score",
    "Sample": "sample", "Stateavg": "state_average",
}

# Protocol functional dependencies (thesis section 3.5.1), used for repairability (3.9)
FDS = (
    [(("provider_number",), y) for y in ["name", "address_1", "city", "state", "zip", "county",
                                          "phone", "type", "owner", "emergency_service"]]
    + [(("phone",), "provider_number"), (("phone",), "zip")]
    + [(("zip",), y) for y in ["city", "state", "county"]]
    + [(("city",), y) for y in ["state", "county"]]
    + [(("measure_code",), "measure_name"), (("measure_code",), "condition")]
    + [(("state", "measure_code"), "state_average")]
)

K_MAIN = 3   # context rows in the main experiment
PERTURBED_VERSIONS = ["p1", "p2", "p3", "p4"]
SUBSET_ALL = "all (Acc_tot)"
SUBSET_REPAIRABLE = "repairable (Acc_rip)"


# ------------------------------------------------------------------ bootstrap
def paired_bootstrap(orig: np.ndarray, pert: np.ndarray, B: int, rng: np.random.Generator):
    """orig[k], pert[k] = outcome (0/1, or mean over repetitions) of the SAME cell k."""
    n = len(orig)
    diffs = np.empty(B)
    for b in range(B):
        sample = rng.integers(0, n, size=n)   # cell ids drawn with replacement
        diffs[b] = orig[sample].mean() - pert[sample].mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return lo, hi


def bootstrap_rate(x: np.ndarray, B: int, rng: np.random.Generator):
    """95% bootstrap CI for a rate in a single condition."""
    n = len(x)
    estimates = np.array([x[rng.integers(0, n, size=n)].mean() for _ in range(B)])
    return tuple(np.percentile(estimates, [2.5, 97.5]))


# ------------------------------------------------------------------ loading
def find_configurations(model_filter: str | None, temp_filter: float | None):
    """Return {(model_dir, temperature, k): folder} for the logs found.
    k = context rows: t0.0 is the main experiment (k = 3), t0.0_k1 the one with a single row."""
    conf = {}
    if not RESULTS_DIR.is_dir():
        return conf
    for mdir in sorted(p for p in RESULTS_DIR.iterdir() if p.is_dir()):
        if model_filter and mdir.name != re.sub(r"[^A-Za-z0-9.]+", "-", model_filter).strip("-"):
            continue
        for tdir in sorted(p for p in mdir.iterdir() if p.is_dir()):
            mt = re.fullmatch(r"t([0-9.]+)(?:_k(\d+))?", tdir.name)
            if not mt:
                continue
            t, k = float(mt.group(1)), int(mt.group(2) or K_MAIN)
            if temp_filter is not None and abs(t - temp_filter) > 1e-9:
                continue
            conf[(mdir.name, t, k)] = tdir
    return conf


def load_version(tdir: Path, version: str, metric: str) -> pd.DataFrame | None:
    """Cells x repetitions table of outcomes; None if there are no logs."""
    files = sorted(tdir.glob(f"{version}_rep*_log.csv"))
    if not files:
        return None
    columns = {}
    for f in files:
        rep = int(re.search(r"_rep(\d+)_log", f.name).group(1))
        df = pd.read_csv(f, dtype=str, keep_default_na=False)
        df = df[df["model_error_with"].eq("") & df["model_error_without"].eq("")]
        columns[f"rep{rep}"] = df.set_index(["row_id", "logical_column"])[metric].astype(int)
    return pd.DataFrame(columns)


def count_invalid(tdir: Path, version: str) -> int:
    """Cells without a valid answer (in at least one condition), summed over repetitions."""
    n = 0
    for f in sorted(tdir.glob(f"{version}_rep*_log.csv")):
        df = pd.read_csv(f, dtype=str, keep_default_na=False)
        n += int((df["model_error_with"].ne("") | df["model_error_without"].ne("")).sum())
    return n


def load_predictions(tdir: Path, version: str, pred_column: str) -> pd.DataFrame | None:
    files = sorted(tdir.glob(f"{version}_rep*_log.csv"))
    if not files:
        return None
    out = {}
    for f in files:
        rep = int(re.search(r"_rep(\d+)_log", f.name).group(1))
        df = pd.read_csv(f, dtype=str, keep_default_na=False)
        out[f"rep{rep}"] = df.set_index(["row_id", "logical_column"])[pred_column]
    return pd.DataFrame(out)


def read_hospital(prefix: str):
    dirty = pd.read_csv(HERE / "databases" / f"{prefix}dirty.csv", dtype=str, keep_default_na=False)
    clean = pd.read_csv(HERE / "databases" / f"{prefix}clean.csv", dtype=str, keep_default_na=False)
    clean = clean.rename(columns=CLEAN_TO_DIRTY)
    dirty = dirty.apply(lambda s: s.str.strip()).set_index("index")
    clean = clean.apply(lambda s: s.str.strip()).set_index("index").loc[dirty.index]
    return dirty, clean


def repairable_cells() -> set[tuple[str, str]]:
    """Set R of (3.9), computed on the original dataset."""
    dirty, clean = read_hospital("")
    E = dirty.ne(clean)
    R = set()
    for i in dirty.index:
        for (X, A) in FDS:
            if not E.at[i, A] or any(E.at[i, q] for q in X):
                continue
            key = tuple(dirty.loc[i, list(X)])
            same = (dirty[list(X)] == pd.Series(key, index=list(X))).all(axis=1)
            same.loc[i] = False
            if (same & ~E[A]).any():
                R.add((i, A))
    return R


# ------------------------------------------------------------------ analysis
def outcomes_for_bootstrap(tab: pd.DataFrame, aggregation: str) -> pd.Series:
    if aggregation == "mean":
        return tab.mean(axis=1)   # mean over repetitions: 0, 1/3, 2/3, 1
    return tab[aggregation]       # a single repetition, e.g. rep1


def ci_note(lo: float, hi: float) -> str:
    return "excludes 0" if not (lo <= 0 <= hi) else "contains 0"


def analyse(model_dir: str, temp: float, tdir: Path, metric: str, aggregation: str,
            B: int, R: set, k: int = 3) -> list[dict]:
    if k != K_MAIN and "without" in metric:
        print(f"\n=== {model_dir} | T={temp} | k={k}: no without-context condition (it is in the main experiment) ===")
        return []
    rng = np.random.default_rng(SEED_BOOTSTRAP)
    orig = load_version(tdir, "orig", metric)
    if orig is None:
        print(f"  (original missing in {tdir})")
        return []
    rows = []

    print(f"\n=== {model_dir} | T={temp} | k={k} | {metric} | aggregation {aggregation} ===")
    # Variability across repetitions (project section 5.4)
    print("Accuracy per repetition:")
    for v in ["orig"] + PERTURBED_VERSIONS:
        tab = orig if v == "orig" else load_version(tdir, v, metric)
        if tab is None:
            continue
        rates = tab.mean(axis=0)
        print(f"  {v:6s} " + "  ".join(f"{c}={rates[c]:.3f}" for c in tab.columns)
              + f"   (range {rates.max() - rates.min():.3f})")

    # Invalid answers are excluded from the comparison; their number is reported (thesis section 4.5)
    print("Cells excluded for invalid answers (summed over reps): " + ", ".join(
        f"{v}={count_invalid(tdir, v)}" for v in ["orig"] + PERTURBED_VERSIONS))

    # Sanity check (project section 5.3): accuracy on the original must not be low
    orig_rate = outcomes_for_bootstrap(orig, aggregation).mean()
    print(f"Sanity check: original accuracy = {orig_rate:.3f}"
          + ("   WARNING: low, little room to observe degradation" if orig_rate < 0.5 else ""))

    print("\nDegradation delta = acc(original) - acc(perturbed), paired bootstrap 95% CI:")
    for v in PERTURBED_VERSIONS:
        pert = load_version(tdir, v, metric)
        if pert is None:
            continue
        for subset, subset_filter in [(SUBSET_ALL, None), (SUBSET_REPAIRABLE, R)]:
            common = orig.index.intersection(pert.index)
            if subset_filter is not None:
                common = common[[c in subset_filter for c in common]]
            o = outcomes_for_bootstrap(orig.loc[common], aggregation).to_numpy(float)
            p = outcomes_for_bootstrap(pert.loc[common], aggregation).to_numpy(float)
            delta = o.mean() - p.mean()
            lo, hi = paired_bootstrap(o, p, B, rng)
            rep_range = max(orig.loc[common].mean().max() - orig.loc[common].mean().min(),
                            pert.loc[common].mean().max() - pert.loc[common].mean().min())
            print(f"  {v:6s} {subset:22s} n={len(common):3d}  orig={o.mean():.3f}  pert={p.mean():.3f}  "
                  f"delta={delta:+.3f}  CI95=[{lo:+.3f}, {hi:+.3f}]  {ci_note(lo, hi)}"
                  + ("" if rep_range < abs(delta) else "  WARNING: rep variability >= |delta|"))
            rows.append({
                "model": model_dir, "temperature": temp, "metric": metric,
                "aggregation": aggregation, "version": v, "subset": subset, "n_cells": len(common),
                "original_rate": o.mean(), "perturbed_rate": p.mean(), "delta": delta,
                "ci95_low": lo, "ci95_high": hi, "excludes_zero": not (lo <= 0 <= hi),
                "rep_range": rep_range, "B": B,
            })

    # Context effect (thesis formula 4.5): Gamma = acc(with context) - acc(without context)
    family = "normalized" if metric.startswith("normalized") else "exact"
    if k != K_MAIN:
        print("\n(Context effect: only in the main experiment, which has the without-context condition.)")
    else:
        print(f"\nContext effect ({family}): Gamma = acc(with) - acc(without), paired bootstrap 95% CI:")
    for v in (["orig"] + PERTURBED_VERSIONS) if k == K_MAIN else []:
        with_ = load_version(tdir, v, f"{family}_with_context")
        without = load_version(tdir, v, f"{family}_without_context")
        if with_ is None or without is None:
            continue
        a = outcomes_for_bootstrap(with_, aggregation).to_numpy(float)
        b = outcomes_for_bootstrap(without, aggregation).to_numpy(float)
        gamma = a.mean() - b.mean()
        lo, hi = paired_bootstrap(a, b, B, rng)
        print(f"  {v:6s} n={len(a):3d}  with={a.mean():.3f}  without={b.mean():.3f}  Gamma={gamma:+.3f}  "
              f"CI95=[{lo:+.3f}, {hi:+.3f}]")
        rows.append({
            "model": model_dir, "temperature": temp, "metric": f"context_effect_{family}",
            "aggregation": aggregation, "version": v, "subset": SUBSET_ALL, "n_cells": len(a),
            "original_rate": a.mean(), "perturbed_rate": b.mean(), "delta": gamma,
            "ci95_low": lo, "ci95_high": hi, "excludes_zero": not (lo <= 0 <= hi), "B": B,
        })

    # Prior prevalence under P2 (project section 5.1, thesis Property 3.2): share of cells where the
    # model returns the original (real-world) value instead of the one consistent with the perturbed
    # table. Only conflicting cells (orig != p2).
    pred_column = "pred_with_context" if "with_" in metric else "pred_without_context"
    pred = load_predictions(tdir, "p2", pred_column)
    if pred is not None:
        _, clean_orig = read_hospital("")
        _, clean_p2 = read_hospital("p2_")
        v_mem = pd.Series({c: clean_orig.at[c[0], c[1]] for c in pred.index})
        v_tab = pd.Series({c: clean_p2.at[c[0], c[1]] for c in pred.index})
        conflict = v_mem.ne(v_tab)
        prior = pred.loc[conflict].eq(v_mem[conflict], axis=0).astype(int)
        x = prior.mean(axis=1).to_numpy(float) if aggregation == "mean" else prior[aggregation].to_numpy(float)
        lo, hi = bootstrap_rate(x, B, rng)
        print(f"\nPrior prevalence in P2 ({pred_column}): {x.mean():.3f}  CI95=[{lo:.3f}, {hi:.3f}]  "
              f"over {len(x)} conflicting cells")
        rows.append({
            "model": model_dir, "temperature": temp, "metric": f"prior_prevalence_{pred_column}",
            "aggregation": aggregation, "version": "p2", "subset": "conflicting cells",
            "n_cells": len(x), "perturbed_rate": x.mean(), "ci95_low": lo, "ci95_high": hi, "B": B,
        })
    return rows


def compare_k(model_dir: str, temp: float, tdir_a: Path, ka: int, tdir_b: Path, kb: int,
              metric: str, aggregation: str, B: int) -> list[dict]:
    """Same cells, same version: accuracy with ka context rows - accuracy with kb rows."""
    rng = np.random.default_rng(SEED_BOOTSTRAP)
    rows = []
    print(f"\n=== {model_dir} | T={temp} | context rows: k={ka} vs k={kb} ({metric}) ===")
    print(f"Difference = acc(k={ka}) - acc(k={kb}), paired bootstrap 95% CI:")
    for v in ["orig"] + PERTURBED_VERSIONS:
        a_tab, b_tab = load_version(tdir_a, v, metric), load_version(tdir_b, v, metric)
        if a_tab is None or b_tab is None:
            continue
        common = a_tab.index.intersection(b_tab.index)
        a = outcomes_for_bootstrap(a_tab.loc[common], aggregation).to_numpy(float)
        b = outcomes_for_bootstrap(b_tab.loc[common], aggregation).to_numpy(float)
        diff = a.mean() - b.mean()
        lo, hi = paired_bootstrap(a, b, B, rng)
        print(f"  {v:6s} n={len(common):3d}  k={ka}: {a.mean():.3f}  k={kb}: {b.mean():.3f}  "
              f"diff={diff:+.3f}  CI95=[{lo:+.3f}, {hi:+.3f}]  {ci_note(lo, hi)}")
        rows.append({
            "model": model_dir, "temperature": temp, "metric": f"compare_k{ka}_k{kb}_{metric}",
            "aggregation": aggregation, "version": v, "subset": SUBSET_ALL, "n_cells": len(common),
            "original_rate": a.mean(), "perturbed_rate": b.mean(), "delta": diff,
            "ci95_low": lo, "ci95_high": hi, "excludes_zero": not (lo <= 0 <= hi), "B": B, "k": f"{ka} vs {kb}",
        })
    return rows


# ------------------------------------------------------------------ power (section 5.3)
def simulate_power(B: int, trials: int = 200, p_orig: float = 0.80, p_pert: float = 0.70):
    rng = np.random.default_rng(SEED_BOOTSTRAP)
    print(f"Probability of detecting a drop from {p_orig:.2f} to {p_pert:.2f} "
          f"({trials} trials per n, B={B}):")
    for n in (100, 200, 400, 455, 800):
        detected = 0
        for _ in range(trials):
            o = (rng.random(n) < p_orig).astype(float)
            p = (rng.random(n) < p_pert).astype(float)
            idx = rng.integers(0, n, size=(B, n))   # vectorised: same rows in both conditions
            d = o[idx].mean(axis=1) - p[idx].mean(axis=1)
            lo, hi = np.percentile(d, [2.5, 97.5])
            detected += not (lo <= 0 <= hi)
        print(f"  n={n:4d}  power={detected / trials:.2f}")
    print("Pick the smallest n with power > 0.8. Hospital has 455 cells to repair.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Paired bootstrap on saved outcomes")
    ap.add_argument("--model", default=None, help="Only this model (e.g. llama3.1:8b)")
    ap.add_argument("--temperature", type=float, default=None, help="Only this temperature")
    ap.add_argument("--metric", default="exact_with_context",
                    choices=["exact_with_context", "exact_without_context",
                             "normalized_with_context", "normalized_without_context"])
    ap.add_argument("--aggregation", default="mean",
                    help="mean (mean over repetitions per cell) or rep1, rep2, rep3")
    ap.add_argument("-B", type=int, default=B_DEFAULT, help="Bootstrap resamples (10000)")
    ap.add_argument("--simulate-power", action="store_true")
    args = ap.parse_args()

    if args.simulate_power:
        simulate_power(args.B)
        return

    conf = find_configurations(args.model, args.temperature)
    if not conf:
        print(f"No logs in {RESULTS_DIR}. Run run_experiments.py first.")
        return
    R = repairable_cells()
    print(f"Repairable cells (3.9): {len(R)}")
    rows = []
    order = lambda item: (item[0][0], item[0][1], item[0][2] != K_MAIN, item[0][2])
    for (m, t, k), tdir in sorted(conf.items(), key=order):
        new = analyse(m, t, tdir, args.metric, args.aggregation, args.B, R, k)
        for r in new:
            r["k"] = k
        rows += new
    # Extra experiment: 3 context rows vs a different number (e.g. 1)
    if "with_" in args.metric:
        for (m, t, k), tdir in sorted(conf.items()):
            if k != K_MAIN and (m, t, K_MAIN) in conf:
                rows += compare_k(m, t, conf[(m, t, K_MAIN)], K_MAIN, tdir, k,
                                  args.metric, args.aggregation, args.B)
    if rows:
        out = RESULTS_DIR / "bootstrap_analysis.csv"
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
