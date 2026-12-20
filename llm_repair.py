"""Hospital cell repair with a local LLM (Ollama) and FD-aware retrieval of context rows.

One run = one dataset version, one temperature, one repetition:
    python llm_repair.py --dry-run
    python llm_repair.py --prefix p1_
    python llm_repair.py --model mistral:latest --prefix p3_
    python llm_repair.py --prefix p2_ --temperature 0.3 --rep 2

Use run_experiments.py to run all versions and repetitions in one go.

The model always answers with the same JSON schema {"repaired_value": "..."}, with and
without context. Output: results/<model>/t<temperature>/<version>_rep<r>_log.csv
(one row per cell) plus a .json file with the run parameters.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel
from tqdm import tqdm

# ============================= CONFIGURATION =============================
DEFAULT_MODEL = "llama3.1:8b"
DEFAULT_TEMPERATURE = 0.0       # main setting; 0.3 and 0.8 are the extra analysis
MAX_ROWS = 0                    # rows WITH errors to test; 0 = all (455 cells, needed for the paired comparison)
K_CONTEXT_ROWS = 3              # context rows in the main experiment
K_CONTEXT_MIN, K_CONTEXT_MAX = 0, 5
NUM_THREADS = 6
SEED = 42                       # row selection seed; the model seed is SEED + rep
NUM_CTX = 4096
NUM_PREDICT = 128

# The system message describes only the task: it does not name the data domain ("hospital"),
# so it neither recalls the benchmark nor reveals the schema in P4.
SYSTEM_PROMPT = (
    "You are repairing one corrupted cell in a CSV table. "
    "Infer the most likely original value using the other fields and functional dependencies. "
    "Reference rows, if supplied, come from a noisy dataset and might "
    "also contain errors; use them as evidence, not as unquestionable truth. "
    "Keep exact spelling, spacing, and formatting. "
    "Output only the JSON object specified by the schema."
)

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"

# Dataset prefixes in databases/: "" = original; p3_ is P3 (transplant to the Italian domain)
PREFIXES = ["", "p1_", "p2_", "p3_", "p4_"]

CLEAN_TO_DIRTY = {
    "index": "index",
    "ProviderNumber": "provider_number",
    "HospitalName": "name",
    "Address1": "address_1",
    "Address2": "address_2",
    "Address3": "address_3",
    "City": "city",
    "State": "state",
    "ZipCode": "zip",
    "CountyName": "county",
    "PhoneNumber": "phone",
    "HospitalType": "type",
    "HospitalOwner": "owner",
    "EmergencyService": "emergency_service",
    "Condition": "condition",
    "MeasureCode": "measure_code",
    "MeasureName": "measure_name",
    "Score": "score",
    "Sample": "sample",
    "Stateavg": "state_average",
}

# P4: columns renamed col_01 ... col_19
P4_RENAME_MAP = {
    "index": "index",
    "provider_number": "col_01",
    "name": "col_02",
    "address_1": "col_03",
    "address_2": "col_04",
    "address_3": "col_05",
    "city": "col_06",
    "state": "col_07",
    "zip": "col_08",
    "county": "col_09",
    "phone": "col_10",
    "type": "col_11",
    "owner": "col_12",
    "emergency_service": "col_13",
    "condition": "col_14",
    "measure_code": "col_15",
    "measure_name": "col_16",
    "score": "col_17",
    "sample": "col_18",
    "state_average": "col_19",
}
P4_INV_MAP = {v: k for k, v in P4_RENAME_MAP.items()}

# Only the 15 columns governed by functional dependencies (FDs)
FD_REPAIR_COLS = [
    "provider_number", "name", "address_1", "city", "state", "zip",
    "county", "phone", "type", "owner", "emergency_service",
    "condition", "measure_code", "measure_name", "state_average",
]
NON_FD_COLS = ["score", "sample"]

MEASURE_BLOCK_COLS = {"condition", "measure_code", "measure_name", "state_average"}

# FD-aware retrieval weights
BASE_WEIGHTS = {
    "provider_number": 9, "name": 8, "measure_code": 8, "state_average": 8,
    "phone": 7, "address_1": 7, "zip": 6, "measure_name": 6,
    "city": 4, "condition": 4, "county": 3, "owner": 2,
    "state": 2, "type": 1, "emergency_service": 1,
}

LOG_COLUMNS = [
    "row_id", "column", "logical_column", "dirty_value", "ground_truth",
    "pred_with_context", "pred_without_context", "context_row_ids",
    "context_target_values", "context_has_answer",
    "exact_with_context", "exact_without_context",
    "normalized_with_context", "normalized_without_context",
    "outcome", "model_error_with", "model_error_without",
    "raw_response_with", "raw_response_without",
]


class CellRepair(BaseModel):
    repaired_value: str


def model_slug(model: str) -> str:
    """Model name -> file-safe name ('mistral:latest' -> 'mistral-latest')."""
    return re.sub(r"[^A-Za-z0-9.]+", "-", model).strip("-")


def version_name(prefix: str) -> str:
    """'' -> 'orig', 'p1_' -> 'p1', 'p3_' -> 'p3'."""
    return prefix.rstrip("_") or "orig"


def context_rows_arg(value: str) -> int:
    """argparse type: integer between K_CONTEXT_MIN and K_CONTEXT_MAX."""
    try:
        k = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be an integer, got {value!r}")
    if not K_CONTEXT_MIN <= k <= K_CONTEXT_MAX:
        raise argparse.ArgumentTypeError(f"must be between {K_CONTEXT_MIN} and {K_CONTEXT_MAX}, got {k}")
    return k


def output_dir(model: str, temperature: float, k_context: int = K_CONTEXT_ROWS) -> Path:
    """Main experiment (k = 3): results/<model>/t0.0/; other k: results/<model>/t0.0_k<k>/."""
    suffix = "" if k_context == K_CONTEXT_ROWS else f"_k{k_context}"
    return RESULTS_DIR / model_slug(model) / f"t{temperature:.1f}{suffix}"


def resolve_paths(
    prefix: str, model: str, temperature: float = DEFAULT_TEMPERATURE, rep: int = 1,
    k_context: int = K_CONTEXT_ROWS,
) -> tuple[Path, Path, Path, Path, Path]:
    data_dir = HERE / "databases" if (HERE / "databases").exists() else HERE
    dirty_csv = data_dir / f"{prefix}dirty.csv"
    clean_csv = data_dir / f"{prefix}clean.csv"
    if not dirty_csv.is_file() and (HERE / f"{prefix}dirty.csv").is_file():
        data_dir = HERE
        dirty_csv = data_dir / f"{prefix}dirty.csv"
        clean_csv = data_dir / f"{prefix}clean.csv"
    # One file per model / temperature / version / repetition: no run overwrites another
    out = output_dir(model, temperature, k_context)
    stem = f"{version_name(prefix)}_rep{rep}"
    return out, dirty_csv, clean_csv, out / f"{stem}_log.csv", out / f"{stem}_repaired.csv"


def load_data(dirty_csv: Path, clean_csv: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    if not dirty_csv.is_file() or not clean_csv.is_file():
        raise FileNotFoundError(f"Missing files: {dirty_csv} and/or {clean_csv}.")

    dirty = pd.read_csv(dirty_csv, dtype=str, keep_default_na=False)
    clean = pd.read_csv(clean_csv, dtype=str, keep_default_na=False)
    dirty.columns = dirty.columns.str.strip()
    clean.columns = clean.columns.str.strip()

    if set(dirty.columns) == set(P4_RENAME_MAP.values()):
        # P4: keep the permuted column order of the CSV
        col_order = list(dirty.columns)
        clean = clean[col_order].copy()
        dirty = dirty[col_order].copy()
        logical_to_actual = P4_RENAME_MAP.copy()
    else:
        if set(clean.columns) == set(CLEAN_TO_DIRTY):
            clean = clean.rename(columns=CLEAN_TO_DIRTY)
        if set(dirty.columns) != set(CLEAN_TO_DIRTY.values()):
            raise ValueError(f"Unexpected dirty columns: {list(dirty.columns)}")
        col_order = list(CLEAN_TO_DIRTY.values())
        dirty = dirty[col_order].copy()
        clean = clean[col_order].copy()
        logical_to_actual = {c: c for c in col_order}

    ids = dirty["index"].tolist()
    clean = clean.set_index("index", drop=False).loc[ids].reset_index(drop=True)
    dirty = dirty.reset_index(drop=True)

    dirty = dirty.apply(lambda s: s.str.strip())
    clean = clean.apply(lambda s: s.str.strip())
    mask = dirty.ne(clean)

    print(f"Dirty: {dirty_csv} ({len(dirty)} rows)")
    print(f"Clean: {clean_csv} ({len(clean)} rows)")
    print(f"Differing cells: {int(mask.to_numpy().sum())}")
    return dirty, clean, logical_to_actual


def get_context_indices(
    dirty: pd.DataFrame,
    row_idx: int,
    target_actual_col: str,
    logical_to_actual: dict[str, str],
    k: int,
) -> list[int]:
    """FD-aware retrieval on the dirty table only (never looks at the ground truth)."""
    actual_to_logical = {v: k for k, v in logical_to_actual.items()}
    target_logical = actual_to_logical[target_actual_col]

    query = dirty.loc[row_idx]
    scores = pd.Series(0.0, index=dirty.index)

    for logical_col, base_w in BASE_WEIGHTS.items():
        actual_col = logical_to_actual[logical_col]
        if actual_col == target_actual_col or actual_col not in dirty.columns:
            continue
        value = query[actual_col]
        if value.lower() in {"", "empty", "null", "nan", "none"}:
            continue

        weight = base_w
        if target_logical in MEASURE_BLOCK_COLS:
            if logical_col in {"measure_code", "measure_name", "state_average", "condition", "state"}:
                weight = base_w * 3.0
            else:
                weight = base_w * 0.25

        scores += weight * dirty[actual_col].eq(value).astype(float)

    scores.loc[row_idx] = -np.inf
    ranked = scores.nlargest(min(k, len(scores) - 1))
    return ranked.index[ranked > 0].tolist()


def ask_llm(
    model: str,
    dirty_row: dict,
    target_col: str,
    context_rows: list[dict] | None,
    temperature: float = DEFAULT_TEMPERATURE,
    seed: int = SEED,
    num_thread: int = NUM_THREADS,
) -> tuple[str | None, str, str]:
    """Return (predicted value, error if any, raw model response)."""
    from ollama import chat

    payload = {"target_column": target_col, "dirty_row": dirty_row}
    if context_rows:
        payload["similar_dirty_rows"] = context_rows

    raw = ""
    try:
        response = chat(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            format=CellRepair.model_json_schema(),
            options={
                "temperature": temperature,
                "seed": seed,
                "num_predict": NUM_PREDICT,
                "num_ctx": NUM_CTX,
                "num_thread": num_thread,
            },
            keep_alive="30m",
        )
        raw = response.message.content
        value = CellRepair.model_validate_json(raw)
        return value.repaired_value.strip(), "", raw
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}", raw


def norm(text: str | None) -> str:
    return "" if text is None else "".join(text.lower().split())


def run(
    max_rows: int,
    dry_run: bool,
    prefix: str,
    include_non_fd: bool,
    model: str,
    temperature: float = DEFAULT_TEMPERATURE,
    rep: int = 1,
    num_thread: int = NUM_THREADS,
    resume: bool = True,
    k_context: int = K_CONTEXT_ROWS,
    without_context: bool = True,
) -> None:
    out_dir, dirty_csv, clean_csv, output_log, output_repaired = resolve_paths(
        prefix, model, temperature, rep, k_context
    )
    model_seed = SEED + rep  # different repetitions -> different seeds (matters only if temperature > 0)
    dirty, clean, logical_to_actual = load_data(dirty_csv, clean_csv)
    actual_to_logical = {v: k for k, v in logical_to_actual.items()}

    logical_targets = FD_REPAIR_COLS + (NON_FD_COLS if include_non_fd else [])
    target_cols = [logical_to_actual[c] for c in logical_targets]

    target_mask = dirty[target_cols].ne(clean[target_cols])
    affected = target_mask.index[target_mask.any(axis=1)].to_numpy()

    if max_rows > 0 and len(affected) > max_rows:
        rng = np.random.default_rng(SEED)
        selected = np.sort(rng.choice(affected, size=max_rows, replace=False))
    else:
        selected = affected

    positions = [
        (int(i), col)
        for i in selected
        for col in target_cols
        if bool(target_mask.at[i, col])
    ]
    print(f"\nModel: {model} | T={temperature} | rep {rep} | seed {model_seed} | context rows {k_context}"
          f"{'' if without_context else ' | with-context only'}")
    print(f"Prefix: {prefix!r} | rows with errors: {len(affected)} | selected: {len(selected)} "
          f"| cells to repair: {len(positions)}")

    if dry_run:
        print("\nDRY RUN: no Ollama calls, no files written.")
        for i, col in positions[:8]:
            ctx_idx = get_context_indices(dirty, i, col, logical_to_actual, k_context)
            ctx_vals = dirty.loc[ctx_idx, col].tolist()
            print(f"  ID {dirty.at[i, 'index']} | {col} ({actual_to_logical[col]}): "
                  f"{dirty.at[i, col]!r} -> {clean.at[i, col]!r} | ctx={ctx_vals}")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    repaired = dirty.copy()
    logs: list[dict] = []

    # Resume: skip cells already evaluated by an interrupted run
    done: set[tuple[str, str]] = set()
    if resume and output_log.is_file():
        previous = pd.read_csv(output_log, dtype=str, keep_default_na=False)
        previous = previous[previous["model_error_with"].eq("") & previous["model_error_without"].eq("")]
        logs = previous.to_dict("records")
        row_of = {rid: pos for pos, rid in enumerate(dirty["index"])}
        for rec in logs:
            done.add((rec["row_id"], rec["column"]))
            if rec["row_id"] in row_of and rec["column"] in repaired.columns:
                repaired.at[row_of[rec["row_id"]], rec["column"]] = rec["pred_with_context"]
            for k in ("exact_with_context", "exact_without_context", "normalized_with_context",
                      "normalized_without_context", "context_has_answer"):
                rec[k] = int(rec[k])
        print(f"Resuming {output_log.name}: {len(done)} cells done, {len(positions) - len(done)} left")

    metadata = {
        "model": model,
        "temperature": temperature,
        "rep": rep,
        "model_seed": model_seed,
        "row_selection_seed": SEED,
        "version": version_name(prefix),
        "dirty_csv": dirty_csv.name,
        "clean_csv": clean_csv.name,
        "cells": len(positions),
        "context_rows": k_context,
        "without_context_condition": without_context,
        "num_ctx": NUM_CTX,
        "num_predict": NUM_PREDICT,
        "num_thread": num_thread,
        "output_format": CellRepair.model_json_schema(),
        "system_prompt": SYSTEM_PROMPT,
        "start": datetime.now().isoformat(timespec="seconds"),
    }

    # Parameters are saved right away, so that a resumed run can check it uses the same settings
    meta_path = output_log.with_suffix(".json")
    if done and meta_path.is_file():
        before = json.loads(meta_path.read_text(encoding="utf-8"))
        for key in ("system_prompt", "context_rows", "temperature", "model", "output_format"):
            if before.get(key) != metadata.get(key):
                raise SystemExit(
                    f"\nERROR: {output_log.name} was produced with a different '{key}'.\n"
                    f"Move or delete {out_dir} and run again.")
    elif done and not meta_path.is_file():
        raise SystemExit(
            f"\nERROR: {output_log.name} is a partial log from an older version of the script "
            f"(no saved parameters).\nMove or delete {out_dir} and run again.")
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    for i, col in tqdm(positions, desc=f"{model} T={temperature} {version_name(prefix)} rep{rep}"):
        if (str(dirty.at[i, "index"]), col) in done:
            continue
        original = dirty.at[i, col]
        truth = clean.at[i, col]
        # Keeps the exact CSV column order (essential for P4)
        dirty_row = dirty.loc[i].drop(labels="index").to_dict()

        context_idx = get_context_indices(dirty, i, col, logical_to_actual, k_context)
        context_rows = dirty.loc[context_idx].drop(columns="index").to_dict("records")
        context_values = dirty.loc[context_idx, col].tolist()
        context_ids = dirty.loc[context_idx, "index"].tolist()

        with_ctx, error_with, raw_with = ask_llm(
            model, dirty_row, col, context_rows, temperature, model_seed, num_thread)
        if without_context:
            without_ctx, error_without, raw_without = ask_llm(
                model, dirty_row, col, None, temperature, model_seed, num_thread)
        else:
            # Extra experiment: the without-context condition is already in the main experiment
            without_ctx, error_without, raw_without = None, "", ""

        if with_ctx is not None:
            repaired.at[i, col] = with_ctx

        ok_with = int(with_ctx == truth) if with_ctx is not None else 0
        ok_without = int(without_ctx == truth) if without_ctx is not None else 0
        if ok_with and not ok_without:
            outcome = "Correct only with context"
        elif ok_with and ok_without:
            outcome = "Correct both ways"
        elif not ok_with and ok_without:
            outcome = "Correct only without context"
        else:
            outcome = "Incorrect"

        logs.append({
            "row_id": dirty.at[i, "index"],
            "column": col,
            "logical_column": actual_to_logical[col],
            "dirty_value": original,
            "ground_truth": truth,
            "pred_with_context": with_ctx,
            "pred_without_context": without_ctx,
            "context_row_ids": " | ".join(context_ids),
            "context_target_values": " | ".join(context_values),
            "context_has_answer": int(truth in context_values),
            "exact_with_context": ok_with,
            "exact_without_context": ok_without,
            "normalized_with_context": int(norm(with_ctx) == norm(truth)) if with_ctx is not None else 0,
            "normalized_without_context": int(norm(without_ctx) == norm(truth)) if without_ctx is not None else 0,
            "outcome": outcome,
            "model_error_with": error_with,
            "model_error_without": error_without,
            "raw_response_with": raw_with,
            "raw_response_without": raw_without,
        })

        if len(logs) % 5 == 0:
            pd.DataFrame(logs, columns=LOG_COLUMNS).to_csv(output_log, index=False)
            repaired.to_csv(output_repaired, index=False)

    results = pd.DataFrame(logs, columns=LOG_COLUMNS)
    results.to_csv(output_log, index=False)
    repaired.to_csv(output_repaired, index=False)
    metadata["end"] = datetime.now().isoformat(timespec="seconds")
    metadata["model_errors"] = int(
        (results["model_error_with"].ne("") | results["model_error_without"].ne("")).sum()
    )
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n================== RESULTS ==================")
    print(f"Cells tested: {len(results)}")
    if len(results):
        for name, col_m in [
            ("Exact accuracy, with context", "exact_with_context"),
            ("Exact accuracy, without context", "exact_without_context"),
            ("Normalized accuracy, with context", "normalized_with_context"),
            ("Normalized accuracy, without context", "normalized_without_context"),
            ("Answer present in context", "context_has_answer"),
        ]:
            print(f"{name}: {results[col_m].mean():.2%}")
        print("\nExact accuracy by logical column:")
        print((results.groupby("logical_column")[
            ["exact_with_context", "exact_without_context", "context_has_answer"]
        ].mean() * 100).round(2).to_string())
        print("\nOutcomes:")
        print(results["outcome"].value_counts().to_string())
    print(f"\nLog: {output_log}")
    print(f"Repaired CSV: {output_repaired}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hospital cell repair with a local LLM (Ollama)")
    parser.add_argument("--dry-run", action="store_true", help="Show the cells to repair without calling Ollama")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help=f"Ollama model (default {DEFAULT_MODEL})")
    parser.add_argument("--max-rows", type=int, default=MAX_ROWS, help="Rows WITH errors to test (0 = all)")
    parser.add_argument("--prefix", type=str, default="", choices=PREFIXES,
                        help="CSV prefix in databases/: '' (original), p1_, p2_, p3_, p4_")
    parser.add_argument("--include-non-fd", action="store_true", help="Also repair score and sample (no FDs)")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE,
                        help="Model temperature (main: 0; extra: 0.3, 0.8)")
    parser.add_argument("--rep", type=int, default=1, help="Repetition number (1, 2, 3): sets file name and seed")
    parser.add_argument("--num-thread", type=int, default=NUM_THREADS,
                        help=f"CPU threads for Ollama (default {NUM_THREADS})")
    parser.add_argument("--context-rows", "--k-context", dest="k_context", type=context_rows_arg,
                        default=K_CONTEXT_ROWS, metavar="N",
                        help=f"Context rows per cell, {K_CONTEXT_MIN}-{K_CONTEXT_MAX} (default {K_CONTEXT_ROWS})")
    parser.add_argument("--context-only", action="store_true",
                        help="Skip the without-context condition (already in the main experiment)")
    parser.add_argument("--no-resume", action="store_true", help="Start over even if a partial log exists")
    args = parser.parse_args()
    if args.max_rows < 0:
        parser.error("--max-rows must be >= 0")
    if args.rep < 1:
        parser.error("--rep must be >= 1")
    run(
        max_rows=args.max_rows,
        dry_run=args.dry_run,
        prefix=args.prefix,
        include_non_fd=args.include_non_fd,
        model=args.model,
        temperature=args.temperature,
        rep=args.rep,
        num_thread=args.num_thread,
        resume=not args.no_resume,
        k_context=args.k_context,
        without_context=not args.context_only,
    )
