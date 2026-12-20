"""Lab runner: sets up the machine, checks everything, runs the experiments and the analysis.

Works on Windows, macOS and Linux. Run it from the repository folder (code/).

    python lab.py --quick              # checks + timing estimate (a few minutes)
    python lab.py                      # full experiment + analysis (many hours)
    python lab.py --analysis-only      # analysis of saved results only
    python lab.py --temperatures       # extra analysis at T = 0.3 and 0.8
    python lab.py --context-rows 1     # extra experiment: 0-5 context rows (default 3 = main)

Interrupted? Run the same command again: it resumes from the missing cells.
"""

from __future__ import annotations

import argparse
import importlib.util
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
MODELS = ["llama3.1:8b", "mistral:latest"]
LIBRARIES = ["numpy", "pandas", "pydantic", "tqdm", "ollama"]
REQUESTS_PER_MODEL = 13_650   # 5 versions x 3 reps x 455 cells x 2 conditions


def context_rows_arg(value: str) -> int:
    """Integer between 0 and 5 (same limits as llm_repair.py)."""
    try:
        k = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be an integer, got {value!r}")
    if not 0 <= k <= 5:
        raise argparse.ArgumentTypeError(f"must be between 0 and 5, got {k}")
    return k


def title(text: str) -> None:
    print("\n" + "=" * 70 + f"\n{text}\n" + "=" * 70, flush=True)


def execute(cmd: list[str], description: str) -> None:
    print(f"\n> {description}\n  {' '.join(cmd)}", flush=True)
    if subprocess.run(cmd, cwd=HERE).returncode != 0:
        sys.exit(f"\nERROR in: {description}. Copy the message above and ask for help.")


def check_libraries() -> None:
    title("1. Python libraries")
    missing = [m for m in LIBRARIES if importlib.util.find_spec(m) is None]
    if missing:
        print("Missing:", ", ".join(missing))
        execute([PY, "-m", "pip", "install", "-r", "requirements.txt"], "Installing libraries")
    else:
        print("All installed.")


def check_ollama(models: list[str]) -> None:
    title("2. Ollama and models")
    if shutil.which("ollama") is None:
        sys.exit("Ollama not found. Install it from https://ollama.com/download and run again.")
    listing = subprocess.run(["ollama", "list"], capture_output=True, text=True)
    if listing.returncode != 0:
        sys.exit("Ollama is not responding. Open the Ollama app (or run 'ollama serve') and run again.")
    for m in models:
        name = m if ":" in m else m + ":latest"
        if name in listing.stdout:
            print(f"{m}: already downloaded.")
        else:
            execute(["ollama", "pull", m], f"Downloading {m}")


def check_data() -> None:
    title("3. Datasets and perturbations")
    execute([PY, "baseline/check_perturbations.py"], "P1-P4 properties")
    execute([PY, "llm_repair.py", "--dry-run"], "Cells to evaluate (expected: 455)")


def analysis(step: str) -> None:
    title(f"{step}Analysis")
    execute([PY, "bootstrap_analysis.py"], "Paired bootstrap, prior prevalence, variability")


def main() -> None:
    ap = argparse.ArgumentParser(description="Thesis lab: experiments and analysis")
    ap.add_argument("--quick", action="store_true", help="Checks and timing estimate only")
    ap.add_argument("--analysis-only", action="store_true", help="Analyse saved results only")
    ap.add_argument("--temperatures", action="store_true", help="Extra analysis at T = 0.3 and 0.8")
    ap.add_argument("--context-rows", type=context_rows_arg, default=3, metavar="N",
                    help="Context rows per cell, 0-5 (default 3 = main experiment). Other values run only "
                         "the with-context condition and save to a separate folder (e.g. t0.0_k1)")
    ap.add_argument("--k1", action="store_true", help="Shortcut for --context-rows 1")
    ap.add_argument("--models", nargs="+", default=MODELS, help=f"Ollama models (default: {' '.join(MODELS)})")
    ap.add_argument("--num-thread", type=int, default=None, help="CPU threads for Ollama")
    args = ap.parse_args()

    if args.analysis_only:
        analysis("")
        return

    extra = ["--num-thread", str(args.num_thread)] if args.num_thread else []
    rows = 1 if args.k1 else args.context_rows
    k = ["--context-rows", str(rows)] if rows != 3 else []

    check_libraries()
    check_ollama(args.models)
    check_data()

    if args.quick:
        title("4. Timing test (2 rows per version, 1 repetition)")
        start = time.time()
        execute([PY, "run_experiments.py", "--model", args.models[0], "--max-rows", "2", "--reps", "1"]
                + k + extra, "Test with the first model")
        print(f"\nDone in {(time.time() - start) / 60:.1f} min.")
        print(f"Full run: ~{REQUESTS_PER_MODEL:,} requests per model. Start it in the evening with "
              f"'python lab.py' and disable sleep mode.")
        return

    temperatures = ["0.3", "0.8"] if args.temperatures else ["0"]
    desc = f"{rows} context rows (with-context only)" if rows != 3 else "3 context rows"
    title(f"4. Experiment: {', '.join(args.models)} | {desc} | T={', '.join(temperatures)} | 3 reps")
    print("This takes hours. If interrupted, run the same command again to resume.")
    start = time.time()
    execute([PY, "run_experiments.py", "--model", *args.models, "--temperature", *temperatures] + k + extra,
            "LLM experiments")
    print(f"\nExperiments done in {(time.time() - start) / 3600:.1f} h.")

    analysis("5. ")
    print("\nDone. Numbers: results/bootstrap_analysis.csv; per-cell logs: results/.")


if __name__ == "__main__":
    main()
