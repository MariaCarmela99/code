"""Run the LLM experiments in bulk: every dataset version x every repetition.

    python run_experiments.py --model llama3.1:8b                              # main: T=0, 3 reps
    python run_experiments.py --model llama3.1:70b --max-rows 2 --reps 1       # timing test
    python run_experiments.py --model llama3.1:8b mistral:latest --context-rows 1
    python run_experiments.py --model llama3.1:8b --temperature 0.3 0.8

Interrupted? Run the same command again: it resumes from the missing cells.
"""

from __future__ import annotations

import argparse
import subprocess
import time

import llm_repair as lr


def main() -> None:
    parser = argparse.ArgumentParser(description="Bulk experiments (versions x repetitions)")
    parser.add_argument("--model", nargs="+", default=[lr.DEFAULT_MODEL], help="One or more Ollama models")
    parser.add_argument("--temperature", nargs="+", type=float, default=[lr.DEFAULT_TEMPERATURE],
                        help="One or more temperatures (default 0)")
    parser.add_argument("--reps", type=int, default=3, help="Number of repetitions (default 3)")
    parser.add_argument("--prefixes", nargs="+", default=lr.PREFIXES,
                        help="Versions to run; use orig for the original")
    parser.add_argument("--max-rows", type=int, default=0, help="0 = all cells (recommended)")
    parser.add_argument("--num-thread", type=int, default=lr.NUM_THREADS)
    parser.add_argument("--context-rows", "--k-context", dest="k_context", type=lr.context_rows_arg,
                        default=lr.K_CONTEXT_ROWS, metavar="N",
                        help=f"Context rows per cell, {lr.K_CONTEXT_MIN}-{lr.K_CONTEXT_MAX} "
                             f"(default {lr.K_CONTEXT_ROWS} = main experiment)")
    args = parser.parse_args()

    prefixes = ["" if p in ("orig", "''", '""') else p for p in args.prefixes]
    total = len(args.model) * len(args.temperature) * args.reps * len(prefixes)
    n = 0
    for model in args.model:
        for temperature in args.temperature:
            for rep in range(1, args.reps + 1):
                for prefix in prefixes:
                    n += 1
                    print(f"\n######## [{n}/{total}] {model} | T={temperature} | "
                          f"{lr.version_name(prefix)} | rep {rep} | k={args.k_context} ########")
                    start = time.time()
                    lr.run(
                        max_rows=args.max_rows,
                        dry_run=False,
                        prefix=prefix,
                        include_non_fd=False,
                        model=model,
                        temperature=temperature,
                        rep=rep,
                        num_thread=args.num_thread,
                        resume=True,
                        k_context=args.k_context,
                        # with k != 3 the without-context condition is redundant: it is in the main experiment
                        without_context=args.k_context == lr.K_CONTEXT_ROWS,
                    )
                    print(f"Time: {(time.time() - start) / 60:.1f} min")
        # Free RAM before the next model
        subprocess.run(["ollama", "stop", model], check=False)


if __name__ == "__main__":
    main()
