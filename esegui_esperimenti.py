"""Lancia in blocco gli esperimenti LLM: tutte le versioni del dataset x tutte le ripetizioni.

Funziona allo stesso modo su Windows, macOS e Linux (non servono script di shell).

Esempi:
    # configurazione principale: temperatura 0, tre ripetizioni, tutte le versioni
    python esegui_esperimenti.py --model llama3.1:8b

    # prova veloce per stimare i tempi (2 righe per versione, una ripetizione)
    python esegui_esperimenti.py --model llama3.1:70b --max-rows 2 --reps 1

    # esperimento aggiuntivo con una sola riga di contesto (solo condizione con contesto)
    python esegui_esperimenti.py --model llama3.1:8b mistral:latest --righe-contesto 1

    # analisi aggiuntiva sulla temperatura
    python esegui_esperimenti.py --model llama3.1:8b --temperature 0.3 0.8

    # più modelli in sequenza
    python esegui_esperimenti.py --model llama3.1:8b mistral:latest llama3.1:70b

Se un'esecuzione si interrompe, rilanciando lo stesso comando riparte dalle celle mancanti.
"""

from __future__ import annotations

import argparse
import subprocess
import time

import test_hospitals as th


def main() -> None:
    parser = argparse.ArgumentParser(description="Esperimenti in blocco (versioni x ripetizioni)")
    parser.add_argument("--model", nargs="+", default=[th.DEFAULT_MODEL],
                        help="Uno o più modelli Ollama (es. llama3.1:8b mistral:latest)")
    parser.add_argument("--temperature", nargs="+", type=float, default=[th.DEFAULT_TEMPERATURE],
                        help="Una o più temperature (default 0)")
    parser.add_argument("--reps", type=int, default=3, help="Numero di ripetizioni (default 3)")
    parser.add_argument("--prefixes", nargs="+", default=th.PREFIXES,
                        help="Versioni da eseguire; per l'originale usare orig")
    parser.add_argument("--max-rows", type=int, default=0, help="0 = tutte le celle (consigliato)")
    parser.add_argument("--num-thread", type=int, default=th.NUM_THREADS)
    parser.add_argument("--righe-contesto", "--k-context", dest="k_context", type=th.righe_contesto,
                        default=th.K_CONTEXT_ROWS, metavar="N",
                        help=f"Righe di contesto per cella: da {th.K_CONTEXT_MIN} a {th.K_CONTEXT_MAX} "
                             f"(default {th.K_CONTEXT_ROWS} = esperimento principale)")
    args = parser.parse_args()

    prefixes = ["" if p in ("orig", "''", '""') else p for p in args.prefixes]
    total = len(args.model) * len(args.temperature) * args.reps * len(prefixes)
    k = 0
    for model in args.model:
        for temperature in args.temperature:
            for rep in range(1, args.reps + 1):
                for prefix in prefixes:
                    k += 1
                    print(f"\n######## [{k}/{total}] {model} | T={temperature} | "
                          f"{th.version_name(prefix)} | rep {rep} | contesto k={args.k_context} ########")
                    start = time.time()
                    th.run(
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
                        # con k diverso da 3 la condizione senza contesto non serve: è già nel principale
                        senza_contesto=args.k_context == th.K_CONTEXT_ROWS,
                    )
                    print(f"Tempo: {(time.time() - start) / 60:.1f} minuti")
        # Libera la RAM prima di passare al modello successivo
        subprocess.run(["ollama", "stop", model], check=False)


if __name__ == "__main__":
    main()
