"""Laboratorio: prepara il computer, controlla tutto, lancia gli esperimenti e l'analisi.

Funziona su Windows, macOS e Linux. Va lanciato dalla cartella del repository (code/).

    python laboratorio.py --prova        # 1) prova veloce: controlli + stima dei tempi (pochi minuti)
    python laboratorio.py                # 2) esperimento completo + analisi (molte ore)
    python laboratorio.py --analisi      # 3) solo l'analisi dei risultati già salvati
    python laboratorio.py --temperature  # 4) dopo: analisi aggiuntiva a temperatura 0,3 e 0,8
    python laboratorio.py --righe-contesto 1   # 5) esperimento aggiuntivo: numero di righe di contesto
                                               #    da 0 a 5 (default 3 = esperimento principale)

Se l'esperimento si interrompe, rilanciando lo stesso comando riparte dalle celle mancanti.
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
MODELLI = ["llama3.1:8b", "mistral:latest"]
LIBRERIE = ["numpy", "pandas", "pydantic", "tqdm", "ollama"]


def righe_contesto_arg(valore: str) -> int:
    """Intero tra 0 e 5 (stessi limiti di test_hospitals.py)."""
    try:
        k = int(valore)
    except ValueError:
        raise argparse.ArgumentTypeError(f"deve essere un numero intero, non {valore!r}")
    if not 0 <= k <= 5:
        raise argparse.ArgumentTypeError(f"deve essere compreso tra 0 e 5 (valore dato: {k})")
    return k


def titolo(testo: str) -> None:
    print("\n" + "=" * 70 + f"\n{testo}\n" + "=" * 70, flush=True)


def esegui(cmd: list[str], descrizione: str) -> None:
    print(f"\n> {descrizione}\n  {' '.join(cmd)}", flush=True)
    r = subprocess.run(cmd, cwd=HERE)
    if r.returncode != 0:
        sys.exit(f"\nERRORE durante: {descrizione}. Copia il messaggio qui sopra e chiedi aiuto.")


def controlla_librerie() -> None:
    titolo("1. Librerie Python")
    mancanti = [m for m in LIBRERIE if importlib.util.find_spec(m) is None]
    if mancanti:
        print("Mancano:", ", ".join(mancanti), "- le installo con pip.")
        esegui([PY, "-m", "pip", "install", "-r", "requirements.txt"], "Installazione delle librerie")
    else:
        print("Tutte le librerie sono installate.")


def controlla_ollama(modelli: list[str]) -> None:
    titolo("2. Ollama e modelli")
    if shutil.which("ollama") is None:
        sys.exit("Ollama non è installato (o non è nel PATH).\n"
                 "Scaricalo da https://ollama.com/download, installalo, poi rilancia questo comando.")
    elenco = subprocess.run(["ollama", "list"], capture_output=True, text=True)
    if elenco.returncode != 0:
        sys.exit("Ollama è installato ma non risponde. Apri l'applicazione Ollama (o lancia 'ollama serve') "
                 "e rilancia questo comando.")
    installati = elenco.stdout
    for m in modelli:
        nome = m if ":" in m else m + ":latest"
        if nome in installati:
            print(f"Modello {m}: già scaricato.")
        else:
            esegui(["ollama", "pull", m], f"Scaricamento del modello {m} (può richiedere qualche minuto)")


def controlli_dati() -> None:
    titolo("3. Controllo dei dataset e delle perturbazioni")
    esegui([PY, "baseline/check_perturbazioni.py"], "Proprietà di P1, P2, P3, P4")
    esegui([PY, "test_hospitals.py", "--dry-run"], "Celle da valutare (devono essere 455)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Laboratorio della tesi: esperimenti e analisi")
    ap.add_argument("--prova", action="store_true", help="Solo controlli e stima dei tempi")
    ap.add_argument("--analisi", action="store_true", help="Solo analisi dei risultati salvati")
    ap.add_argument("--temperature", action="store_true", help="Analisi aggiuntiva a temperatura 0,3 e 0,8")
    ap.add_argument("--righe-contesto", type=righe_contesto_arg, default=3, metavar="N",
                    help="Righe di contesto per cella: da 0 a 5 (default 3 = esperimento principale). "
                         "Con un valore diverso da 3 si esegue solo la condizione con contesto e i risultati "
                         "vanno in una cartella separata (es. t0.0_k1)")
    ap.add_argument("--k1", action="store_true", help="Scorciatoia per --righe-contesto 1")
    ap.add_argument("--modelli", nargs="+", default=MODELLI, help="Modelli Ollama (default: llama3.1:8b mistral:latest)")
    ap.add_argument("--num-thread", type=int, default=None, help="Thread CPU per Ollama (default dello script)")
    args = ap.parse_args()

    extra = ["--num-thread", str(args.num_thread)] if args.num_thread else []

    if args.analisi:
        titolo("Analisi dei risultati")
        esegui([PY, "analisi_bootstrap.py"], "Bootstrap appaiato, prevalenza del prior, variabilità")
        return

    controlla_librerie()
    controlla_ollama(args.modelli)
    controlli_dati()

    if args.prova:
        titolo("4. Prova veloce per stimare i tempi (2 righe per versione, 1 ripetizione)")
        inizio = time.time()
        righe_prova = 1 if args.k1 else args.righe_contesto
        k_prova = ["--righe-contesto", str(righe_prova)] if righe_prova != 3 else []
        esegui([PY, "esegui_esperimenti.py", "--model", args.modelli[0], "--max-rows", "2", "--reps", "1"]
               + k_prova + extra, "Prova con il primo modello")
        minuti = (time.time() - inizio) / 60
        print(f"\nProva completata in {minuti:.1f} minuti.")
        print("L'esperimento completo fa circa 13.650 richieste per modello: lancialo la sera con")
        print("    python laboratorio.py")
        print("e disattiva la sospensione automatica del computer mentre gira.")
        print("(I file della prova sono in risultati/: verranno completati dall'esperimento vero.)")
        return

    temperature = ["0.3", "0.8"] if args.temperature else ["0"]
    righe = 1 if args.k1 else args.righe_contesto
    k = ["--righe-contesto", str(righe)] if righe != 3 else []
    descr = f"{righe} righe di contesto (solo condizione con contesto), " if righe != 3 else "3 righe di contesto, "
    titolo(f"4. Esperimento: modelli {', '.join(args.modelli)}, {descr}temperatura {', '.join(temperature)}, "
           f"3 ripetizioni")
    print("Può richiedere molte ore. Se si interrompe, rilancia lo stesso comando: riparte da dove era rimasto.")
    inizio = time.time()
    esegui([PY, "esegui_esperimenti.py", "--model", *args.modelli, "--temperature", *temperature] + k + extra,
           "Esperimenti con l'LLM")
    print(f"\nEsperimenti completati in {(time.time() - inizio) / 3600:.1f} ore.")

    titolo("5. Analisi dei risultati")
    esegui([PY, "analisi_bootstrap.py"], "Bootstrap appaiato, prevalenza del prior, variabilità")
    print("\nFatto. I numeri sono in risultati/analisi_bootstrap.csv; i log di ogni cella in risultati/.")


if __name__ == "__main__":
    main()
