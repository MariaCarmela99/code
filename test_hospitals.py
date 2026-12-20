"""Esperimento di cell repair (Hospital dirty/clean) con LLM locale (Ollama) + retrieval.
Supporta il dataset originale e le perturbazioni (p1_, p2_, p3it_, p4_) da protocollo.

Esecuzione (una singola configurazione):
    python test_hospitals.py --dry-run
    python test_hospitals.py --prefix p1_
    python test_hospitals.py --prefix p3it_                    (P3, trapianto nel dominio italiano)
    python test_hospitals.py --model mistral:latest --prefix p1_
    python test_hospitals.py --prefix p2_ --temperature 0.3 --rep 2

Per lanciare in blocco tutte le versioni e le tre ripetizioni usare esegui_esperimenti.py.

Configurazione principale: temperatura 0, tre ripetizioni (--rep 1, 2, 3).
L'output del modello è sempre un oggetto JSON {"repaired_value": "..."} (stesso schema in
tutte le condizioni, con e senza contesto), così si ottiene solo il valore predetto.

I risultati vanno in risultati/<modello>/t<temperatura>/<versione>_rep<r>_log.csv
(per esempio risultati/llama3.1-8b/t0.0/p1_rep1_log.csv), con accanto un file .json
che registra modello, temperatura, seme, prompt e data dell'esecuzione.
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

# ============================= CONFIGURAZIONE =============================
DEFAULT_MODEL = "llama3.1:8b"   # Modello di default; override con --model (es. mistral:latest)
DEFAULT_TEMPERATURE = 0.0       # Configurazione principale; poi 0.3 e 0.8 con --temperature
MAX_ROWS = 0                    # Righe CON errori; 0 = tutte (455 celle: serve per il confronto appaiato)
K_CONTEXT_ROWS = 3                # Righe di contesto dell'esperimento principale
K_CONTEXT_MIN, K_CONTEXT_MAX = 0, 5   # Valori ammessi per --righe-contesto
NUM_THREADS = 6                 # Override con --num-thread (sul PC con più core si può alzare)
SEED = 42                       # Seme per la selezione delle righe; il seme del modello è SEED + rep
NUM_CTX = 4096
NUM_PREDICT = 128

# Il messaggio di sistema descrive solo il compito: non nomina il tipo di dati (per esempio
# "hospital"), per non richiamare il nome del benchmark e non rivelare lo schema in P4.
SYSTEM_PROMPT = (
    "You are repairing one corrupted cell in a CSV table. "
    "Infer the most likely original value using the other fields and functional dependencies. "
    "Reference rows, if supplied, come from a noisy dataset and might "
    "also contain errors; use them as evidence, not as unquestionable truth. "
    "Keep exact spelling, spacing, and formatting. "
    "Output only the JSON object specified by the schema."
)

HERE = Path(__file__).resolve().parent

# Prefissi dei dataset in db/: "" = originale; p3it_ è P3 (trapianto nel dominio italiano)
PREFIXES = ["", "p1_", "p2_", "p3it_", "p4_"]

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

# Mappa usata in P4 (Perturbazione superficiale: ridenominazione colonne)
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

# Solo le 15 colonne governate da Dipendenze Funzionali (FD).
FD_REPAIR_COLS = [
    "provider_number", "name", "address_1", "city", "state", "zip",
    "county", "phone", "type", "owner", "emergency_service",
    "condition", "measure_code", "measure_name", "state_average",
]
NON_FD_COLS = ["score", "sample"]

MEASURE_BLOCK_COLS = {"condition", "measure_code", "measure_name", "state_average"}

# Pesi FD-aware con state_average valorizzato a 8.
BASE_WEIGHTS = {
    "provider_number": 9, "name": 8, "measure_code": 8, "state_average": 8,
    "phone": 7, "address_1": 7, "zip": 6, "measure_name": 6,
    "city": 4, "condition": 4, "county": 3, "owner": 2,
    "state": 2, "type": 1, "emergency_service": 1,
}

LOG_COLUMNS = [
    "row_id", "column", "logical_column", "valore_sporco", "ground_truth",
    "pred_con_contesto", "pred_senza_contesto", "context_row_ids",
    "context_target_values", "context_has_answer",
    "exact_con_contesto", "exact_senza_contesto",
    "normalized_con_contesto", "normalized_senza_contesto",
    "esito", "errore_modello_con", "errore_modello_senza",
    "risposta_grezza_con", "risposta_grezza_senza",
]


class CellRepair(BaseModel):
    repaired_value: str


def model_slug(model: str) -> str:
    """Nome modello -> suffisso valido per i file (es. 'mistral:latest' -> 'mistral-latest')."""
    return re.sub(r"[^A-Za-z0-9.]+", "-", model).strip("-")


def version_name(prefix: str) -> str:
    """'' -> 'orig', 'p1_' -> 'p1', 'p3it_' -> 'p3it'."""
    return prefix.rstrip("_") or "orig"


def righe_contesto(valore: str) -> int:
    """Tipo per argparse: intero tra K_CONTEXT_MIN e K_CONTEXT_MAX."""
    try:
        k = int(valore)
    except ValueError:
        raise argparse.ArgumentTypeError(f"deve essere un numero intero, non {valore!r}")
    if not K_CONTEXT_MIN <= k <= K_CONTEXT_MAX:
        raise argparse.ArgumentTypeError(
            f"deve essere compreso tra {K_CONTEXT_MIN} e {K_CONTEXT_MAX} (valore dato: {k})")
    return k


def output_dir(model: str, temperature: float, k_context: int = K_CONTEXT_ROWS) -> Path:
    # Esperimento principale (k = 3): risultati/<modello>/t0.0/
    # Esperimento aggiuntivo con un numero diverso di righe di contesto: risultati/<modello>/t0.0_k1/
    suffix = "" if k_context == K_CONTEXT_ROWS else f"_k{k_context}"
    return HERE / "risultati" / model_slug(model) / f"t{temperature:.1f}{suffix}"


def resolve_paths(
    prefix: str, model: str, temperature: float = DEFAULT_TEMPERATURE, rep: int = 1,
    k_context: int = K_CONTEXT_ROWS,
) -> tuple[Path, Path, Path, Path, Path]:
    data_dir = HERE / "db" if (HERE / "db").exists() else HERE
    dirty_csv = data_dir / f"{prefix}dirty.csv"
    clean_csv = data_dir / f"{prefix}clean.csv"
    if not dirty_csv.is_file() and (HERE / f"{prefix}dirty.csv").is_file():
        data_dir = HERE
        dirty_csv = data_dir / f"{prefix}dirty.csv"
        clean_csv = data_dir / f"{prefix}clean.csv"
    # Un file per ogni combinazione modello / temperatura / versione / ripetizione:
    # nessuna esecuzione sovrascrive un'altra.
    out = output_dir(model, temperature, k_context)
    stem = f"{version_name(prefix)}_rep{rep}"
    output_log = out / f"{stem}_log.csv"
    output_repaired = out / f"{stem}_repaired.csv"
    return out, dirty_csv, clean_csv, output_log, output_repaired


def load_data(dirty_csv: Path, clean_csv: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    if not dirty_csv.is_file() or not clean_csv.is_file():
        raise FileNotFoundError(f"File mancanti: {dirty_csv} e/o {clean_csv}.")

    dirty = pd.read_csv(dirty_csv, dtype=str, keep_default_na=False)
    clean = pd.read_csv(clean_csv, dtype=str, keep_default_na=False)
    dirty.columns = dirty.columns.str.strip()
    clean.columns = clean.columns.str.strip()

    # Gestione trasparente sia dello schema standard sia dello schema P4 (colonne rinominate e permutate)
    if set(dirty.columns) == set(P4_RENAME_MAP.values()):
        # In P4 preserviamo l'ordine permutato delle colonne presente nel CSV!
        col_order = list(dirty.columns)
        clean = clean[col_order].copy()
        dirty = dirty[col_order].copy()
        logical_to_actual = P4_RENAME_MAP.copy()
    else:
        if set(clean.columns) == set(CLEAN_TO_DIRTY):
            clean = clean.rename(columns=CLEAN_TO_DIRTY)
        if set(dirty.columns) != set(CLEAN_TO_DIRTY.values()):
            raise ValueError(f"Colonne dirty inattese: {list(dirty.columns)}")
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

    print(f"Dirty: {dirty_csv} ({len(dirty)} righe)")
    print(f"Clean: {clean_csv} ({len(clean)} righe)")
    print(f"Totale celle differenti: {int(mask.to_numpy().sum())}")
    return dirty, clean, logical_to_actual


def get_context_indices(
    dirty: pd.DataFrame,
    row_idx: int,
    target_actual_col: str,
    logical_to_actual: dict[str, str],
    k: int,
) -> list[int]:
    """Retrieval FD-aware solo sul dirty (senza consultare la ground truth)."""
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
    """Restituisce (valore predetto, eventuale errore, risposta grezza del modello).

    Il formato di output è lo stesso schema JSON in tutte le condizioni (con e senza
    contesto, ogni versione, ogni temperatura): il modello restituisce solo il valore.
    """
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
    senza_contesto: bool = True,
) -> None:
    out_dir, dirty_csv, clean_csv, output_log, output_repaired = resolve_paths(
        prefix, model, temperature, rep, k_context
    )
    model_seed = SEED + rep  # ripetizioni diverse -> semi diversi (conta solo con temperatura > 0)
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
    print(f"\nModello: {model}  |  temperatura: {temperature}  |  ripetizione: {rep}  |  seme: {model_seed}"
          f"  |  righe di contesto: {k_context}{'' if senza_contesto else '  |  solo condizione con contesto'}")
    print(f"Prefisso attivo: {prefix!r}")
    print(f"Righe con errori nelle colonne target: {len(affected)}")
    print(f"Righe selezionate per il test: {len(selected)}")
    print(f"Celle reali da riparare: {len(positions)}")

    if dry_run:
        print("\nDRY-RUN: nessuna chiamata a Ollama; nessun file modificato.")
        for i, col in positions[:8]:
            ctx_idx = get_context_indices(dirty, i, col, logical_to_actual, k_context)
            ctx_vals = dirty.loc[ctx_idx, col].tolist()
            print(f"  ID {dirty.at[i, 'index']} | {col} ({actual_to_logical[col]}): "
                  f"{dirty.at[i, col]!r} -> {clean.at[i, col]!r} | ctx={ctx_vals}")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    repaired = dirty.copy()
    logs: list[dict] = []

    # Ripresa: se l'esecuzione era stata interrotta, salta le celle già valutate.
    done: set[tuple[str, str]] = set()
    if resume and output_log.is_file():
        previous = pd.read_csv(output_log, dtype=str, keep_default_na=False)
        previous = previous[previous["errore_modello_con"].eq("") & previous["errore_modello_senza"].eq("")]
        logs = previous.to_dict("records")
        row_of = {rid: pos for pos, rid in enumerate(dirty["index"])}
        for rec in logs:
            done.add((rec["row_id"], rec["column"]))
            if rec["row_id"] in row_of and rec["column"] in repaired.columns:
                repaired.at[row_of[rec["row_id"]], rec["column"]] = rec["pred_con_contesto"]
            for k in ("exact_con_contesto", "exact_senza_contesto", "normalized_con_contesto",
                      "normalized_senza_contesto", "context_has_answer"):
                rec[k] = int(rec[k])
        print(f"Ripresa da {output_log.name}: {len(done)} celle già fatte, ne restano "
              f"{len(positions) - len(done)}")

    metadata = {
        "modello": model,
        "temperatura": temperature,
        "ripetizione": rep,
        "seme_modello": model_seed,
        "seme_selezione_righe": SEED,
        "versione": version_name(prefix),
        "dirty_csv": dirty_csv.name,
        "clean_csv": clean_csv.name,
        "celle": len(positions),
        "k_righe_contesto": k_context,
        "condizione_senza_contesto": senza_contesto,
        "num_ctx": NUM_CTX,
        "num_predict": NUM_PREDICT,
        "num_thread": num_thread,
        "formato_output": CellRepair.model_json_schema(),
        "system_prompt": SYSTEM_PROMPT,
        "inizio": datetime.now().isoformat(timespec="seconds"),
    }

    # I parametri vengono salvati subito, così una ripresa può verificare di usare le stesse impostazioni
    meta_path = output_log.with_suffix(".json")
    if done and meta_path.is_file():
        prima = json.loads(meta_path.read_text(encoding="utf-8"))
        for chiave in ("system_prompt", "k_righe_contesto", "temperatura", "modello", "formato_output"):
            if prima.get(chiave) != metadata.get(chiave):
                raise SystemExit(
                    f"\nERRORE: {output_log.name} è stato prodotto con un valore diverso di '{chiave}'.\n"
                    f"Per non mescolare risultati incoerenti, sposta o cancella la cartella {out_dir} e rilancia.")
    elif done and not meta_path.is_file():
        raise SystemExit(
            f"\nERRORE: {output_log.name} è un log parziale di una versione precedente dello script "
            f"(senza parametri salvati).\nSposta o cancella la cartella {out_dir} e rilancia.")
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    for i, col in tqdm(positions, desc=f"{model} T={temperature} {version_name(prefix)} rep{rep}"):
        if (str(dirty.at[i, "index"]), col) in done:
            continue
        original = dirty.at[i, col]
        truth = clean.at[i, col]
        # Mantiene l'ordine esatto delle colonne del CSV (fondamentale per P4!)
        dirty_row = dirty.loc[i].drop(labels="index").to_dict()

        context_idx = get_context_indices(dirty, i, col, logical_to_actual, k_context)
        context_rows = dirty.loc[context_idx].drop(columns="index").to_dict("records")
        context_values = dirty.loc[context_idx, col].tolist()
        context_ids = dirty.loc[context_idx, "index"].tolist()

        with_ctx, error_with, raw_with = ask_llm(
            model, dirty_row, col, context_rows, temperature, model_seed, num_thread)
        if senza_contesto:
            without_ctx, error_without, raw_without = ask_llm(
                model, dirty_row, col, None, temperature, model_seed, num_thread)
        else:
            # Esperimento aggiuntivo: la condizione senza contesto è già nell'esperimento principale
            without_ctx, error_without, raw_without = None, "", ""

        if with_ctx is not None:
            repaired.at[i, col] = with_ctx

        ok_with = int(with_ctx == truth) if with_ctx is not None else 0
        ok_without = int(without_ctx == truth) if without_ctx is not None else 0
        if ok_with and not ok_without:
            esito = "Corretto solo con contesto"
        elif ok_with and ok_without:
            esito = "Corretto in entrambi i modi"
        elif not ok_with and ok_without:
            esito = "Corretto solo senza contesto"
        else:
            esito = "Non corretto"

        logs.append({
            "row_id": dirty.at[i, "index"],
            "column": col,
            "logical_column": actual_to_logical[col],
            "valore_sporco": original,
            "ground_truth": truth,
            "pred_con_contesto": with_ctx,
            "pred_senza_contesto": without_ctx,
            "context_row_ids": " | ".join(context_ids),
            "context_target_values": " | ".join(context_values),
            "context_has_answer": int(truth in context_values),
            "exact_con_contesto": ok_with,
            "exact_senza_contesto": ok_without,
            "normalized_con_contesto": int(norm(with_ctx) == norm(truth)) if with_ctx is not None else 0,
            "normalized_senza_contesto": int(norm(without_ctx) == norm(truth)) if without_ctx is not None else 0,
            "esito": esito,
            "errore_modello_con": error_with,
            "errore_modello_senza": error_without,
            "risposta_grezza_con": raw_with,
            "risposta_grezza_senza": raw_without,
        })

        if len(logs) % 5 == 0:
            pd.DataFrame(logs, columns=LOG_COLUMNS).to_csv(output_log, index=False)
            repaired.to_csv(output_repaired, index=False)

    results = pd.DataFrame(logs, columns=LOG_COLUMNS)
    results.to_csv(output_log, index=False)
    repaired.to_csv(output_repaired, index=False)
    metadata["fine"] = datetime.now().isoformat(timespec="seconds")
    metadata["errori_modello"] = int(
        (results["errore_modello_con"].ne("") | results["errore_modello_senza"].ne("")).sum()
    )
    output_log.with_suffix(".json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n================== RISULTATI FINALI ==================")
    print(f"Celle testate: {len(results)}")
    if len(results):
        for name, col_m in [
            ("Accuracy ESATTA con contesto", "exact_con_contesto"),
            ("Accuracy ESATTA senza contesto", "exact_senza_contesto"),
            ("Accuracy normalizzata con contesto", "normalized_con_contesto"),
            ("Accuracy normalizzata senza contesto", "normalized_senza_contesto"),
            ("Risposta presente nel contesto", "context_has_answer"),
        ]:
            print(f"{name}: {results[col_m].mean():.2%}")
        print("\nAccuracy esatta per colonna logica:")
        print((results.groupby("logical_column")[
            ["exact_con_contesto", "exact_senza_contesto", "context_has_answer"]
        ].mean() * 100).round(2).to_string())
        print("\nEsiti:")
        print(results["esito"].value_counts().to_string())
    print(f"\nLog: {output_log}")
    print(f"CSV riparato: {output_repaired}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Riparazione Hospital dirty/clean con LLM locale (Ollama)")
    parser.add_argument("--dry-run", action="store_true", help="Stampa differenze senza usare Ollama")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL,
                        help=f"Modello Ollama da usare (default: {DEFAULT_MODEL}; es. mistral:latest)")
    parser.add_argument("--max-rows", type=int, default=MAX_ROWS,
                        help="Numero di righe CON errori da testare (0=tutte)")
    parser.add_argument("--prefix", type=str, default="", choices=PREFIXES,
                        help="Prefisso dei file CSV in db/ ('' = originale, poi 'p1_', 'p2_', 'p3it_', 'p4_')")
    parser.add_argument("--include-non-fd", action="store_true",
                        help="Include anche score e sample (colonne prive di FD)")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE,
                        help="Temperatura del modello (principale: 0; analisi aggiuntive: 0.3 e 0.8)")
    parser.add_argument("--rep", type=int, default=1,
                        help="Numero della ripetizione (1, 2, 3): finisce nel nome del file e nel seme")
    parser.add_argument("--num-thread", type=int, default=NUM_THREADS,
                        help=f"Thread CPU usati da Ollama (default {NUM_THREADS})")
    parser.add_argument("--righe-contesto", "--k-context", dest="k_context", type=righe_contesto,
                        default=K_CONTEXT_ROWS, metavar="N",
                        help=f"Righe di contesto per cella: da {K_CONTEXT_MIN} a {K_CONTEXT_MAX} "
                             f"(default {K_CONTEXT_ROWS} = esperimento principale)")
    parser.add_argument("--solo-con-contesto", action="store_true",
                        help="Non ripete la condizione senza contesto (già presente nell'esperimento principale)")
    parser.add_argument("--no-resume", action="store_true",
                        help="Ricomincia da capo anche se esiste già un log parziale")
    args = parser.parse_args()
    if args.max_rows < 0:
        parser.error("--max-rows deve essere >= 0")
    if args.rep < 1:
        parser.error("--rep deve essere >= 1")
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
        senza_contesto=not args.solo_con_contesto,
    )