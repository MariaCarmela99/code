"""Analisi dei risultati con il bootstrap appaiato sulle celle.

Il bootstrap NON interroga di nuovo l'LLM e NON tocca le righe di contesto: lavora soltanto
sugli esiti già salvati da test_hospitals.py (una riga per cella: corretta sì/no).

Procedura (come indicato dalla relatrice):
  1. per ogni cella errata si ha l'esito sull'originale e sulla versione perturbata;
  2. si estraggono a caso, con reinserimento, tanti identificativi di cella quante sono le celle
     (la stessa cella può uscire più volte, altre possono non comparire);
  3. sullo stesso campione di identificativi si calcolano il tasso di risposte corrette
     sull'originale e sul perturbato, e la loro differenza (confronto appaiato);
  4. si ripete 10.000 volte; i percentili 2,5 e 97,5 delle differenze sono l'intervallo al 95%.

Identificativo di cella: (row_id, logical_column). Si usa la colonna logica perché in P4 i nomi
delle colonne cambiano (col_01, ...), mentre la cella è la stessa.

Calcola anche: celle escluse per risposta non valida, controllo preliminare sul tasso
dell'originale, effetto del contesto (con contesto - senza contesto) con il suo intervallo.
Se c'è anche l'esperimento aggiuntivo con una sola riga di contesto (cartelle t0.0_k1), lo analizza
allo stesso modo e lo confronta con quello principale (3 righe) sulle stesse celle.

Uso:
    python analisi_bootstrap.py                                # tutti i modelli e temperature trovati
    python analisi_bootstrap.py --model llama3.1:8b --temperature 0
    python analisi_bootstrap.py --metrica exact_senza_contesto
    python analisi_bootstrap.py --simula-potenza               # sezione 5.3 del progetto

Output: tabelle a schermo e risultati/analisi_bootstrap.csv
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RISULTATI = HERE / "risultati"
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

# Dipendenze funzionali del protocollo (Sezione 3.5.1 della tesi), per la riparabilità (3.9)
FDS = (
    [(("provider_number",), y) for y in ["name", "address_1", "city", "state", "zip", "county",
                                          "phone", "type", "owner", "emergency_service"]]
    + [(("phone",), "provider_number"), (("phone",), "zip")]
    + [(("zip",), y) for y in ["city", "state", "county"]]
    + [(("city",), y) for y in ["state", "county"]]
    + [(("measure_code",), "measure_name"), (("measure_code",), "condition")]
    + [(("state", "measure_code"), "state_average")]
)

K_PRINCIPALE = 3   # righe di contesto dell'esperimento principale
VERSIONI_PERTURBATE = ["p1", "p2", "p3it", "p4"]   # p3it = P3


# ------------------------------------------------------------------ bootstrap
def bootstrap_appaiato(orig: np.ndarray, pert: np.ndarray, B: int, rng: np.random.Generator):
    """orig[k], pert[k] = esito (0/1, o media sulle ripetizioni) della STESSA cella k."""
    n = len(orig)
    diffs = np.empty(B)
    for b in range(B):
        campione = rng.integers(0, n, size=n)          # identificativi estratti con reinserimento
        diffs[b] = orig[campione].mean() - pert[campione].mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return lo, hi


def bootstrap_tasso(x: np.ndarray, B: int, rng: np.random.Generator):
    """Intervallo bootstrap al 95% per un tasso su una sola condizione."""
    n = len(x)
    stime = np.array([x[rng.integers(0, n, size=n)].mean() for _ in range(B)])
    return tuple(np.percentile(stime, [2.5, 97.5]))


# ------------------------------------------------------------------ caricamento
def trova_configurazioni(model_filtro: str | None, temp_filtro: float | None):
    """Restituisce {(cartella_modello, temperatura, k): cartella} con i log presenti.
    k = righe di contesto: t0.0 è l'esperimento principale (k = 3), t0.0_k1 quello con una riga."""
    conf = {}
    if not RISULTATI.is_dir():
        return conf
    for mdir in sorted(p for p in RISULTATI.iterdir() if p.is_dir()):
        if model_filtro and mdir.name != re.sub(r"[^A-Za-z0-9.]+", "-", model_filtro).strip("-"):
            continue
        for tdir in sorted(p for p in mdir.iterdir() if p.is_dir()):
            mt = re.fullmatch(r"t([0-9.]+)(?:_k(\d+))?", tdir.name)
            if not mt:
                continue
            t, k = float(mt.group(1)), int(mt.group(2) or K_PRINCIPALE)
            if temp_filtro is not None and abs(t - temp_filtro) > 1e-9:
                continue
            conf[(mdir.name, t, k)] = tdir
    return conf


def carica_versione(tdir: Path, versione: str, metrica: str) -> pd.DataFrame | None:
    """Tabella celle x ripetizioni con l'esito; None se non ci sono log."""
    files = sorted(tdir.glob(f"{versione}_rep*_log.csv"))
    if not files:
        return None
    colonne = {}
    for f in files:
        rep = int(re.search(r"_rep(\d+)_log", f.name).group(1))
        df = pd.read_csv(f, dtype=str, keep_default_na=False)
        df = df[df["errore_modello_con"].eq("") & df["errore_modello_senza"].eq("")]
        s = df.set_index(["row_id", "logical_column"])[metrica].astype(int)
        colonne[f"rep{rep}"] = s
    return pd.DataFrame(colonne)


def conta_non_valide(tdir: Path, versione: str) -> int:
    """Celle senza risposta valida (in almeno una condizione), sommate sulle ripetizioni."""
    n = 0
    for f in sorted(tdir.glob(f"{versione}_rep*_log.csv")):
        df = pd.read_csv(f, dtype=str, keep_default_na=False)
        n += int((df["errore_modello_con"].ne("") | df["errore_modello_senza"].ne("")).sum())
    return n


def carica_predizioni(tdir: Path, versione: str, colonna_pred: str) -> pd.DataFrame | None:
    files = sorted(tdir.glob(f"{versione}_rep*_log.csv"))
    if not files:
        return None
    out = {}
    for f in files:
        rep = int(re.search(r"_rep(\d+)_log", f.name).group(1))
        df = pd.read_csv(f, dtype=str, keep_default_na=False)
        out[f"rep{rep}"] = df.set_index(["row_id", "logical_column"])[colonna_pred]
    return pd.DataFrame(out)


def leggi_hospital(prefix: str):
    dirty = pd.read_csv(HERE / "db" / f"{prefix}dirty.csv", dtype=str, keep_default_na=False)
    clean = pd.read_csv(HERE / "db" / f"{prefix}clean.csv", dtype=str, keep_default_na=False)
    clean = clean.rename(columns=CLEAN_TO_DIRTY)
    dirty = dirty.apply(lambda s: s.str.strip()).set_index("index")
    clean = clean.apply(lambda s: s.str.strip()).set_index("index").loc[dirty.index]
    return dirty, clean


def celle_riparabili() -> set[tuple[str, str]]:
    """Insieme R della (3.9), calcolato sul dataset originale."""
    dirty, clean = leggi_hospital("")
    E = dirty.ne(clean)
    R = set()
    for i in dirty.index:
        for (X, A) in FDS:
            if not E.at[i, A] or any(E.at[i, q] for q in X):
                continue
            key = tuple(dirty.loc[i, list(X)])
            stessi = (dirty[list(X)] == pd.Series(key, index=list(X))).all(axis=1)
            stessi.loc[i] = False
            if (stessi & ~E[A]).any():
                R.add((i, A))
    return R


# ------------------------------------------------------------------ analisi
def esiti_per_bootstrap(tab: pd.DataFrame, aggregazione: str) -> pd.Series:
    if aggregazione == "media":
        return tab.mean(axis=1)                 # media sulle ripetizioni: 0, 1/3, 2/3, 1
    return tab[aggregazione]                    # una ripetizione specifica, es. rep1


def analizza(model_dir: str, temp: float, tdir: Path, metrica: str, aggregazione: str,
             B: int, R: set, k: int = 3) -> list[dict]:
    if k != K_PRINCIPALE and "senza" in metrica:
        print(f"\n=== {model_dir} | temperatura {temp} | k={k}: condizione senza contesto non eseguita "
              f"(è nell'esperimento principale) ===")
        return []
    rng = np.random.default_rng(SEED_BOOTSTRAP)
    orig = carica_versione(tdir, "orig", metrica)
    if orig is None:
        print(f"  (manca l'originale in {tdir})")
        return []
    righe = []

    print(f"\n=== {model_dir} | temperatura {temp} | righe di contesto k={k} | metrica {metrica} | "
          f"aggregazione {aggregazione} ===")
    # Variabilità tra ripetizioni (sezione 5.4 del progetto)
    print("Tasso per ripetizione:")
    for v in ["orig"] + VERSIONI_PERTURBATE:
        tab = orig if v == "orig" else carica_versione(tdir, v, metrica)
        if tab is None:
            continue
        tassi = tab.mean(axis=0)
        print(f"  {v:6s} " + "  ".join(f"{c}={tassi[c]:.3f}" for c in tab.columns)
              + f"   (escursione {tassi.max() - tassi.min():.3f})")

    # Risposte non valide: escluse dal confronto, il numero va riportato (Sezione 4.5 della tesi)
    print("Celle escluse per risposta non valida (somma sulle ripetizioni): " + ", ".join(
        f"{v}={conta_non_valide(tdir, v)}" for v in ["orig"] + VERSIONI_PERTURBATE))

    # Controllo preliminare (sezione 5.3 del progetto): il tasso sull'originale non deve essere basso
    tasso_orig = esiti_per_bootstrap(orig, aggregazione).mean()
    print(f"Controllo preliminare: tasso sull'originale = {tasso_orig:.3f}"
          + ("   ATTENZIONE: tasso basso, poco spazio per osservare un degrado" if tasso_orig < 0.5 else ""))

    print("\nDelta di degrado = tasso(originale) - tasso(perturbato), IC bootstrap appaiato al 95%:")
    for v in VERSIONI_PERTURBATE:
        pert = carica_versione(tdir, v, metrica)
        if pert is None:
            continue
        for insieme, filtro in [("tutte (Acc_tot)", None), ("riparabili (Acc_rip)", R)]:
            comuni = orig.index.intersection(pert.index)
            if filtro is not None:
                comuni = comuni[[k in filtro for k in comuni]]
            o = esiti_per_bootstrap(orig.loc[comuni], aggregazione).to_numpy(float)
            p = esiti_per_bootstrap(pert.loc[comuni], aggregazione).to_numpy(float)
            delta = o.mean() - p.mean()
            lo, hi = bootstrap_appaiato(o, p, B, rng)
            esclude = not (lo <= 0 <= hi)
            escursione = max(orig.loc[comuni].mean().max() - orig.loc[comuni].mean().min(),
                             pert.loc[comuni].mean().max() - pert.loc[comuni].mean().min())
            print(f"  {v:6s} {insieme:22s} n={len(comuni):3d}  orig={o.mean():.3f}  pert={p.mean():.3f}  "
                  f"delta={delta:+.3f}  IC95=[{lo:+.3f}, {hi:+.3f}]  "
                  f"{'esclude lo 0' if esclude else 'contiene lo 0'}"
                  + ("" if escursione < abs(delta) else "  ATTENZIONE: variabilità tra ripetizioni >= |delta|"))
            righe.append({
                "modello": model_dir, "temperatura": temp, "metrica": metrica,
                "aggregazione": aggregazione, "versione": v, "insieme": insieme, "n_celle": len(comuni),
                "tasso_originale": o.mean(), "tasso_perturbato": p.mean(), "delta": delta,
                "ic95_basso": lo, "ic95_alto": hi, "esclude_zero": esclude,
                "escursione_ripetizioni": escursione, "B": B,
            })

    # Effetto del contesto (formula 4.5 della tesi): Gamma = tasso(con contesto) - tasso(senza contesto)
    famiglia = "normalized" if metrica.startswith("normalized") else "exact"
    if k != K_PRINCIPALE:
        print("\n(Effetto del contesto: calcolato solo nell'esperimento principale, dove c'è anche la "
              "condizione senza contesto.)")
    else:
        print(f"\nEffetto del contesto ({famiglia}): Gamma = tasso(con) - tasso(senza), IC bootstrap appaiato al 95%:")
    for v in (["orig"] + VERSIONI_PERTURBATE) if k == K_PRINCIPALE else []:
        con = carica_versione(tdir, v, f"{famiglia}_con_contesto")
        senza = carica_versione(tdir, v, f"{famiglia}_senza_contesto")
        if con is None or senza is None:
            continue
        a = esiti_per_bootstrap(con, aggregazione).to_numpy(float)
        b = esiti_per_bootstrap(senza, aggregazione).to_numpy(float)
        gamma = a.mean() - b.mean()
        lo, hi = bootstrap_appaiato(a, b, B, rng)
        print(f"  {v:6s} n={len(a):3d}  con={a.mean():.3f}  senza={b.mean():.3f}  Gamma={gamma:+.3f}  "
              f"IC95=[{lo:+.3f}, {hi:+.3f}]")
        righe.append({
            "modello": model_dir, "temperatura": temp, "metrica": f"effetto_contesto_{famiglia}",
            "aggregazione": aggregazione, "versione": v, "insieme": "tutte (Acc_tot)", "n_celle": len(a),
            "tasso_originale": a.mean(), "tasso_perturbato": b.mean(), "delta": gamma,
            "ic95_basso": lo, "ic95_alto": hi, "esclude_zero": not (lo <= 0 <= hi), "B": B,
        })

    # Tasso di prevalenza del prior sotto P2 (sezione 5.1 del progetto, Proprietà 3.2 della tesi):
    # frazione di celle in cui il modello restituisce il valore originale (vero nel mondo reale)
    # invece di quello coerente con la tabella perturbata. Solo celle in conflitto (orig != p2).
    colonna_pred = "pred_con_contesto" if "con" in metrica else "pred_senza_contesto"
    pred = carica_predizioni(tdir, "p2", colonna_pred)
    if pred is not None:
        _, clean_orig = leggi_hospital("")
        _, clean_p2 = leggi_hospital("p2_")
        v_mem = pd.Series({k: clean_orig.at[k[0], k[1]] for k in pred.index})
        v_tab = pd.Series({k: clean_p2.at[k[0], k[1]] for k in pred.index})
        conflitto = v_mem.ne(v_tab)
        pr = pred.loc[conflitto]
        prior = pr.eq(v_mem[conflitto], axis=0).astype(int)
        x = prior.mean(axis=1).to_numpy(float) if aggregazione == "media" else prior[aggregazione].to_numpy(float)
        lo, hi = bootstrap_tasso(x, B, rng)
        print(f"\nPrevalenza del prior in P2 ({colonna_pred}): {x.mean():.3f}  IC95=[{lo:.3f}, {hi:.3f}]  "
              f"su {len(x)} celle in conflitto")
        righe.append({
            "modello": model_dir, "temperatura": temp, "metrica": f"prevalenza_prior_{colonna_pred}",
            "aggregazione": aggregazione, "versione": "p2", "insieme": "celle in conflitto",
            "n_celle": len(x), "tasso_perturbato": x.mean(), "ic95_basso": lo, "ic95_alto": hi, "B": B,
        })
    return righe


def confronta_k(model_dir: str, temp: float, tdir_a: Path, ka: int, tdir_b: Path, kb: int,
                metrica: str, aggregazione: str, B: int) -> list[dict]:
    """Stesse celle, stessa versione: tasso con ka righe di contesto - tasso con kb righe."""
    rng = np.random.default_rng(SEED_BOOTSTRAP)
    righe = []
    print(f"\n=== {model_dir} | temperatura {temp} | confronto righe di contesto: k={ka} contro k={kb} "
          f"({metrica}) ===")
    print(f"Differenza = tasso(k={ka}) - tasso(k={kb}), IC bootstrap appaiato al 95%:")
    for v in ["orig"] + VERSIONI_PERTURBATE:
        a_tab, b_tab = carica_versione(tdir_a, v, metrica), carica_versione(tdir_b, v, metrica)
        if a_tab is None or b_tab is None:
            continue
        comuni = a_tab.index.intersection(b_tab.index)
        a = esiti_per_bootstrap(a_tab.loc[comuni], aggregazione).to_numpy(float)
        b = esiti_per_bootstrap(b_tab.loc[comuni], aggregazione).to_numpy(float)
        diff = a.mean() - b.mean()
        lo, hi = bootstrap_appaiato(a, b, B, rng)
        print(f"  {v:6s} n={len(comuni):3d}  k={ka}: {a.mean():.3f}  k={kb}: {b.mean():.3f}  "
              f"differenza={diff:+.3f}  IC95=[{lo:+.3f}, {hi:+.3f}]  {'esclude lo 0' if not (lo <= 0 <= hi) else 'contiene lo 0'}")
        righe.append({
            "modello": model_dir, "temperatura": temp, "metrica": f"confronto_k{ka}_k{kb}_{metrica}",
            "aggregazione": aggregazione, "versione": v, "insieme": "tutte (Acc_tot)", "n_celle": len(comuni),
            "tasso_originale": a.mean(), "tasso_perturbato": b.mean(), "delta": diff,
            "ic95_basso": lo, "ic95_alto": hi, "esclude_zero": not (lo <= 0 <= hi), "B": B, "k": f"{ka} vs {kb}",
        })
    return righe


# ------------------------------------------------------------------ potenza (sezione 5.3)
def simula_potenza(B: int, prove: int = 200, p_orig: float = 0.80, p_pert: float = 0.70):
    rng = np.random.default_rng(SEED_BOOTSTRAP)
    print(f"Probabilità di rilevare un calo da {p_orig:.2f} a {p_pert:.2f} "
          f"({prove} prove per n, B={B} ricampionamenti):")
    for n in (100, 200, 400, 455, 800):
        rilevati = 0
        for _ in range(prove):
            o = (rng.random(n) < p_orig).astype(float)
            p = (rng.random(n) < p_pert).astype(float)
            idx = rng.integers(0, n, size=(B, n))   # vettorizzato: stesse righe nelle due condizioni
            d = o[idx].mean(axis=1) - p[idx].mean(axis=1)
            lo, hi = np.percentile(d, [2.5, 97.5])
            rilevati += not (lo <= 0 <= hi)
        print(f"  n={n:4d}  potenza={rilevati / prove:.2f}")
    print("Si sceglie il più piccolo n con potenza > 0,8. Hospital ha 455 celle da riparare.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Bootstrap appaiato sugli esiti salvati")
    ap.add_argument("--model", default=None, help="Filtra un modello (es. llama3.1:8b)")
    ap.add_argument("--temperature", type=float, default=None, help="Filtra una temperatura")
    ap.add_argument("--metrica", default="exact_con_contesto",
                    choices=["exact_con_contesto", "exact_senza_contesto",
                             "normalized_con_contesto", "normalized_senza_contesto"])
    ap.add_argument("--aggregazione", default="media",
                    help="media (media delle ripetizioni per cella) oppure rep1, rep2, rep3")
    ap.add_argument("-B", type=int, default=B_DEFAULT, help="Numero di ricampionamenti (10000)")
    ap.add_argument("--simula-potenza", action="store_true")
    args = ap.parse_args()

    if args.simula_potenza:
        simula_potenza(args.B)
        return

    conf = trova_configurazioni(args.model, args.temperature)
    if not conf:
        print(f"Nessun log trovato in {RISULTATI}. Lanciare prima esegui_esperimenti.py.")
        return
    R = celle_riparabili()
    print(f"Celle riparabili secondo la (3.9): {len(R)}")
    righe = []
    ordine = lambda item: (item[0][0], item[0][1], item[0][2] != K_PRINCIPALE, item[0][2])
    for (m, t, k), tdir in sorted(conf.items(), key=ordine):
        nuove = analizza(m, t, tdir, args.metrica, args.aggregazione, args.B, R, k)
        for r in nuove:
            r["k"] = k
        righe += nuove
    # Esperimento aggiuntivo: confronto tra 3 righe di contesto e un numero diverso (es. 1)
    if "con" in args.metrica:
        for (m, t, k), tdir in sorted(conf.items()):
            if k != K_PRINCIPALE and (m, t, K_PRINCIPALE) in conf:
                righe += confronta_k(m, t, conf[(m, t, K_PRINCIPALE)], K_PRINCIPALE, tdir, k,
                                     args.metrica, args.aggregazione, args.B)
    if righe:
        out = RISULTATI / "analisi_bootstrap.csv"
        pd.DataFrame(righe).to_csv(out, index=False)
        print(f"\nSalvato: {out}")


if __name__ == "__main__":
    main()
