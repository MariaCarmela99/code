# Tesi di Maria Carmela Scibilia

Dataset perturbati del benchmark Hospital, baseline deterministica, riparazione delle celle con un LLM locale
(Ollama) e analisi con il bootstrap appaiato.

Modelli usati finora: **Llama 3.1 8B** (`llama3.1:8b`) e **Mistral 7B** (`mistral:latest`).

## Struttura

| Percorso | Contenuto |
|---|---|
| `databases/clean.csv`, `databases/dirty.csv` | Hospital originale |
| `databases/p1_*`, `databases/p2_*`, `databases/p3_*`, `databases/p4_*` | dataset perturbati |
| `baseline/p1_gen.py` … `baseline/p4_gen.py` | generatori delle perturbazioni |
| `baseline/check_perturbations.py` | controllo indipendente delle proprietà di P1–P4 |
| `baseline/baseline.py` | baseline deterministica e controllo di invarianza |
| `llm_repair.py` | esperimento con l'LLM: una versione, una temperatura, una ripetizione |
| `run_experiments.py` | tutte le versioni e le ripetizioni in blocco |
| `bootstrap_analysis.py` | bootstrap appaiato, prevalenza del prior in P2, simulazione di potenza |
| `lab.py` | tutto con un comando: controlli, modelli, esperimenti, analisi |
| `LABORATORIO.md` | guida passo per passo |
| `results/` | log per modello / temperatura / versione / ripetizione |

## Le perturbazioni

| | Cosa fa | Distanza di edit preservata |
|---|---|---|
| P1 | valori sostituiti da stringhe sintetiche della stessa forma; errori trasferiti con le operazioni di edit | 509 / 509 |
| P2 | valori reali permutati tra entità (derangement ciclico) | 509 / 509 |
| P3 | trapianto nel dominio italiano: al → Nord, ak → Centro; una provincia diversa per contea | 509 / 509 |
| P4 | colonne rinominate col_01 … col_19 e permutate (seme 42) | 509 / 509 |

In tutte le versioni la maschera degli errori è identica all'originale (509 celle) e le dipendenze
funzionali sono preservate. In P3 tutte le mappe, contea compresa, sono biiettive.

## Protocollo sperimentale

- **Celle**: le 455 celle errate negli attributi governati da dipendenze funzionali, le stesse in ogni
  versione (confronto appaiato).
- **Contesto**: k = 3 righe simili, scelte solo dall'istanza sporca; ogni cella è interrogata con e senza contesto.
- **Temperatura**: 0 con tre ripetizioni; analisi aggiuntive a 0,3 e 0,8.
- **Seme del modello**: 42 + numero di ripetizione (conta solo con temperatura > 0).
- **Output**: sempre lo schema JSON `{"repaired_value": "..."}`; nel log c'è anche la risposta grezza.
- **Analisi**: bootstrap appaiato sulle celle (10.000 ricampionamenti, percentili 2,5 e 97,5) sugli esiti salvati.

## Riprodurre gli esperimenti

In breve (dettagli in [LABORATORIO.md](LABORATORIO.md)):

```
python lab.py --quick     # controlli e stima dei tempi
python lab.py             # esperimento completo e analisi
```

Passo per passo:

```
git clone https://github.com/MariaCarmela99/code
cd code
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows; su macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
ollama pull llama3.1:8b
ollama pull mistral:latest
```

Controlli (pochi secondi):

```
python llm_repair.py --dry-run
python baseline/check_perturbations.py
python baseline/baseline.py
```

Esperimenti e analisi:

```
python run_experiments.py --model llama3.1:70b --max-rows 2 --reps 1         # stima dei tempi
python run_experiments.py --model llama3.1:8b mistral:latest                 # principale: T=0, 3 ripetizioni
python run_experiments.py --model llama3.1:70b --num-thread 16               # thread = core fisici
python run_experiments.py --model llama3.1:8b --temperature 0.3 0.8          # temperatura
python run_experiments.py --model llama3.1:8b mistral:latest --context-rows 1
python bootstrap_analysis.py
python bootstrap_analysis.py --metric exact_without_context
python bootstrap_analysis.py --simulate-power
```

- Una versione con una ripetizione fa 455 × 2 = 910 chiamate; la configurazione principale circa 13.650
  per modello. Su sola CPU un 70B può impiegare diversi secondi per chiamata.
- Se un'esecuzione si interrompe, lo stesso comando riparte dalle celle mancanti.
- `--context-rows` va da 0 a 5 (default 3). Con un valore diverso gira solo la condizione con contesto, i
  risultati vanno in `results/<modello>/t0.0_k<N>/` e l'analisi li confronta con il principale.
- L'analisi stampa, per modello e temperatura, l'accuratezza per ripetizione, il delta di degrado con IC al 95%
  (su tutte le celle e sulle 422 riparabili) e la prevalenza del prior in P2; salva tutto in
  `results/bootstrap_analysis.csv`.

### Modelli più grandi (macchina da 192 GB)

Dimensioni indicative; verificare i tag su <https://ollama.com/library>.

| Modello | Tag Ollama | Download | Perché |
|---|---|---|---|
| Llama 3.1 70B | `llama3.1:70b` | circa 43 GB | stessa famiglia dell'8B: isola l'effetto della dimensione |
| Mistral Small 24B | `mistral-small:24b` | circa 15 GB | versione più grande della famiglia Mistral |
| Qwen 2.5 72B | `qwen2.5:72b` | circa 47 GB | terza famiglia di dimensione comparabile |

Il confronto 8B–70B della stessa famiglia è il più informativo: la memorizzazione cresce con la dimensione
(Carlini et al., 2023).

### Dove finiscono i risultati

```
results/<modello>/t<temperatura>/<versione>_rep<r>_log.csv       una riga per cella
results/<modello>/t<temperatura>/<versione>_rep<r>_log.json      parametri dell'esecuzione
results/<modello>/t<temperatura>/<versione>_rep<r>_repaired.csv  dataset riparato
```

Per esempio `results/llama3.1-70b/t0.0/p2_rep3_log.csv`. Per rimandarli basta comprimere `results/`.

### Memoria

`llm_repair.py` tiene il modello in memoria per 30 minuti dopo l'ultima chiamata; `run_experiments.py`
lo scarica (`ollama stop`) prima di passare al successivo. Con 16 GB conviene scaricare a mano il precedente:
`ollama stop llama3.1:8b`.
