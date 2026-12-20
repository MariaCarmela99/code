# Tesi di Maria Carmela Scibilia

Generazione e verifica dei dataset perturbati del benchmark Hospital, baseline deterministica,
esperimenti di riparazione delle celle con un LLM locale (Ollama) e analisi con il bootstrap appaiato.

Modelli usati finora: **Llama 3.1 8B** (`llama3.1:8b`) e **Mistral 7B** (`mistral:latest`).

## Struttura

| Percorso | Contenuto |
|---|---|
| `db/clean.csv`, `db/dirty.csv` | dataset Hospital originale (pulito e sporco) |
| `db/p1_*`, `db/p2_*`, `db/p3it_*`, `db/p4_*` | dataset perturbati (pulito e sporco); `p3it_` è P3 |
| `baseline/p1_gen.py` … `baseline/p4_gen.py` | generatori delle perturbazioni |
| `baseline/p3it_gen.py` | generatore di P3 (trapianto nel dominio italiano) |
| `baseline/check_perturbazioni.py` | controllo indipendente delle proprietà di P1–P4 |
| `baseline/baseline.py` | baseline deterministica e controllo di invarianza |
| `test_hospitals.py` | esperimento con l'LLM: una versione, una temperatura, una ripetizione |
| `esegui_esperimenti.py` | lancia in blocco tutte le versioni e le ripetizioni |
| `analisi_bootstrap.py` | bootstrap appaiato sugli esiti salvati, prevalenza del prior in P2, simulazione di potenza |
| `laboratorio.py` | tutto con un comando: controlli, scaricamento dei modelli, esperimenti e analisi |
| `LABORATORIO.md` | guida passo per passo al laboratorio |
| `risultati/` | creata dagli esperimenti: un log per modello / temperatura / versione / ripetizione |

## Le perturbazioni

| | Cosa fa | Distanza di edit preservata |
|---|---|---|
| P1 | valori sostituiti da stringhe sintetiche della stessa forma; errori trasferiti con le operazioni di edit | 509 / 509 |
| P2 | valori reali permutati tra entità (derangement ciclico) | 509 / 509 |
| P3 | trapianto nel dominio italiano (file `p3it_*`): al → Italia settentrionale, ak → Italia centrale; una provincia diversa per ogni contea | 509 / 509 |
| P4 | colonne rinominate col_01 … col_19 e permutate (seme 42) | 509 / 509 |

In tutte le versioni la maschera degli errori è identica all'originale (509 celle) e le dipendenze
funzionali sono preservate. In P3 tutte le mappe, contea compresa, sono biiettive.

## Protocollo sperimentale

- **Celle valutate**: tutte le 455 celle errate negli attributi governati da dipendenze funzionali
  (`--max-rows 0`, il valore predefinito). Le stesse celle in tutte le versioni: il confronto è appaiato.
- **Contesto**: per ogni cella si forniscono al modello k = 3 righe simili, scelte solo dall'istanza sporca.
  Ogni cella viene interrogata due volte, con e senza contesto.
- **Temperatura**: configurazione principale 0, con **tre ripetizioni** (`--rep 1`, `2`, `3`).
  Analisi aggiuntive a 0.3 e 0.8 per vedere quanto cambiano accuratezza e stabilità.
- **Seme del modello**: 42 + numero di ripetizione (conta solo con temperatura > 0).
- **Formato di output**: sempre lo stesso schema JSON `{"repaired_value": "..."}` in tutte le condizioni,
  così il modello restituisce solo il valore predetto. Nel log è salvata anche la risposta grezza.
- **Analisi**: bootstrap appaiato sulle celle (10.000 ricampionamenti, percentili 2,5 e 97,5), applicato
  agli esiti già salvati, senza interrogare di nuovo il modello.

## Istruzioni per riprodurre gli esperimenti

**In breve** (dettagli in [LABORATORIO.md](LABORATORIO.md)): installati Python e Ollama, dalla cartella del repository

```
python laboratorio.py --prova     # controlli e stima dei tempi
python laboratorio.py             # esperimento completo e analisi
```

Le sezioni seguenti descrivono gli stessi passaggi uno per uno.

### 1. Installare Python e Ollama

- Python 3.10 o successivo: <https://www.python.org/downloads/>
- Ollama: <https://ollama.com/download> (Windows, macOS, Linux). Dopo l'installazione Ollama resta attivo
  in background; si verifica con `ollama --version`.

### 2. Scaricare il codice e preparare l'ambiente

```
git clone https://github.com/MariaCarmela99/code
cd code
python -m venv .venv
```

Attivare l'ambiente (una volta per ogni finestra del terminale):

- Windows (PowerShell): `.venv\Scripts\Activate.ps1`
- macOS / Linux: `source .venv/bin/activate`

Poi:

```
pip install -r requirements.txt
```

### 3. Scaricare i modelli

```
ollama pull llama3.1:8b
ollama pull mistral:latest
```

Modelli più grandi, adatti a una macchina con 192 GB di RAM (dimensioni indicative della versione
quantizzata predefinita; verificare i tag su <https://ollama.com/library>):

| Modello | Tag Ollama | Download | Perché |
|---|---|---|---|
| Llama 3.1 70B | `llama3.1:70b` | circa 43 GB | stessa famiglia dell'8B: isola l'effetto della dimensione |
| Mistral Small 24B | `mistral-small:24b` | circa 15 GB | versione più grande della famiglia Mistral |
| Qwen 2.5 72B | `qwen2.5:72b` | circa 47 GB | terza famiglia di dimensione comparabile |

Confrontare l'8B con il 70B della stessa famiglia è il caso più informativo: la memorizzazione cresce
con la dimensione del modello (Carlini et al., 2023).

### 4. Controllare che tutto funzioni (pochi secondi)

```
python test_hospitals.py --dry-run
python baseline/check_perturbazioni.py
python baseline/baseline.py
```

### 5. Stimare i tempi prima del lancio completo

```
python esegui_esperimenti.py --model llama3.1:70b --max-rows 2 --reps 1
```

Lo script stampa i minuti per ciascuna versione. Un'esecuzione completa per una versione e una
ripetizione fa 455 × 2 = 910 chiamate al modello; la configurazione principale (5 versioni × 3 ripetizioni)
ne fa circa 13.650 per modello. Su sola CPU un modello da 70B può richiedere diversi secondi per chiamata.

### 6. Esperimento principale (temperatura 0, tre ripetizioni)

```
python esegui_esperimenti.py --model llama3.1:8b mistral:latest
python esegui_esperimenti.py --model llama3.1:70b --num-thread 16
```

`--num-thread` va adattato al numero di core fisici della macchina. Se l'esecuzione si interrompe,
rilanciando lo stesso comando si riparte dalle celle mancanti.

### 7. Analisi aggiuntiva sulla temperatura

```
python esegui_esperimenti.py --model llama3.1:8b --temperature 0.3 0.8
```

### 7b. Esperimenti aggiuntivi sul numero di righe di contesto

```
python esegui_esperimenti.py --model llama3.1:8b mistral:latest --righe-contesto 1
```

`--righe-contesto` accetta valori da 0 a 5 (default 3, l'esperimento principale). Con un valore diverso
da 3 si esegue solo la condizione con contesto e i risultati vanno in `risultati/<modello>/t0.0_k<N>/`;
l'analisi li confronta con l'esperimento principale sulle stesse celle.

### 8. Analisi statistica

```
python analisi_bootstrap.py
python analisi_bootstrap.py --metrica exact_senza_contesto
python analisi_bootstrap.py --simula-potenza
```

Per ogni modello e temperatura stampa il tasso di risposte corrette per ripetizione, il delta di degrado
di ogni perturbazione rispetto all'originale con l'intervallo bootstrap al 95% (su tutte le celle e sulle
422 riparabili) e, per P2, il tasso di prevalenza del prior. I numeri sono salvati in
`risultati/analisi_bootstrap.csv`.

### Dove finiscono i risultati

```
risultati/<modello>/t<temperatura>/<versione>_rep<r>_log.csv       una riga per cella
risultati/<modello>/t<temperatura>/<versione>_rep<r>_log.json      parametri dell'esecuzione
risultati/<modello>/t<temperatura>/<versione>_rep<r>_repaired.csv  dataset riparato
```

Per esempio `risultati/llama3.1-70b/t0.0/p2_rep3_log.csv`. Per rimandarmi i risultati basta comprimere
la cartella `risultati/`.

### Memoria

`test_hospitals.py` tiene il modello in memoria per trenta minuti dopo l'ultima chiamata;
`esegui_esperimenti.py` lo scarica (`ollama stop`) prima di passare al modello successivo.
Su una macchina con 16 GB conviene scaricare a mano il modello precedente: `ollama stop llama3.1:8b`.
