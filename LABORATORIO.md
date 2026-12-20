# Laboratorio: come lanciare gli esperimenti

Tutti i comandi vanno dati nel terminale (PowerShell su Windows, Terminale su Mac), **dalla cartella `code`**.

## 0. Preparazione (una volta sola)

1. Installa **Python 3.10+**: <https://www.python.org/downloads/> (su Windows spunta «Add python.exe to PATH»).
2. Installa **Ollama**: <https://ollama.com/download> e aprilo una volta.
3. Entra nella cartella del repository (trucco: scrivi `cd ` e trascina la cartella nel terminale):

   ```
   cd C:\Users\TUONOME\Documents\code
   ```

4. Scarica le ultime modifiche: `git pull`

## 1. Prova veloce (pochi minuti)

```
python lab.py --quick
```

Installa le librerie mancanti, scarica `llama3.1:8b` e `mistral:latest` se servono (circa 5 GB la prima volta),
controlla i dataset (deve stampare `{'P1': 'OK', 'P2': 'OK', 'P3': 'OK', 'P4': 'OK'}` e 455 celle)
e stima i tempi.

Se compare `ERROR`, copia il messaggio e chiedi aiuto.

## 2. Esperimento completo (molte ore)

```
python lab.py
```

5 versioni del dataset × 455 celle × con/senza contesto × 3 ripetizioni × 2 modelli: circa 27.300 richieste,
poi l'analisi.

- Lancialo la sera e disattiva la sospensione automatica
  (Windows: Impostazioni → Sistema → Alimentazione; Mac: Impostazioni di Sistema → Batteria / Blocco schermo).
- **Se si interrompe**, rilancia lo stesso comando: riparte dalle celle mancanti.

## 3. Risultati

Per ogni modello: accuratezza per ripetizione, delta di degrado di P1–P4 con IC al 95%
(su tutte le 455 celle e sulle 422 riparabili), prevalenza del prior in P2.

- Numeri: `results/bootstrap_analysis.csv`
- Dettaglio per cella: `results/<modello>/t<temperatura>/<versione>_rep<r>_log.csv`
- Solo l'analisi, senza rilanciare il modello: `python lab.py --analysis-only`

**Da mandare:** la cartella `results` compressa (zip).

## 4. Dopo, se c'è tempo

Temperatura 0,3 e 0,8:

```
python lab.py --temperatures
```

Modello più grande sul computer da 192 GB (`--num-thread` = numero di core):

```
python lab.py --models llama3.1:70b --num-thread 16
```

## 5. Numero di righe di contesto

L'esperimento principale dà al modello **3** righe simili. Con `--context-rows` si sceglie da **0** a **5**:

```
python lab.py --context-rows 1     # una riga (esperimento della tesi; scorciatoia: --k1)
python lab.py --context-rows 0     # nessuna riga
```

- Con un valore diverso da 3 gira solo la condizione con contesto (circa 6.800 richieste per modello).
- I risultati vanno in una cartella a parte (es. `results/<modello>/t0.0_k1/`) e non toccano quelli principali.
- L'analisi confronta 3 righe con il valore scelto, sulle stesse celle.

## Problemi frequenti

| Messaggio | Cosa fare |
|---|---|
| `python` non è riconosciuto | Su Windows prova `py lab.py --quick`; altrimenti reinstalla Python con «Add to PATH». |
| `Ollama not found` | Installalo da <https://ollama.com/download> e riapri il terminale. |
| `Ollama is not responding` | Apri l'app Ollama (o lancia `ollama serve` in un altro terminale). |
| `git pull`: «Your local changes would be overwritten» | Non forzare niente: copia il messaggio e chiedi aiuto. |
