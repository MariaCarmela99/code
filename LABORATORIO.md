# Laboratorio: come lanciare gli esperimenti

Guida passo per passo per far girare gli esperimenti con l'LLM e ottenere i risultati per la tesi.
Tutti i comandi vanno scritti nel terminale (PowerShell su Windows, Terminale su Mac),
**dentro la cartella `code` del repository**.

## 0. Una volta sola: preparazione

1. Installa **Python 3.10 o successivo**: <https://www.python.org/downloads/>
   (su Windows spunta «Add python.exe to PATH» durante l'installazione).
2. Installa **Ollama**: <https://ollama.com/download>, poi aprilo almeno una volta.
3. Apri il terminale ed entra nella cartella del repository, per esempio:

   ```
   cd C:\Users\TUONOME\Documents\code
   ```

   Suggerimento: scrivi `cd ` (con lo spazio) e trascina la cartella nella finestra del terminale.
4. Scarica le ultime modifiche da GitHub:

   ```
   git pull
   ```

## 1. Prova veloce (pochi minuti)

```
python laboratorio.py --prova
```

Lo script, da solo:

- installa le librerie Python che mancano;
- controlla che Ollama sia attivo e scarica i modelli `llama3.1:8b` e `mistral:latest` se mancano
  (la prima volta richiede qualche minuto: circa 5 GB);
- controlla i dataset: deve stampare `{'P1': 'OK', 'P2': 'OK', 'P3': 'OK', 'P4': 'OK'}` e 455 celle;
- fa una piccola prova con il modello e dice quanti minuti ha impiegato.

Se compare `ERRORE`, copia il messaggio e chiedi aiuto prima di andare avanti.

## 2. Esperimento completo (molte ore)

```
python laboratorio.py
```

Fa l'esperimento principale (5 versioni del dataset, 455 celle, con e senza contesto,
temperatura 0, 3 ripetizioni, due modelli: circa 27.300 richieste) e alla fine l'analisi.

- Conviene lanciarlo la sera e lasciarlo andare di notte.
- Disattiva la sospensione automatica del computer mentre gira
  (Windows: Impostazioni → Sistema → Alimentazione; Mac: Impostazioni di Sistema → Batteria / Blocco schermo).
- **Se si interrompe** (il PC si spegne, chiudi il terminale…), rilancia lo stesso comando:
  riparte dalle celle mancanti, senza rifare quelle già fatte.

## 3. Risultati

Alla fine lo script stampa, per ogni modello:

- il tasso di risposte corrette per ogni ripetizione;
- il delta di degrado di P1, P2, P3, P4 rispetto all'originale, con l'intervallo di confidenza al 95%
  (su tutte le 455 celle e sulle 422 riparabili);
- la prevalenza del prior in P2.

I numeri sono salvati in `risultati/analisi_bootstrap.csv`; il dettaglio di ogni cella è in
`risultati/<modello>/t<temperatura>/<versione>_rep<r>_log.csv`.

Per rifare solo l'analisi (senza rilanciare il modello):

```
python laboratorio.py --analisi
```

**Da mandare per il capitolo dei risultati:** la cartella `risultati` compressa (zip).

## 4. Dopo, se c'è tempo

Analisi aggiuntiva sulla temperatura (0,3 e 0,8), come chiesto dalla relatrice:

```
python laboratorio.py --temperature
```

Modello più grande sul computer da 192 GB (vedi anche il README):

```
python laboratorio.py --modelli llama3.1:70b --num-thread 16
```

`--num-thread` va adattato al numero di core del computer.

## 5. Esperimento aggiuntivo: una sola riga di contesto

Nell'esperimento principale il modello riceve 3 righe simili alla riga da correggere. In questo
esperimento aggiuntivo ne riceve **una sola** (la più simile), per vedere quanto conta avere più righe
che confermano lo stesso valore. Si fa dopo l'esperimento principale:

```
python laboratorio.py --k1
```

- Esegue solo la condizione con contesto (quella senza contesto è già nell'esperimento principale):
  circa 6.800 richieste per modello, metà del principale.
- I risultati vanno in `risultati/<modello>/t0.0_k1/` e non toccano quelli principali.
- Alla fine l'analisi stampa anche il **confronto tra 3 righe e 1 riga** sulle stesse celle,
  per ogni versione, con l'intervallo di confidenza.

## Problemi frequenti

| Messaggio | Cosa fare |
|---|---|
| `python` non è riconosciuto | Su Windows prova `py laboratorio.py --prova`; altrimenti reinstalla Python spuntando «Add to PATH». |
| Ollama non è installato | Installalo da <https://ollama.com/download> e riapri il terminale. |
| Ollama è installato ma non risponde | Apri l'applicazione Ollama (o lancia `ollama serve` in un altro terminale). |
| `git pull`: «Your local changes would be overwritten» | Non forzare niente: copia il messaggio e chiedi aiuto. |
