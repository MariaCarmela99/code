import os
import pandas as pd

# Input originali e cartella di output della versione 2
# I CSV di partenza stanno in code/db/ (lanciare lo script dalla directory code)
HERE = "./baseline/"  # path relativi alla directory code (lanciare gli script da code/)
D = "./db/"  # i CSV stanno in code/db/
OUT = D  # anche i dataset perturbati stanno in code/db/

# Corrispondenza colonne clean (CamelCase) -> colonne dirty (minuscole)
CLEAN_TO_DIRTY = {
    "index": "index", "ProviderNumber": "provider_number", "HospitalName": "name",
    "Address1": "address_1", "Address2": "address_2", "Address3": "address_3",
    "City": "city", "State": "state", "ZipCode": "zip", "CountyName": "county",
    "PhoneNumber": "phone", "HospitalType": "type", "HospitalOwner": "owner",
    "EmergencyService": "emergency_service", "Condition": "condition",
    "MeasureCode": "measure_code", "MeasureName": "measure_name",
    "Score": "score", "Sample": "sample", "Stateavg": "state_average",
}
# Colonne permutate e relativo shift del derangement (la permutazione è un cerchio di ampiezza shift)
SHIFTS = {
    "HospitalName": 5, "Address1": 11, "City": 7, "State": 1, "ZipCode": 13, "CountyName": 9,
    "PhoneNumber": 17, "HospitalOwner": 3, "EmergencyService": 1, "MeasureName": 9, "Condition": 2,
}
# Dipendenze funzionali che devono valere sia sul clean originale sia su quello perturbato
FD_CHECK = [(["ProviderNumber"], "HospitalName"), (["ProviderNumber"], "City"), (["ZipCode"], "City"),
            (["City"], "State"), (["City"], "CountyName"), (["MeasureCode"], "MeasureName"),
            (["MeasureCode"], "Condition"), (["State", "MeasureCode"], "Stateavg")]


# Distanza di Levenshtein tra due stringhe
def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


# True se in df la colonna lhs determina rhs
def functional(df, lhs, rhs):
    return bool((df.groupby(lhs)[rhs].nunique() == 1).all())


# Simboli di rumore provati in ordine da nprop
MARKERS = ["x", "q", "z", "j", "k", "w", "v"]


# Sequenza ottima di operazioni di edit e proiezione senza sovrapposizioni: la distanza di edit
# tra nuovo sporco e nuovo pulito è identica a quella originale in ogni cella corrotta.
def edit_script(a, b):
    """Sequenza ottima di operazioni da a a b (ricostruzione all'indietro di Wagner e Fischer).
    Restituisce coppie (op, i) con op in C (copia), S (sostituzione), D (cancellazione), I (inserimento);
    i è la posizione in a a cui l'operazione si riferisce (per I, la posizione davanti a cui si inserisce)."""
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            ops.append(("C" if a[i - 1] == b[j - 1] else "S", i - 1))
            i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("D", i - 1))
            i -= 1
        else:
            ops.append(("I", i))
            j -= 1
    return ops[::-1]


def nprop(orig_clean, orig_dirty, new_clean):
    """Operatore N_prop senza sovrapposizioni (lo stesso usato da p3it_gen.py).
    Ogni operazione di edit che trasforma il pulito originale nello sporco originale viene proiettata
    in proporzione sulla nuova stringa pulita; se la posizione è già occupata da un'altra operazione,
    si usa la posizione libera più vicina. In ogni posizione si scrive un simbolo di rumore: il primo di
    MARKERS che è diverso da tutti i caratteri sostituiti e per cui la distanza di Levenshtein tra nuovo
    sporco e nuovo pulito è uguale a quella originale. Se nessun simbolo la preserva, lo script si ferma."""
    if orig_clean == orig_dirty:
        return new_clean
    target = lev(orig_clean, orig_dirty)
    ops = [(op, i) for op, i in edit_script(orig_clean, orig_dirty) if op != "C"]
    assert len(ops) == target
    n0, n1 = len(orig_clean), len(new_clean)
    assert target <= n1, ("valore troppo corto per preservare la distanza", orig_clean, new_clean)
    used, positions = set(), []
    for _, i in ops:
        i = min(i, n0 - 1)
        q = int(round(i * (n1 - 1) / max(1, n0 - 1)))
        for d in range(n1):
            free = [p for p in (q + d, q - d) if 0 <= p < n1 and p not in used]
            if free:
                q = free[0]
                break
        used.add(q)
        positions.append(q)
    for m in MARKERS:
        if any(new_clean[p] == m for p in positions):
            continue
        chars = list(new_clean)
        for p in positions:
            chars[p] = m
        cand = "".join(chars)
        if lev(cand, new_clean) == target:
            return cand
    raise AssertionError(("distanza di edit non preservabile", orig_clean, orig_dirty, new_clean))


# Permutazione senza punti fissi sui valori reali: ogni valore va nel successivo di shift posizioni
# (ciclica sull'ordine alfabetico). "" ed "empty" restano invariati. Con meno di due valori
# l'unica permutazione possibile è l'identità.
def make_derangement_map(values, shift):
    uniq = [v for v in sorted(set(values)) if v not in {"", "empty"}]
    n = len(uniq)
    mapping = {"": "", "empty": "empty"}
    if n <= 1:
        for v in uniq:
            mapping[v] = v
        return mapping
    eff_shift = shift % n or 1
    for i, val in enumerate(uniq):
        mapping[val] = uniq[(i + eff_shift) % n]
    return mapping


def main():
    # Caricamento: clean e dirty originali, senza spazi, dirty allineato al clean per 'index'
    clean = pd.read_csv(D + "clean.csv", dtype=str, keep_default_na=False)
    clean = clean.apply(lambda s: s.str.strip()).reset_index(drop=True)
    dirty = pd.read_csv(D + "dirty.csv", dtype=str, keep_default_na=False)
    dirty = dirty.apply(lambda s: s.str.strip())
    dirty = dirty.set_index("index", drop=False).loc[clean["index"]].reset_index(drop=True)
    n = len(clean)

    # Una permutazione per colonna. Le verifiche controllano iniettività e assenza di punti fissi
    swap_maps = {col: make_derangement_map(clean[col].tolist(), shift) for col, shift in SHIFTS.items()}
    for col, mapping in swap_maps.items():
        keys = [k for k in mapping if k not in {"", "empty"}]
        assert len(set(mapping.values())) == len(mapping), ("non iniettiva", col)
        if len(keys) > 1:
            assert all(mapping[k] != k for k in keys), ("punto fisso", col)

    # Clean e dirty perturbati: il valore pulito è permutato, l'errore viene riproiettato
    new_clean = clean.copy()
    new_dirty = dirty.copy()
    for col, mapping in swap_maps.items():
        dc = CLEAN_TO_DIRTY[col]
        for i in range(n):
            nc = mapping[clean.at[i, col]]
            new_clean.at[i, col] = nc
            new_dirty.at[i, dc] = nprop(clean.at[i, col], dirty.at[i, dc], nc)
    # Stateavg ricostruito come {State}_{MeasureCode} sui valori permutati
    for i in range(n):
        nc = f"{new_clean.at[i, 'State']}_{new_clean.at[i, 'MeasureCode']}"
        new_clean.at[i, "Stateavg"] = nc
        new_dirty.at[i, "state_average"] = nprop(
            clean.at[i, "Stateavg"], dirty.at[i, "state_average"], nc)

    # Verifiche: cardinalità per colonna e dipendenze funzionali sul clean
    for col in SHIFTS:
        assert new_clean[col].nunique() == clean[col].nunique(), ("cardinalità", col)
    for lhs, rhs in FD_CHECK:
        assert functional(clean, lhs, rhs) and functional(new_clean, lhs, rhs), (lhs, rhs)

    # La maschera degli errori deve restare identica a quella originale
    renamed_clean = new_clean.rename(columns=CLEAN_TO_DIRTY)[new_dirty.columns]
    orig_mask = dirty.ne(clean.rename(columns=CLEAN_TO_DIRTY)[dirty.columns]).values
    new_mask = new_dirty.ne(renamed_clean).values
    assert (orig_mask == new_mask).all(), "maschera degli errori diversa"

    # La distanza di edit deve essere preservata in ogni cella corrotta
    renamed_orig = clean.rename(columns=CLEAN_TO_DIRTY)[dirty.columns]
    exact, total = 0, 0
    for col in dirty.columns:
        for i in range(n):
            if dirty.at[i, col] != renamed_orig.at[i, col]:
                total += 1
                exact += int(lev(dirty.at[i, col], renamed_orig.at[i, col]) ==
                             lev(new_dirty.at[i, col], renamed_clean.at[i, col]))

    assert exact == total, ("distanza di edit non preservata", exact, total)

    new_clean.to_csv(OUT + "p2_clean.csv", index=False)
    new_dirty.to_csv(OUT + "p2_dirty.csv", index=False)
    print(f"[P2] celle corrotte {int(new_mask.sum())} (originale {int(orig_mask.sum())}); "
          f"distanza di edit esatta {exact}/{total}")


if __name__ == "__main__":
    main()
