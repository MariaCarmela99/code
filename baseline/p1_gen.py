"""P1: values replaced by synthetic strings of the same shape; errors transferred via edit operations.
Run from code/: python baseline/p1_gen.py"""
import random
import pandas as pd

D = "./databases/"   # paths relative to code/ (run the script from there)
OUT = D      # perturbed datasets are written to databases/ too

# Clean (CamelCase) -> dirty (lowercase) column names
CLEAN_TO_DIRTY = {
    "index": "index", "ProviderNumber": "provider_number", "HospitalName": "name",
    "Address1": "address_1", "Address2": "address_2", "Address3": "address_3",
    "City": "city", "State": "state", "ZipCode": "zip", "CountyName": "county",
    "PhoneNumber": "phone", "HospitalType": "type", "HospitalOwner": "owner",
    "EmergencyService": "emergency_service", "Condition": "condition",
    "MeasureCode": "measure_code", "MeasureName": "measure_name",
    "Score": "score", "Sample": "sample", "Stateavg": "state_average",
}

# Columns replaced with synthetic values
PERTURB = ["ProviderNumber", "HospitalName", "Address1", "Address2", "Address3", "City", "State",
           "ZipCode", "CountyName", "PhoneNumber", "HospitalType", "HospitalOwner",
           "EmergencyService", "Condition", "MeasureCode", "MeasureName"]

# Functional dependencies that must hold on both the original and the perturbed clean table
FD_CHECK = [("ProviderNumber", "HospitalName"), ("ProviderNumber", "City"), ("ZipCode", "City"),
            ("City", "State"), ("City", "CountyName"), ("MeasureCode", "MeasureName"),
            ("MeasureCode", "Condition")]

# Marker for substitutions and insertions in the dirty table: the first compatible one is used
MARKERS = ["x", "q", "z", "j", "k", "w", "v"]
VOW = "aeiou"
CONS = "bcdfghjklmnpqrstvwyz"


# Replace each letter with one of the same class (vowel/consonant) and each digit with a digit;
# spaces and punctuation stay. Length and shape of the value are preserved.
def synth(value, rng):
    out = []
    for ch in value:
        if ch.isascii() and ch.isalpha():
            c = rng.choice(VOW) if ch.lower() in VOW else rng.choice(CONS)
            out.append(c.upper() if ch.isupper() else c)
        elif ch.isdigit():
            out.append(str(rng.randrange(10)))
        else:
            out.append(ch)
    return "".join(out)


# Real value -> synthetic value map for one column. The seed depends on column, value and attempt,
# so the result is deterministic. Each synthetic value differs from the original, is not assigned to
# another value and is not a real value of the same column. "" and "empty" are kept.
def build_map(values, col):
    originals = set(values)
    mapping = {"": "", "empty": "empty"}
    used = {"", "empty"}
    for v in sorted(originals):
        if v in mapping:
            continue
        # A value with no letters or digits cannot be replaced: stop
        assert any(ch.isalnum() for ch in v), ("value with no replaceable characters", col, v)
        k = 0
        while True:
            cand = synth(v, random.Random(f"{col}|{v}|{k}"))
            if cand != v and cand not in used and cand not in originals:
                break
            k += 1
        mapping[v] = cand
        used.add(cand)
    assert len(set(mapping.values())) == len(mapping), col
    return mapping


# Levenshtein distance
def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


# Optimal alignment of a (clean) and b (dirty) as a sequence of operations:
# ("M", i) match, ("S", i) substitution of a[i], ("D", i) deletion of a[i], ("I", None) insertion in b.
def edit_ops(a, b):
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
            ops.append(("M" if a[i - 1] == b[j - 1] else "S", i - 1))
            i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("D", i - 1))
            i -= 1
        else:
            ops.append(("I", None))
            j -= 1
    return ops[::-1]


# Apply to the synthetic value the same operations that turn the original clean value into the dirty one:
# matches keep the synthetic character, substitutions and insertions use a marker, deletions emit nothing.
# The marker is chosen so that the synthetic Levenshtein distance equals the original; otherwise stop.
def corrupt_like(orig_clean, orig_dirty, new_clean):
    if orig_clean == orig_dirty:
        return new_clean
    ops = edit_ops(orig_clean, orig_dirty)
    target = lev(orig_clean, orig_dirty)
    for m in MARKERS:
        out, ok = [], True
        for op, i in ops:
            if op == "M":
                out.append(new_clean[i])
            elif op == "S":
                if new_clean[i] == m:
                    ok = False
                    break
                out.append(m)
            elif op == "I":
                out.append(m)
        if not ok:
            continue
        cand = "".join(out)
        if cand != new_clean and lev(cand, new_clean) == target:
            return cand
    raise AssertionError(("edit distance cannot be preserved", orig_clean, orig_dirty))


# True if in df lhs determines rhs (each lhs value has a single rhs value)
def functional(df, lhs, rhs):
    return bool((df.groupby(lhs)[rhs].nunique() == 1).all())


def main():
    # Load original clean and dirty, stripped, dirty aligned to clean by 'index'
    clean = pd.read_csv(D + "clean.csv", dtype=str, keep_default_na=False)
    clean = clean.apply(lambda s: s.str.strip()).reset_index(drop=True)
    dirty = pd.read_csv(D + "dirty.csv", dtype=str, keep_default_na=False)
    dirty = dirty.apply(lambda s: s.str.strip())
    dirty = dirty.set_index("index", drop=False).loc[clean["index"]].reset_index(drop=True)
    n = len(clean)

    # One bijective map per perturbed column
    maps = {col: build_map(clean[col].tolist(), col) for col in PERTURB}
    # No synthetic value may equal a real value of the same column
    for col in PERTURB:
        mapped_values = set(maps[col].values()) - {"", "empty"}
        assert not (mapped_values & set(clean[col])), ("synthetic value equals a real one", col)

    new_clean = clean.copy()
    new_dirty = dirty.copy()
    # Perturbed clean: each value replaced by its synthetic counterpart
    for col in PERTURB:
        for i in range(n):
            new_clean.at[i, col] = maps[col][clean.at[i, col]]
    # Stateavg rebuilt as {State}_{MeasureCode} from the perturbed values
    for i in range(n):
        new_clean.at[i, "Stateavg"] = f"{new_clean.at[i, 'State']}_{new_clean.at[i, 'MeasureCode']}"

    # Perturbed dirty: same errors as the original, transferred to the new clean value
    for col in PERTURB:
        dc = CLEAN_TO_DIRTY[col]
        for i in range(n):
            new_dirty.at[i, dc] = corrupt_like(clean.at[i, col], dirty.at[i, dc], new_clean.at[i, col])
    for i in range(n):
        new_dirty.at[i, "state_average"] = corrupt_like(clean.at[i, "Stateavg"], dirty.at[i, "state_average"],
                                                        new_clean.at[i, "Stateavg"])

    # Checks: same cardinality and cell length, functional dependencies preserved
    for col in PERTURB + ["Stateavg"]:
        assert new_clean[col].nunique() == clean[col].nunique(), ("cardinality", col)
        assert all(len(a) == len(b) for a, b in zip(new_clean[col], clean[col])), ("length", col)
    for lhs, rhs in FD_CHECK + [(("State", "MeasureCode"), "Stateavg")]:
        if isinstance(lhs, tuple):
            assert functional(clean, list(lhs), rhs) and functional(new_clean, list(lhs), rhs), (lhs, rhs)
        else:
            assert functional(clean, [lhs], rhs) and functional(new_clean, [lhs], rhs), (lhs, rhs)

    # The error mask (dirty cells) must equal the original one
    renamed_clean = new_clean.rename(columns=CLEAN_TO_DIRTY)[new_dirty.columns]
    orig_mask = dirty.ne(clean.rename(columns=CLEAN_TO_DIRTY)[dirty.columns]).values
    new_mask = new_dirty.ne(renamed_clean).values
    assert (orig_mask == new_mask).all(), "error mask differs"

    # Edit distance: each dirty cell must keep the original distance
    renamed_orig = clean.rename(columns=CLEAN_TO_DIRTY)
    exact, total = 0, 0
    for col in new_dirty.columns:
        for i in range(n):
            if dirty.at[i, col] != renamed_orig.at[i, col]:
                total += 1
                e0 = lev(dirty.at[i, col], renamed_orig.at[i, col])
                e1 = lev(new_dirty.at[i, col], renamed_clean.at[i, col])
                exact += int(e0 == e1)
    assert exact == total, ("edit distance", exact, total)

    new_clean.to_csv(OUT + "p1_clean.csv", index=False)
    new_dirty.to_csv(OUT + "p1_dirty.csv", index=False)
    print(f"[P1] corrupted cells {int(new_mask.sum())} (original {int(orig_mask.sum())}); "
          f"exact edit distance {exact}/{total}")


if __name__ == "__main__":
    main()
