"""P2: real values permuted across entities (cyclic derangement); errors re-projected with N_prop.
Run from code/: python baseline/p2_gen.py"""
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
# Permuted columns and derangement shift (each value moves shift positions along a cycle)
SHIFTS = {
    "HospitalName": 5, "Address1": 11, "City": 7, "State": 1, "ZipCode": 13, "CountyName": 9,
    "PhoneNumber": 17, "HospitalOwner": 3, "EmergencyService": 1, "MeasureName": 9, "Condition": 2,
}
# Functional dependencies that must hold on both the original and the perturbed clean table
FD_CHECK = [(["ProviderNumber"], "HospitalName"), (["ProviderNumber"], "City"), (["ZipCode"], "City"),
            (["City"], "State"), (["City"], "CountyName"), (["MeasureCode"], "MeasureName"),
            (["MeasureCode"], "Condition"), (["State", "MeasureCode"], "Stateavg")]


# Levenshtein distance
def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


# True if in df lhs determines rhs
def functional(df, lhs, rhs):
    return bool((df.groupby(lhs)[rhs].nunique() == 1).all())


# Noise symbols, tried in order by nprop
MARKERS = ["x", "q", "z", "j", "k", "w", "v"]


def edit_script(a, b):
    """Optimal edit operations from a to b (Wagner-Fischer backtrace).
    Returns (op, i) pairs, op in C (copy), S (substitute), D (delete), I (insert); i is the position in a
    the operation refers to (for I, the position before which the character is inserted)."""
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
    """Non-overlapping N_prop operator (same as in p3_gen.py).
    Each edit operation turning the original clean value into the original dirty one is projected
    proportionally onto the new clean string; if that position is taken, the nearest free one is used.
    Each position gets a noise symbol: the first in MARKERS that differs from every replaced character and
    keeps the new Levenshtein distance equal to the original. If none does, stop."""
    if orig_clean == orig_dirty:
        return new_clean
    target = lev(orig_clean, orig_dirty)
    ops = [(op, i) for op, i in edit_script(orig_clean, orig_dirty) if op != "C"]
    assert len(ops) == target
    n0, n1 = len(orig_clean), len(new_clean)
    assert target <= n1, ("value too short to preserve the distance", orig_clean, new_clean)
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
    raise AssertionError(("edit distance cannot be preserved", orig_clean, orig_dirty, new_clean))


# Fixed-point-free permutation of the real values: each value maps to the one shift positions ahead
# (cyclic, alphabetical order). "" and "empty" are kept. With fewer than two values it is the identity.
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
    # Load original clean and dirty, stripped, dirty aligned to clean by 'index'
    clean = pd.read_csv(D + "clean.csv", dtype=str, keep_default_na=False)
    clean = clean.apply(lambda s: s.str.strip()).reset_index(drop=True)
    dirty = pd.read_csv(D + "dirty.csv", dtype=str, keep_default_na=False)
    dirty = dirty.apply(lambda s: s.str.strip())
    dirty = dirty.set_index("index", drop=False).loc[clean["index"]].reset_index(drop=True)
    n = len(clean)

    # One permutation per column, checked for injectivity and no fixed points
    swap_maps = {col: make_derangement_map(clean[col].tolist(), shift) for col, shift in SHIFTS.items()}
    for col, mapping in swap_maps.items():
        keys = [k for k in mapping if k not in {"", "empty"}]
        assert len(set(mapping.values())) == len(mapping), ("not injective", col)
        if len(keys) > 1:
            assert all(mapping[k] != k for k in keys), ("fixed point", col)

    # Perturbed clean and dirty: the clean value is permuted, the error re-projected
    new_clean = clean.copy()
    new_dirty = dirty.copy()
    for col, mapping in swap_maps.items():
        dc = CLEAN_TO_DIRTY[col]
        for i in range(n):
            nc = mapping[clean.at[i, col]]
            new_clean.at[i, col] = nc
            new_dirty.at[i, dc] = nprop(clean.at[i, col], dirty.at[i, dc], nc)
    # Stateavg rebuilt as {State}_{MeasureCode} from the permuted values
    for i in range(n):
        nc = f"{new_clean.at[i, 'State']}_{new_clean.at[i, 'MeasureCode']}"
        new_clean.at[i, "Stateavg"] = nc
        new_dirty.at[i, "state_average"] = nprop(
            clean.at[i, "Stateavg"], dirty.at[i, "state_average"], nc)

    # Checks: per-column cardinality and functional dependencies on the clean table
    for col in SHIFTS:
        assert new_clean[col].nunique() == clean[col].nunique(), ("cardinality", col)
    for lhs, rhs in FD_CHECK:
        assert functional(clean, lhs, rhs) and functional(new_clean, lhs, rhs), (lhs, rhs)

    # The error mask must equal the original one
    renamed_clean = new_clean.rename(columns=CLEAN_TO_DIRTY)[new_dirty.columns]
    orig_mask = dirty.ne(clean.rename(columns=CLEAN_TO_DIRTY)[dirty.columns]).values
    new_mask = new_dirty.ne(renamed_clean).values
    assert (orig_mask == new_mask).all(), "error mask differs"

    # The edit distance must be preserved in every corrupted cell
    renamed_orig = clean.rename(columns=CLEAN_TO_DIRTY)[dirty.columns]
    exact, total = 0, 0
    for col in dirty.columns:
        for i in range(n):
            if dirty.at[i, col] != renamed_orig.at[i, col]:
                total += 1
                exact += int(lev(dirty.at[i, col], renamed_orig.at[i, col]) ==
                             lev(new_dirty.at[i, col], renamed_clean.at[i, col]))

    assert exact == total, ("edit distance not preserved", exact, total)

    new_clean.to_csv(OUT + "p2_clean.csv", index=False)
    new_dirty.to_csv(OUT + "p2_dirty.csv", index=False)
    print(f"[P2] corrupted cells {int(new_mask.sum())} (original {int(orig_mask.sum())}); "
          f"exact edit distance {exact}/{total}")


if __name__ == "__main__":
    main()
