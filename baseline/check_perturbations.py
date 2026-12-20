"""Independent check of the P1-P4 properties against the original Hospital dataset.
Run from code/: python baseline/check_perturbations.py (exit code 1 if a check fails)."""
import sys
import pandas as pd

D = "./databases/"   # paths relative to code/

# Clean (CamelCase) -> dirty (lowercase) column names; every comparison uses the dirty names
CLEAN_TO_DIRTY = {
    "index": "index", "ProviderNumber": "provider_number", "HospitalName": "name",
    "Address1": "address_1", "Address2": "address_2", "Address3": "address_3",
    "City": "city", "State": "state", "ZipCode": "zip", "CountyName": "county",
    "PhoneNumber": "phone", "HospitalType": "type", "HospitalOwner": "owner",
    "EmergencyService": "emergency_service", "Condition": "condition",
    "MeasureCode": "measure_code", "MeasureName": "measure_name",
    "Score": "score", "Sample": "sample", "Stateavg": "state_average",
}
# P4 uses col_01..col_19: this map brings them back to the dirty names
P4_MAP = {
    "index": "index", "provider_number": "col_01", "name": "col_02", "address_1": "col_03",
    "address_2": "col_04", "address_3": "col_05", "city": "col_06", "state": "col_07",
    "zip": "col_08", "county": "col_09", "phone": "col_10", "type": "col_11", "owner": "col_12",
    "emergency_service": "col_13", "condition": "col_14", "measure_code": "col_15",
    "measure_name": "col_16", "score": "col_17", "sample": "col_18", "state_average": "col_19",
}
P4_INV = {v: k for k, v in P4_MAP.items()}

# Functional dependencies (dirty names). An FD that holds on the original must hold on the perturbed set.
FDS = [
    (["provider_number"], "name"), (["provider_number"], "city"), (["zip"], "city"),
    (["city"], "state"), (["city"], "county"), (["zip"], "state"), (["zip"], "county"),
    (["phone"], "provider_number"), (["phone"], "zip"),
    (["measure_code"], "measure_name"), (["measure_code"], "condition"),
    (["state", "measure_code"], "state_average"),
]


# Levenshtein distance, copied from the generators so that this check does not depend on them
def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


# Original clean and dirty, dirty names, dirty aligned to clean by 'index'
def load_original():
    c = pd.read_csv(D + "clean.csv", dtype=str, keep_default_na=False)
    c = c.apply(lambda s: s.str.strip()).rename(columns=CLEAN_TO_DIRTY)
    d = pd.read_csv(D + "dirty.csv", dtype=str, keep_default_na=False)
    d = d.apply(lambda s: s.str.strip())
    d = d.set_index("index", drop=False).loc[c["index"]].reset_index(drop=True)
    return c.reset_index(drop=True), d


# A perturbed dataset; for P4 the col_xx names are mapped back to the dirty names
def load_pert(cpath, dpath, p4):
    c = pd.read_csv(cpath, dtype=str, keep_default_na=False)
    d = pd.read_csv(dpath, dtype=str, keep_default_na=False)
    if p4:
        c = c.rename(columns=P4_INV)
        d = d.rename(columns=P4_INV)
    else:
        c = c.rename(columns=CLEAN_TO_DIRTY)
    return c, d


# Run every check on one perturbed dataset and print the result.
# required_edit: if True, an edit distance different from the original fails the check.
# declared: columns whose loss of bijectivity is declared in the thesis.
def run(label, cpath, dpath, p4, required_edit, declared=()):
    c0, d0 = load_original()
    c, d = load_pert(cpath, dpath, p4)
    cols = list(c0.columns)
    fails, notes = [], []

    # Same columns and rows, aligned index
    if set(c.columns) != set(cols) or set(d.columns) != set(cols):
        fails.append("columns differ from the original")
        print(f"== {label}: {fails}")
        return False
    c, d = c[cols], d[cols]
    if len(c) != len(c0) or len(d) != len(d0) or (c["index"].values != c0["index"].values).any() \
            or (d["index"].values != d0["index"].values).any():
        fails.append("rows or index not aligned")
        print(f"== {label}: {fails}")
        return False

    # Error mask: dirty cells in the same positions as in the original
    m0 = d0.ne(c0).values
    m1 = d.ne(c).values
    n_err = int(m1.sum())
    if (m0 != m1).any():
        fails.append("error mask differs from the original")
    notes.append(f"corrupted cells {n_err} (original {int(m0.sum())})")

    # Perturbed columns; the others must stay identical in the dirty table too
    perturbed = [col for col in cols if col != "index" and (c[col] != c0[col]).any()]
    unchanged = [col for col in cols if col not in perturbed]
    for col in unchanged:
        if (d[col] != d0[col]).any():
            fails.append(f"unperturbed column {col} changed in the dirty table")

    # Bijectivity per column: each original value has one new value and vice versa
    bij_report = []
    for col in perturbed:
        pr = pd.DataFrame({"o": c0[col], "n": c[col]}).drop_duplicates()
        injective = pr.groupby("o").size().max() == 1
        surjective_back = pr.groupby("n").size().max() == 1
        n_o, n_n = c0[col].nunique(), c[col].nunique()
        ok = injective and surjective_back and n_o == n_n
        bij_report.append(f"{col} {n_o}->{n_n}{'' if ok else ' NOT BIJECTIVE'}")
        if not ok and col not in declared:
            fails.append(f"{col} not bijective")
    notes.append("bijectivity: " + "; ".join(bij_report))

    # How many changed values keep the original length (informative)
    len_ok = sum(len(a) == len(b) for col in perturbed for a, b in zip(c[col], c0[col]) if a != b)
    len_tot = sum(1 for col in perturbed for a, b in zip(c[col], c0[col]) if a != b)
    notes.append(f"changed values with same length: {len_ok}/{len_tot}")

    # Edit distance: for each dirty cell, original vs perturbed distance
    exact, mism = 0, []
    for col in cols:
        for r in range(len(c)):
            if d0.at[r, col] != c0.at[r, col]:
                e0 = lev(d0.at[r, col], c0.at[r, col])
                e1 = lev(d.at[r, col], c.at[r, col])
                if e0 == e1:
                    exact += 1
                else:
                    mism.append((col, r, e0, e1))
    notes.append(f"exact edit distance {exact}/{exact + len(mism)}")
    if required_edit and mism:
        fails.append(f"edit distance not preserved in {len(mism)} cells")

    # Functional dependencies: if they hold on the original, they must hold on the perturbed set
    fd_lines = []
    for lhs, rhs in FDS:
        if any(x not in cols for x in lhs + [rhs]):
            continue
        h0 = bool(c0.groupby(lhs)[rhs].nunique().max() == 1)
        h1 = bool(c.groupby(lhs)[rhs].nunique().max() == 1)
        fd_lines.append(f"{'+'.join(lhs)}->{rhs}: {h0}->{h1}")
        if h0 and not h1:
            fails.append(f"FD {'+'.join(lhs)}->{rhs} broken")
    notes.append("FD: " + " | ".join(fd_lines))

    # Stateavg must stay equal to {State}_{MeasureCode} if it was in the original
    sa0 = bool(((c0["state"] + "_" + c0["measure_code"]) == c0["state_average"]).all())
    sa1 = bool(((c["state"] + "_" + c["measure_code"]) == c["state_average"]).all())
    notes.append("Stateavg=State_MeasureCode: " + f"{sa0}->{sa1}")
    if sa0 and not sa1:
        fails.append("Stateavg inconsistent with State_MeasureCode")

    status = "OK" if not fails else "FAILED"
    print(f"== {label}: {status}")
    for n in notes:
        print("   ", n)
    for f in fails:
        print("    ERROR:", f)
    print()
    return not fails


# P3 = transplant to the Italian domain
results = {
    "P1": run("P1", D + "p1_clean.csv", D + "p1_dirty.csv", False, True),
    "P2": run("P2", D + "p2_clean.csv", D + "p2_dirty.csv", False, True),
    "P3": run("P3", D + "p3_clean.csv", D + "p3_dirty.csv", False, True),
    "P4": run("P4", D + "p4_clean.csv", D + "p4_dirty.csv", True, True),
}
print({k: ("OK" if v else "FAILED") for k, v in results.items()})
sys.exit(0 if all(results.values()) else 1)
