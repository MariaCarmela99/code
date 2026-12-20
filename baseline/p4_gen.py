"""P4: columns renamed col_01 ... col_19 and permuted (seed 42); cell values unchanged.
Run from code/: python baseline/p4_gen.py"""
import numpy as np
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
# New opaque column names (col_01 ... col_19)
P4_RENAME_MAP = {
    "index": "index", "provider_number": "col_01", "name": "col_02", "address_1": "col_03",
    "address_2": "col_04", "address_3": "col_05", "city": "col_06", "state": "col_07",
    "zip": "col_08", "county": "col_09", "phone": "col_10", "type": "col_11", "owner": "col_12",
    "emergency_service": "col_13", "condition": "col_14", "measure_code": "col_15",
    "measure_name": "col_16", "score": "col_17", "sample": "col_18", "state_average": "col_19",
}


def main():
    # Load: clean renamed to dirty names, dirty aligned to clean by 'index'
    clean = pd.read_csv(D + "clean.csv", dtype=str, keep_default_na=False)
    clean = clean.apply(lambda s: s.str.strip()).rename(columns=CLEAN_TO_DIRTY).reset_index(drop=True)
    dirty = pd.read_csv(D + "dirty.csv", dtype=str, keep_default_na=False)
    dirty = dirty.apply(lambda s: s.str.strip())
    dirty = dirty.set_index("index", drop=False).loc[clean["index"]].reset_index(drop=True)

    # Column order permuted with fixed seed 42, starting from the dirty file's column order
    # (so the result matches the previously delivered version).
    renamed_order = list(dirty.rename(columns=P4_RENAME_MAP).columns)
    rng = np.random.default_rng(42)
    data_cols = [c for c in renamed_order if c != "index"]
    permuted_cols = ["index"] + rng.permutation(data_cols).tolist()
    assert sorted(permuted_cols) == sorted(P4_RENAME_MAP.values())

    # Rename and reorder only: cell values do not change
    new_clean = clean.rename(columns=P4_RENAME_MAP)[permuted_cols]
    new_dirty = dirty.rename(columns=P4_RENAME_MAP)[permuted_cols]
    assert new_clean.shape == clean.shape and new_dirty.shape == dirty.shape

    # The error mask must equal the original one (compared in the same column order)
    orig_mask = dirty.rename(columns=P4_RENAME_MAP)[permuted_cols].ne(
        clean.rename(columns=P4_RENAME_MAP)[permuted_cols]).values
    new_mask = new_dirty.ne(new_clean).values
    assert (orig_mask == new_mask).all(), "error mask differs"

    new_clean.to_csv(OUT + "p4_clean.csv", index=False)
    new_dirty.to_csv(OUT + "p4_dirty.csv", index=False)
    print(f"[P4] corrupted cells {int(new_mask.sum())} (original {int(orig_mask.sum())}); columns: {permuted_cols}")


if __name__ == "__main__":
    main()
