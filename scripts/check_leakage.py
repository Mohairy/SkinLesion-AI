"""Check that no patient, lesion or copied photo is in more than one split.

python -m scripts.check_leakage
"""
import pandas as pd

from src.data.dataset import load_manifest


def count_shared(table, column):
    """How many values of this column appear in more than one split?"""
    known = table[table[column].notna()]
    splits = known.groupby(column)["split"].nunique()
    return int((splits > 1).sum())


def main():
    manifest = load_manifest("data/manifest.csv")
    metadata = pd.read_csv("data/raw/skin2025_metadata.csv", low_memory=False)
    audit = pd.read_csv("data/processed/audit.csv")
    table = manifest.merge(metadata, left_on="image_id", right_on="isic_id")
    table = table.merge(audit, on="image_name")

    official = table.copy()
    official["split"] = official["dataset_type"]

    problems = 0
    for column in ["image_id", "patient_id", "lesion_id", "file_code", "look_code"]:
        ours = count_shared(table, column)
        problems += ours
        print(f"{column:11} in more than one split:  official {count_shared(official, column):5}   ours {ours}")

    # Pairs of photos that possibly show the same skin spot (from find_same_lesions.py)
    pairs = pd.read_csv("data/same_lesion_pairs.csv")
    counts = []
    for version in [official, table]:
        split_of = version.set_index("image_name")["split"]
        used = pairs[pairs["first"].isin(split_of.index) & pairs["second"].isin(split_of.index)]
        first = used["first"].map(split_of)
        second = used["second"].map(split_of)
        counts.append(int((first != second).sum()))
    problems += counts[1]
    print(f"possibly same skin spot in 2 splits: official {counts[0]:5}   ours {counts[1]}")

    print("photos with no patient id:", int(table["patient_id"].isna().sum()))
    no_ids = table["patient_id"].isna() & table["lesion_id"].isna()
    print("photos with no patient id and no lesion id:", int(no_ids.sum()))

    # External hospitals must not appear in train, val or test, and the other way round.
    is_external = table["split"] == "external"
    shared = set(table[is_external]["attribution"]) & set(table[~is_external]["attribution"])
    problems += len(shared)
    print("hospitals in both external and training:", len(shared))

    if problems > 0:
        raise SystemExit("LEAKAGE FOUND")
    print("OK: no known leakage")


if __name__ == "__main__":
    main()
