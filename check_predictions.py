"""Check candidate validity, connectivity uniqueness and agreement between two runs."""

import argparse
import csv
import json
from pathlib import Path

from engine.src.chem.connectivity_key import ConnectivityKeyer
import reproduce
from run import check_csv, test_ids


def keyed(path, keyer):
    table = {}
    with path.open(newline="", encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f), 1):
            keys = tuple(keyer.key(s.strip()) for s in row["smiles"].split(";"))
            if None in keys:
                raise ValueError(f"{path.name} has an unreadable candidate at row {i}")
            if len(set(keys)) != len(keys):
                raise ValueError(f"{path.name} repeats a connectivity key at row {i}")
            table[row["molecule_id"]] = keys
    return table


def agreement(a, b):
    if not a or set(a) != set(b):
        raise ValueError("Both runs must contain the same nonempty set of molecules")
    return {
        "molecules": len(a),
        "same_first": sum(a[k][0] == b[k][0] for k in a),
        "same_first_five_in_order": sum(a[k][:5] == b[k][:5] for k in a),
        "same_complete_order": sum(a[k] == b[k] for k in a),
        "mean_shared_guesses": sum(len(set(a[k]) & set(b[k])) for k in a) / len(a),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--against", type=Path)
    parser.add_argument("--release", choices=("both", *reproduce.RELEASES), default="both")
    args = parser.parse_args()
    ids = test_ids(args.test)
    keyer = ConnectivityKeyer()
    report = {}
    for release in reproduce.RELEASES if args.release == "both" else (args.release,):
        filename = f"{release}.csv"
        path = args.predictions / filename
        checks = check_csv(path, ids)
        table = keyed(path, keyer)
        checks["valid_guesses_with_unique_keys_per_row"] = sum(map(len, table.values()))
        if args.against:
            reference = args.against / filename
            known = check_csv(reference, ids)
            checks["control_sha256"] = known["sha256"]
            checks["connectivity_agreement"] = agreement(table, keyed(reference, keyer))
        report[release] = checks
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
