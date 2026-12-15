"""CASMI training roster."""

import hashlib

import pandas as pd

from src.evaluation.b_panel import panel_fold, panel_stage
from cli.b_panel import (
    CELLS,
    DEFAULT_HELD_OUT_SOURCE,
    T1_TIMS,
    AppSettings,
    CompetitionDataRepository,
    ConnectivityKeyer,
    TuningExamConfig,
    panel_dir,
    validation_splits,
)
from src.candidates.repository.structure_database_repository import (
    StructureDatabaseRepository,
)

COLUMNS = [
    "cell",
    "molecule_id",
    "answer_key",
    "answer_inchikey14",
    "answer_smiles",
    "fold",
    "stage",
]
EXPECTED = "2e3cd9485c93bae3f139db82bfbfab40ded509cb7fd0f975337e7a37ee36d0bb"


CELL_HASHES = {
    "o-new-held": "ab38cc0c99c409b91bd720e482a0197e4dd07c2a40e297c47956fdfd5d3915d0",
    "p1-typical": "ed5fc8db992b7cbf9e42289cb2e87b02b93c745fd0f5b207349f0ed086954e69",
    "p3": "0965a209d04f4adcecf546b457575b53b3b1abb57abfa5ecb559d4e9d14f98a0",
    "s-public.nowhere": "6694cdae92200943916fe786122140bf7703981d1814d3c1ae80ae6c40775218",
    "s-timstof-held.database": "1355d13c9b1c71ca0637740c299cf67ba8846464da8f735cefce04fee78888da",
    "s-timstof-held.nowhere": "c417f20259fad6bd3a5fcf1d9b27e3cbb84e0dbf3f2d97cd06cbaf932f8adbb0",
    "s-timstof-held.pubchem": "dbadb38966b4b6243b301fca7308f9260d333d5a66b92eb3d0395be12eb560fb",
    "t1-own": "ef09c57f358b84c9f10567058b2854f739ae9b98480aad5c2d579d039494c745",
    "t1-tims": "bc6d38a15dadb83c80833145ef4cff3e380838a1abb1cfd922a261c0d32b5baa",
    "t2-coconut": "496e71da465ab4e021c50f355496ce2499bf134fab2a7de26435882679525c60",
    "t3-far": "5c75f7b9816384b1ea799a583d41c8bf22e21f5aae5bb59e25f2ec01c11430f3",
}


def main() -> None:
    data = AppSettings().data_dir
    output = panel_dir(data) / "roster.parquet"
    if output.exists():
        raise FileExistsError(output)
    repository = CompetitionDataRepository(data)
    keyer = ConnectivityKeyer()
    structures = repository.read_training_structures()
    database = StructureDatabaseRepository(data).load()
    # The three library settings share exactly the same held-out queries.
    names = {
        cell.name: "s-timstof-held.nowhere" if cell.name.startswith("s-timstof-held.") else cell.name
        for cell in CELLS
        if cell.name != T1_TIMS
    }
    _, splits, _ = validation_splits(
        repository,
        structures,
        database,
        keyer,
        ",".join(dict.fromkeys(names.values())),
        DEFAULT_HELD_OUT_SOURCE,
        TuningExamConfig().molecules,
    )
    by_name = {s.name: s for s in splits}
    parts = [pd.read_parquet(panel_dir(data) / T1_TIMS / "molecules.parquet").assign(cell=T1_TIMS)]
    for cell, name in names.items():
        split = by_name[name]
        parts.append(
            pd.DataFrame(
                [
                    dict(
                        cell=cell,
                        molecule_id=mid,
                        answer_key=keyer.key(smiles),
                        answer_inchikey14=split.true_structure_keys[mid],
                        answer_smiles=smiles,
                    )
                    for mid, smiles in split.solution.items()
                ]
            )
        )
    table = pd.concat(parts, ignore_index=True)
    table["fold"] = table.answer_key.map(panel_fold)
    table["stage"] = table.fold.map(lambda fold: str(panel_stage(fold)))
    table = table[COLUMNS].sort_values(COLUMNS[:2]).reset_index(drop=True)
    digest = hashlib.sha256(table.to_csv(index=False).encode()).hexdigest()
    if digest != EXPECTED:
        changed = [
            cell
            for cell, expected in CELL_HASHES.items()
            if hashlib.sha256(table[table.cell == cell].to_csv(index=False).encode()).hexdigest() != expected
        ]
        raise ValueError(
            f"Training exclusions differ from the original roster ({len(table)} rows, {digest}, {changed})"
        )
    table.to_parquet(output, index=False)
    print(f"Verified {len(table)} training exclusion rows, SHA-256 {digest}")


if __name__ == "__main__":
    main()
