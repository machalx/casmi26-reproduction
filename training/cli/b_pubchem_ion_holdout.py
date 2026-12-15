"""CASMI b pubchem ion holdout."""

import json

import pandas as pd

from cli.b_pubchem_ion_vector_fit import ROOT as FIT
from cli.b_pubchem_ion_vector_roles import ROOT as ROLES
from cli.b_retrieval_admission_inputs import signed_table
from src.common.content_hash import file_sha256
from src.spectra.peak_identity import peak_checks


def check_head_holdout(data, splits, roster, keyer):
    """Check the new fitted head's positive and negative identities, accessions and physical peak hashes."""
    fitted = data / FIT
    keys = fitted / "conditional-keys.txt"
    model = json.loads((fitted / "model.json").read_text())
    if file_sha256(keys) != model["files"][keys.name]:
        raise ValueError("The PubChem correction's training-key receipt changed")
    seen = set(keys.read_text().splitlines())
    queries = {
        m: keyer.key(s) for cell in splits for m, s in cell.solution.items() if roster is None or m in roster
    }
    if set(queries.values()) & seen:
        raise ValueError("The PubChem correction was fitted on a scored structure or used it as a rival")
    orgpath = data / "validation/o-new"
    meta = json.loads((orgpath / "manifest.json").read_text())
    org = pd.read_parquet(orgpath / "molecules.parquet").set_index("molecule_id")
    if set(queries) - set(org.index):
        raise ValueError("This organizer validation includes a query without a verified external accession")
    if set(org.loc[list(queries), "inchikey14"]) & seen:
        raise ValueError("A deposited validation graph occurred in the PubChem correction fit")
    fit = signed_table(data / ROLES, "fit-scans.parquet", "roles.json")
    raw = pd.read_parquet(
        data / meta["reference_file"]["name"], columns=["accession", "ms2_mzs", "ms2_normalized_intensities"]
    )

    def physical(rows):
        frame = raw.iloc[sorted(set(rows))]
        return set(frame.accession), {
            v
            for r in frame.itertuples()
            if (v := peak_checks(r.ms2_mzs, r.ms2_normalized_intensities, minimum_fingerprint_peaks=1)[1])
            is not None
        }

    fa, fs = physical(fit.row)
    qa, qs = physical(i for group in org.loc[list(queries), "spectrum_rows"] for i in group)
    if fa & qa or fs & qs:
        raise ValueError("A scored acquisition was used to fit the PubChem correction")
