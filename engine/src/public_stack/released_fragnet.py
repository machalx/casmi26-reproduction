"""CPU inference for the openly trained Özer v4b fragment likelihood tables and ranking head."""

import hashlib
import importlib
import sys
from collections.abc import Sequence
from functools import lru_cache
from importlib.machinery import ModuleSpec
from importlib.util import module_from_spec
from pathlib import Path

import lightgbm as lgb
import numpy as np

from src.spectra.datamodels import Spectrum

FRAGNET_DIRECTORY = Path("models/fragnet/v4b")
FRAGNET_FILES = (
    "chem.py",
    "spectra.py",
    "frag.py",
    "fragnet.py",
    "rank_context.py",
    "stageA.npz",
    "stageB.txt",
    "LICENSE",
)


@lru_cache(maxsize=4)
def _modules(folder):
    # Register a private package for relative imports and Numba caches. A and B may share one Python process.
    name = "_casmi26_fragnet_" + hashlib.sha256(str(folder).encode()).hexdigest()[:16]
    spec = ModuleSpec(name, loader=None, is_package=True)
    spec.submodule_search_locations = [str(folder)]
    sys.modules[name] = module_from_spec(spec)
    return importlib.import_module(name + ".fragnet"), importlib.import_module(name + ".spectra").clean_peaks


class ReleasedFragnet:
    def __init__(self, data_dir: Path):
        folder = (data_dir / FRAGNET_DIRECTORY).resolve()
        self.fragment, self.clean = _modules(folder)
        self.stage_a = self.fragment.StageA(str(folder / "stageA.npz"))
        self.stage_b = lgb.Booster(model_file=str(folder / "stageB.txt"))
        if self.stage_b.feature_name() != self.fragment.BNAMES:
            raise ValueError("The fragnet weights and feature layout differ")
        self.record = lru_cache(maxsize=1024)(self.fragment.mol_record)

    def prepared_scans(self, spectra):
        prepared = []
        for scan in spectra:
            mz, intensity = self.clean(
                np.asarray(scan.mzs, dtype=float),
                np.asarray(scan.intensities, dtype=float),
                scan.precursor_mz,
                0.001,
                512,
                2.0,
            )
            energies = scan.acquisition.collision_energies_ev
            prepared.append(
                {
                    "mz": mz,
                    "it": intensity,
                    "prec": scan.precursor_mz,
                    "adduct": scan.adduct,
                    "mode": 1 if scan.adduct.endswith("+") else -1,
                    "ce": np.mean(energies) if energies else np.nan,
                }
            )
        return prepared

    def scores(self, smiles: Sequence[str], spectra: Sequence[Spectrum]) -> np.ndarray:
        """Mean per-scan scores. Compute the published slate-relative features over every supported candidate."""
        peaks = self.fragment.peaks_of(self.prepared_scans(spectra))
        scores = np.full(len(smiles), np.nan)
        records = [self.record(s) for s in smiles]
        keep = [i for i, rec in enumerate(records) if rec is not None]
        if peaks is None or not keep:
            return scores
        evidence = self.fragment.score_cands(self.stage_a, [records[i] for i in keep], peaks)
        by_scan = [
            self.stage_b.predict(self.fragment.stageB_features(evidence[:, i, :]).astype(np.float32), num_threads=1)
            for i in range(peaks["S"])
        ]
        scores[keep] = np.mean(by_scan, axis=0)
        return scores
