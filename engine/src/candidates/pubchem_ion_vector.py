"""Exchange up to 25 exclusively PubChem identities using a frozen correction to B's native query vector."""

from collections.abc import Sequence
from itertools import groupby
from pathlib import Path
from typing import Literal, NamedTuple

import numpy as np
import torch

from src.candidates.candidate_rule_set import CandidateRuleSet
from src.candidates.datamodels import MassEvidence, PooledCandidate, PoolGroupName
from src.chem.connectivity_key import ConnectivityKeyer
from src.common.content_hash import file_sha256
from src.round_trip_encoder.scorer import RoundTripScorer

Variant = Literal["shared", "ion"]
WEIGHTS_PATH = Path("models/pubchem_ion_vector/bpiv1/correction.npz")
WEIGHTS_SHA256 = "8d1baf1a77d59cf266be605f4ffdf888eb11271a1811fd7c420284de5d1dd62c"
NATIVE_NETWORK = "rte-1b-all-everything"
NATIVE_SHA256 = "0f40c3b0e79fa1efa7802ad836b8f4fed37fbeb7314996d65cd7f042d1060440"
EXCLUSIVE = frozenset({PoolGroupName.PUBCHEM})
DIRECT = frozenset({"[M+H]+", "[M-H]-"})
MAX_EXCHANGES = 25


class PubchemIonCorrection(NamedTuple):
    adducts: tuple[str, ...]
    temperature: float
    coefficients: np.ndarray

    @classmethod
    def load(cls, data: Path, variant: Variant, native_weights: Path):
        path = data / WEIGHTS_PATH
        if file_sha256(path) != WEIGHTS_SHA256 or file_sha256(native_weights) != NATIVE_SHA256:
            raise ValueError("The PubChem correction and native encoder must match the measured release")
        with np.load(path, allow_pickle=False) as archive:
            ions = tuple(archive["adducts"].tolist())
            coefficients = archive["joint"] if variant == "ion" else archive["common"]
            temperature = float(archive["temperature"])
        if (
            coefficients.shape != (1 + (len(ions) if variant == "ion" else 0), 256)
            or not np.isfinite(coefficients).all()
            or temperature != 0.05
        ):
            raise ValueError("Invalid PubChem native-vector correction")
        return cls(ions, temperature, coefficients)

    def applies(self, evidence: MassEvidence) -> bool:
        observed = {s.adduct for s in evidence.measured_spectra or evidence.spectra}
        return bool(observed) and not observed.intersection(DIRECT) and observed.issubset(self.adducts)

    def direction(self, vectors: np.ndarray, ions: Sequence[str]) -> np.ndarray:
        if len(vectors) != len(ions) or not len(ions) or not set(ions).issubset(self.adducts):
            raise ValueError("Native spectrum vectors do not align with the observed adducts")
        mixture = [1.0] if len(self.coefficients) == 1 else [1.0, *(ions.count(a) / len(ions) for a in self.adducts)]
        return vectors.mean(axis=0) / self.temperature + (np.asarray(mixture) @ self.coefficients).astype(np.float32)

    def scores(self, native: RoundTripScorer, evidence: MassEvidence, graphs: torch.Tensor) -> np.ndarray:
        if (
            tuple(native.network.config.reader.adducts) != self.adducts
            or native.network.config.identity_temperature != self.temperature
        ):
            raise ValueError("Incompatible PubChem correction and native spectrum reader")
        z = native.spectrum_vectors(evidence.spectra)
        if z is None:
            return np.full(len(graphs), np.nan)
        ions = [s.adduct for s in evidence.spectra if s.adduct in self.adducts]
        query = self.direction(z.detach().cpu().numpy(), ions)
        # Match the FP16 graph storage used to measure BPIV1. The native whole score keeps its original precision.
        values = graphs.detach().to(dtype=torch.float16).cpu().numpy().astype(np.float32)
        return values @ query


class PubchemIonWindow(NamedTuple):
    deposited: np.ndarray
    smiles: list[str]
    scores: np.ndarray
    native: np.ndarray
    mass_errors: np.ndarray

    def exchange(
        self, pool: list[PooledCandidate], evidence: MassEvidence, rules: CandidateRuleSet, keyer: ConnectivityKeyer
    ) -> tuple[list[PooledCandidate], list[PooledCandidate]]:
        """Keep all other sources and retained aliases, returning the old survivors and genuinely new graph rows."""
        canonical = [keyer.key(c.smiles) for c in pool]
        other = {k for k, c in zip(canonical, pool, strict=True) if c.groups != EXCLUSIVE}
        pubchem = {}
        deposited = {}
        for key, candidate in zip(canonical, pool, strict=True):
            deposited[candidate.structure_key] = key
            if key and PoolGroupName.PUBCHEM in candidate.groups:
                pubchem[key] = max(pubchem.get(key, -np.inf), candidate.tower_score or 0.0)
        ranked = sorted(pubchem.keys() - other, key=lambda key: (-pubchem[key], key))
        mutable = ranked[-MAX_EXCHANGES:]
        if not mutable:
            return pool, []
        free = set(mutable)
        fixed = (pubchem.keys() - free) | other
        finite = np.flatnonzero(np.isfinite(self.scores))
        ordered = finite[np.argsort(-self.scores[finite], kind="stable")]
        chosen = {}
        for _, positions in groupby(ordered, key=self.scores.__getitem__):
            tied = {}
            for i in positions:
                smiles = self.smiles[i]
                if rules.broken_rule(smiles, evidence) is not None:
                    continue
                key = keyer.key(smiles)
                if not key or key in fixed or key in chosen:
                    continue
                # A deposit can have a differently normalized representative from another source.
                raw = self.deposited[i]
                if raw in deposited and deposited[raw] != key:
                    continue
                tied.setdefault(key, i)
            for key in sorted(tied, key=lambda k: (k not in free, k)):
                i = tied[key]
                if self.deposited[i] in deposited and deposited[self.deposited[i]] != key:
                    continue
                deposited[self.deposited[i]] = key
                chosen[key] = i
                if len(chosen) == len(mutable):
                    break
            if len(chosen) == len(mutable):
                break
        retained = list(dict.fromkeys([*chosen, *mutable]))[: len(mutable)]
        lost = free - set(retained)
        if not lost:
            return pool, []
        added = []
        for key in retained:
            if key in free:
                continue
            i = chosen[key]
            added.append(
                PooledCandidate(
                    structure_key=str(self.deposited[i]),
                    smiles=self.smiles[i],
                    mass_error_ppm=float(self.mass_errors[i]),
                    tower_score=float(self.native[i]) or None,
                    groups=EXCLUSIVE,
                )
            )
        if len(added) != len(lost):
            raise ValueError("PubChem ion correction changed the distinct candidate budget")
        return [c for c, k in zip(pool, canonical, strict=True) if k not in lost], added
