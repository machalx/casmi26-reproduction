"""Exact blocked probabilistic Tanimoto search of the permitted core."""

from collections.abc import Iterator, Mapping, Sequence
from hashlib import sha256

import numpy as np
import torch

from src.candidates.catalog_fingerprints import CatalogFingerprints
from src.candidates.datamodels import MassEvidence
from src.candidates.mass_evidence import mass_errors_ppm
from src.candidates.structure_index import StructureIndex
from src.common.datamodels import FrozenModel
from src.fingerprint.predictor import NetworkFingerprintPredictor


class CatalogProposal(FrozenModel):
    structure_key: str
    scorer_key: str
    smiles: str
    rank: int
    similarity: float | None
    mass_error_ppm: float


class CatalogFingerprintSearch:
    """Use the maximum similarity of each distinct scorer identity, with catalog order breaking exact ties."""

    def __init__(
        self, index: StructureIndex, catalog: CatalogFingerprints, predictor: NetworkFingerprintPredictor, budget: int
    ):
        self.index = index
        self.catalog = catalog
        self.predictor = predictor
        self.budget = budget
        self.known_keys = dict(zip(index.smiles[catalog.positions], catalog.scorer_keys.astype(str), strict=True))
        self.unique_rows = np.unique(catalog.scorer_keys, return_index=True)[1]

    def top(
        self, evidences: Sequence[MassEvidence], targets: Mapping[str, str]
    ) -> Iterator[tuple[list[CatalogProposal], int | None]]:
        """Yield proposals in query order and an optional diagnostic rank for a supplied scorer key."""
        for start in range(0, len(evidences), 16):
            chunk = evidences[start : start + 16]
            probabilities = [self._probabilities(evidence) for evidence in chunk]
            usable = [values for values in probabilities if values is not None]
            scores = iter(self._similarities(np.asarray(usable))) if usable else iter(())
            for evidence, probability in zip(chunk, probabilities, strict=True):
                if probability is None:
                    yield [], None
                    continue
                similarities = next(scores)
                order = np.argsort(-similarities, kind="stable")
                seen: set[bytes] = set()
                proposals = []
                for row in order:
                    key = self.catalog.scorer_keys[row]
                    if key not in seen:
                        seen.add(key)
                        proposals.append(self._proposal(evidence, row, len(proposals) + 1, float(similarities[row])))
                        if len(proposals) == self.budget:
                            break
                target = targets.get(evidence.molecule_id)
                matching = np.flatnonzero(self.catalog.scorer_keys[order] == target.encode()) if target else []
                rank = len(np.unique(self.catalog.scorer_keys[order[: matching[0]]])) + 1 if len(matching) else None
                yield proposals, rank

    def random(self, evidence: MassEvidence, seed: int) -> Iterator[CatalogProposal]:
        """Draw scorer identities without replacement in reproducible order for each query."""
        query_seed = int.from_bytes(sha256(evidence.molecule_id.encode()).digest()[:8], "little")
        rng = np.random.default_rng([seed, query_seed])
        for rank, row in enumerate(rng.permutation(self.unique_rows), start=1):
            yield self._proposal(evidence, row, rank, None)

    def _proposal(self, evidence: MassEvidence, row: int, rank: int, similarity: float | None) -> CatalogProposal:
        position = self.catalog.positions[row]
        return CatalogProposal(
            structure_key=self.index.keys[position],
            scorer_key=self.catalog.scorer_keys[row].decode(),
            smiles=self.index.smiles[position],
            rank=rank,
            similarity=similarity,
            mass_error_ppm=float(np.median(mass_errors_ppm(evidence, self.index.masses[position]))),
        )

    def _probabilities(self, evidence: MassEvidence) -> np.ndarray | None:
        allowed = self.predictor.network.config.adducts
        spectra = tuple(spectrum for spectrum in evidence.spectra if spectrum.adduct in allowed and len(spectrum.mzs))
        return self.predictor.predict(spectra).mean(axis=0) if spectra else None

    def _similarities(self, probabilities: np.ndarray) -> np.ndarray:
        """All query scores in catalog order, using sparse matrix multiplication with binary Morgan bits."""
        catalog = self.catalog
        count = len(catalog.positions)
        device = self.predictor.device
        p = torch.as_tensor(probabilities.T.copy(), dtype=torch.float64, device=device)
        sums = p.sum(dim=0)
        output = np.empty((len(probabilities), count), dtype=np.float64)
        with torch.inference_mode():
            for start in range(0, count, 16384):
                end = min(start + 16384, count)
                first, last = catalog.offsets[start], catalog.offsets[end]
                offsets = torch.as_tensor(catalog.offsets[start : end + 1] - first, dtype=torch.int32, device=device)
                bits = torch.as_tensor(catalog.bits[first:last], dtype=torch.int32, device=device)
                sparse = torch.sparse_csr_tensor(
                    offsets,
                    bits,
                    torch.ones(last - first, dtype=p.dtype, device=device),
                    size=(end - start, catalog.size),
                    device=device,
                    check_invariants=False,
                )
                shared = torch.sparse.mm(sparse, p)
                either = (offsets[1:] - offsets[:-1])[:, None] + sums - shared
                scores = torch.where(either > 0, shared / either, 0.0)
                output[:, start:end] = scores.cpu().numpy().T
        return output
