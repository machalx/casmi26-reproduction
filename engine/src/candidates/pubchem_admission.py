"""A fixed-width PubChem shortlist shared by B serving and archived-window validation."""

from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from rdkit import Chem, rdBase

from src.candidates.datamodels import MassEvidence, PubchemAdmission
from src.candidates.natural_source_index import NaturalSourceIndex
from src.chem.adduct import HYDROGEN
from src.chem.connectivity_key import ConnectivityKeyer
from src.chem.fragment_carriers import carriers
from src.chem.structure_fragments import two_bond_piece_masses
from src.common.content_hash import file_sha256
from src.forward.fragment_alignment import scan_targets
from src.forward.fragment_image import ResidualImageRanker, mass_residual_image
from src.spectra.peak_identity import distinct_acquisitions

IMAGE_WEIGHTS = Path("models/pubchem_admission/bmap2-v1/image.pt")
IMAGE_SHA256 = "8ca005240f29931352b12da2179b2d073655e010638b4b70fa54e3886537d2bf"
BUDGET = 500


class Admission(NamedTuple):
    rte: list[int]
    image: list[int]
    source: list[int]
    fill: list[int]

    @property
    def places(self) -> list[int]:
        return self.rte + self.image + self.source + self.fill


def admit_window(
    mode: PubchemAdmission,
    primary_order: Iterable[int],
    native_order: Sequence[int],
    smiles: Sequence[str],
    key: Callable[[str], str | None],
    image_order: Iterable[int] = (),
    source_order: Iterable[int] = (),
) -> Admission:
    """Use a connectivity once, retaining the representative from the earliest eligible list."""
    seen: set[str] = set()

    def take(order: Iterable[int], limit: int) -> list[int]:
        selected = []
        if limit <= 0:
            return selected
        for place in order:
            name = key(smiles[place])
            if name is None or name in seen:
                continue
            seen.add(name)
            selected.append(int(place))
            if len(selected) == limit:
                break
        return selected

    if mode == "rte500":
        primary = take(primary_order, BUDGET)
        return Admission(primary, [], [], take(native_order, BUDGET - len(primary)))
    rte = take(primary_order, 200)
    image = take(image_order, 200)
    source = take(source_order, 100)
    return Admission(rte, image, source, take(native_order, BUDGET - len(rte) - len(image) - len(source)))


def supported_image_order(scores: np.ndarray, native_order: Sequence[int], rows: np.ndarray) -> np.ndarray:
    """Only finite native and image scores can contribute on the original RTE group-score scale."""
    eligible = np.asarray(native_order, dtype=np.intp)
    eligible = eligible[np.isfinite(scores[eligible])]
    return eligible[np.lexsort((rows[eligible], -scores[eligible]))]


def fragment_masses(smiles: str) -> np.ndarray:
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or not molecule.GetNumAtoms():
        return np.empty(0)
    _, _, masses = two_bond_piece_masses(molecule)
    return np.unique(masses)


class WindowImageScorer:
    """Evaluate the frozen BMAP2 CNN from physical spectra and sorted two-bond fragment masses."""

    def __init__(self, path: Path):
        if file_sha256(path) != IMAGE_SHA256:
            raise ValueError(f"fragment-image weights do not match BMAP2: {path}")
        self.network = ResidualImageRanker()
        self.network.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        self.network.eval()

    @torch.inference_mode()
    def scores(self, evidence: MassEvidence, smiles: Sequence[str]) -> np.ndarray:
        views = []
        for scan in distinct_acquisitions(evidence.measured_spectra):
            offsets = carriers(scan.adduct, -1 if scan.adduct.endswith("-") else 1)
            targets = scan_targets(scan.mzs, scan.intensities, scan.precursor_mz, offsets)
            mzs = targets.neutrals[:, 0] + (offsets[0] - 2 * HYDROGEN)
            views.append((targets, mzs))
        if not any(len(mzs) for _, mzs in views):
            return np.full(len(smiles), np.nan)
        scores = np.empty(len(smiles), dtype=np.float32)
        for start in range(0, len(smiles), 128):
            masses = [fragment_masses(s) for s in smiles[start : start + 128]]
            images = np.stack(
                [mass_residual_image(values, targets, mzs) for values in masses for targets, mzs in views]
            )
            parts = [
                self.network(torch.from_numpy(images[i : i + 512, None]) * 32).flatten().numpy()
                for i in range(0, len(images), 512)
            ]
            scores[start : start + len(masses)] = np.concatenate(parts).reshape(-1, len(views)).mean(axis=1)
        return scores


class PubchemWindowAdmission:
    """Apply the configured quota without changing the score a selected candidate carries into B."""

    def __init__(self, mode: PubchemAdmission, data_dir: Path, keyer: ConnectivityKeyer):
        self.mode = mode
        self.keyer = keyer
        self.image = None
        self.source = None
        if mode == "rte200-image200-source100":
            self.image = WindowImageScorer(data_dir / IMAGE_WEIGHTS)
            self.source = NaturalSourceIndex.load(data_dir)

    def select(
        self,
        evidence: MassEvidence,
        primary_order: list[int],
        native_order: list[int],
        smiles: list[str],
        keys: np.ndarray,
        rows: np.ndarray | None,
    ) -> list[int]:
        image_order = ()
        source_order = ()
        if self.image is not None and len(native_order) > 200:
            if rows is None:
                raise ValueError("the fragment-image quota needs PubChem's stable table row IDs")
            image_order = supported_image_order(self.image.scores(evidence, smiles), native_order, rows)
            source_order = (place for place in native_order if self.source.contains_deposited(str(keys[place])))
        return admit_window(
            self.mode, primary_order, native_order, smiles, self.keyer.key, image_order, source_order
        ).places
