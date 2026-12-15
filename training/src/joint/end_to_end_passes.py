
from typing import Any

import numpy as np
import torch

from src.joint.end_to_end_data import (
    EndToEndTuningData,
    GridReading,
    MeasuredSpectra,
    RecordArrays,
    StructureRows,
    generated_spectra,
    grid_adduct_of,
)
from src.joint.heads_network import MeasurementReadingTensors
from src.joint.network import GroupTensors, JointEncoderNetwork, SpectraTensors
from src.joint.rival_measures import separating_bit_rate, window_place

# Spectra, structures and groups a pass when measuring.
MEASURE_CHUNK = 4_096


def rival_share(values: np.ndarray) -> float | None:
    """The share of `values[1:]` below `values[0]`, a tie a half, over the finite rivals; None without one."""
    if not np.isfinite(values[0]):
        return None
    rivals = values[1:][np.isfinite(values[1:])]
    if not len(rivals):
        return None
    return float(((values[0] > rivals) + 0.5 * (values[0] == rivals)).mean())


class JointEncoderPasses:
    """A joint encoder's passes on `device`: what the trainer and the readings compute with it."""

    def __init__(self, network: JointEncoderNetwork, grid: GridReading, device: torch.device):
        self.network = network
        self.grid = grid
        self.device = device

    # ---- tensors ---------------------------------------------------------------------------------------------------

    def spectra(self, spectra: MeasuredSpectra) -> SpectraTensors:
        def on(array, dtype):
            return torch.as_tensor(np.asarray(array), dtype=dtype, device=self.device)

        return SpectraTensors(
            mzs=on(spectra.mzs, torch.float32),
            intensities=on(spectra.intensities, torch.float32),
            precursor_mzs=on(spectra.precursor_mzs, torch.float32),
            adduct_codes=on(spectra.adduct_codes, torch.long),
            conditions=on(spectra.conditions, torch.float32),
        )

    def read(
        self,
        spectra: MeasuredSpectra,
        slots: np.ndarray,
        adducts: np.ndarray,
        masses: np.ndarray,
        generated: bool,
    ) -> MeasurementReadingTensors:
        """The readings of groups whose spectra are `slots` (rows of `spectra`, -1 pads)."""
        groups = GroupTensors(
            slots=torch.as_tensor(slots, dtype=torch.long, device=self.device),
            adducts=torch.as_tensor(adducts, dtype=torch.long, device=self.device),
            neutral_masses=torch.as_tensor(masses, dtype=torch.float32, device=self.device),
            generated=torch.full((len(slots),), generated, dtype=torch.bool, device=self.device),
        )
        return self.network.read(self.spectra(spectra), groups)

    def read_measured(
        self, spectra: MeasuredSpectra, rows: np.ndarray, adducts: np.ndarray, masses: np.ndarray
    ) -> MeasurementReadingTensors:
        """The readings of measured groups whose spectra are `rows` [groups, k] of `spectra` (-1 pads)."""
        used = np.unique(rows[rows >= 0])
        slots = np.where(rows >= 0, np.searchsorted(used, np.maximum(rows, 0)), -1)
        return self.read(spectra.take(used), slots, adducts, masses, False)

    def structure_parts(self, structures: StructureRows, rows: np.ndarray) -> torch.Tensor:
        """The bits leg (`structure_parts`) of `rows` of `structures`."""
        bits, offsets = structures.bit_lists(rows)
        hidden = self.network.structure_hidden(
            torch.as_tensor(bits, device=self.device), torch.as_tensor(offsets, device=self.device)
        )
        features = torch.as_tensor(np.asarray(structures.features[rows]), dtype=torch.float32, device=self.device)
        return self.network.structure_parts(hidden, features)

    def legs(self, records: RecordArrays, record_rows: np.ndarray, grid_adducts: np.ndarray) -> torch.Tensor:
        """The generated vectors of records `record_rows` under grid adducts `grid_adducts` (each has a leg)."""
        spectra, slots = generated_spectra(records, record_rows, grid_adducts, self.grid)
        reader_adducts = np.asarray(self.grid.adduct_codes, dtype=np.int64)[grid_adducts]
        return self.read(spectra, slots, reader_adducts, records.neutral_masses[record_rows], True).vector

    # ---- the measurement -------------------------------------------------------------------------------------------

    @torch.no_grad()
    def readings(self, tuning: EndToEndTuningData) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Every tuning group's reading: the vectors [groups, 256], the bit probabilities and the Fingerprint
        Selector's weighted logits [groups, 4,096] (float32)."""
        groups = tuning.groups
        width = int(np.diff(groups.group_offsets).max()) if len(groups) else 1
        vectors, probabilities, weighted = [], [], []
        for start in range(0, len(groups), 512):
            chunk = np.arange(start, min(start + 512, len(groups)))
            rows = np.full((len(chunk), width), -1, dtype=np.int64)
            for position, group in enumerate(chunk):
                own = groups.group_spectra[groups.group_offsets[group] : groups.group_offsets[group + 1]]
                rows[position, : len(own)] = own
            reading = self.read_measured(tuning.spectra, rows, groups.adducts[chunk], groups.neutral_masses[chunk])
            vectors.append(reading.vector.cpu().numpy())
            probabilities.append(torch.sigmoid(reading.bit_logits).cpu().numpy())
            weighted.append((reading.bit_gains * reading.bit_logits).cpu().numpy())
        return np.concatenate(vectors), np.concatenate(probabilities), np.concatenate(weighted)

    @torch.no_grad()
    def candidate_vectors(self, tuning: EndToEndTuningData) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """For every tuning structure: the bits-only vector [rows, 256]; for each grid adduct the generated vector
        and the fused vector [rows, adducts, 256] (the fused one with the learned vector where there is no leg, the
        generated one NaN there); and the fused vector with no leg [rows, 256]."""
        network, count = self.network, len(tuning.structures)
        adducts = len(self.grid.adduct_codes)
        width = network.config.heads.width
        bits_only = np.zeros((count, width), dtype=np.float32)
        no_leg = np.zeros((count, width), dtype=np.float32)
        generated = np.full((count, adducts, width), np.nan, dtype=np.float32)
        fused = np.zeros((count, adducts, width), dtype=np.float32)
        for start in range(0, count, MEASURE_CHUNK):
            rows = np.arange(start, min(start + MEASURE_CHUNK, count))
            parts = self.structure_parts(tuning.structures, rows)
            bits_only[rows] = network.bits_vectors(parts).cpu().numpy()
            empty = torch.zeros((len(rows), width), device=self.device)
            no = torch.zeros(len(rows), dtype=torch.bool, device=self.device)
            no_leg[rows] = network.fused_vectors(parts, empty, no).cpu().numpy()
            record_rows = tuning.structures.record_rows[rows]
            for adduct in range(adducts):
                has = tuning.records.has_leg(record_rows, adduct)
                legs = torch.zeros((len(rows), width), device=self.device)
                if has.any():
                    legs[torch.as_tensor(has, device=self.device)] = self.legs(
                        tuning.records, record_rows[has], np.full(int(has.sum()), adduct)
                    )
                    generated[rows[has], adduct] = legs[torch.as_tensor(has, device=self.device)].cpu().numpy()
                fused[rows, adduct] = (
                    network.fused_vectors(parts, legs, torch.as_tensor(has, device=self.device)).cpu().numpy()
                )
        return bits_only, generated, fused, no_leg

    @torch.no_grad()
    def molecule_scores(self, tuning: EndToEndTuningData) -> dict[str, list[np.ndarray]]:
        """Each tuning molecule's candidates' scores (the true structure first), the mean over its groups: the
        fused, bits-only and generated-only cosines and the Fingerprint Selector; and each molecule's mean bit
        probabilities ("prediction") and mean reading vector ("vector")."""
        self.network.eval()
        vectors, probabilities, weighted = self.readings(tuning)
        bits_only, generated, fused, no_leg = self.candidate_vectors(tuning)
        groups = tuning.groups
        grid_adducts = grid_adduct_of(groups.adducts, self.grid)
        molecules = len(tuning.candidate_offsets) - 1
        found: dict[str, list] = {k: [] for k in ("fused", "bits", "generated", "selector", "prediction", "vector")}
        group_starts = np.searchsorted(groups.owners, np.arange(molecules), side="left")
        group_ends = np.searchsorted(groups.owners, np.arange(molecules), side="right")
        for molecule in range(molecules):
            rows = tuning.candidate_rows[tuning.candidate_offsets[molecule] : tuning.candidate_offsets[molecule + 1]]
            own_groups = np.arange(group_starts[molecule], group_ends[molecule])
            if not len(own_groups):
                for key in found:
                    found[key].append(None)
                continue
            flat, offsets = tuning.structures.bit_lists(rows)
            owner_of_bit = np.repeat(np.arange(len(rows)), np.diff(offsets))
            sums = {key: np.zeros(len(rows)) for key in ("fused", "bits", "selector")}
            generated_sum, generated_count = np.zeros(len(rows)), 0
            for group in own_groups:
                v = vectors[group]
                adduct = grid_adducts[group]
                sums["bits"] += bits_only[rows] @ v
                sums["fused"] += (fused[rows, adduct] if adduct >= 0 else no_leg[rows]) @ v
                sums["selector"] += np.bincount(owner_of_bit, weights=weighted[group][flat], minlength=len(rows))
                if adduct >= 0:
                    generated_sum = generated_sum + generated[rows, adduct] @ v
                    generated_count += 1
            count = len(own_groups)
            found["fused"].append(sums["fused"] / count)
            found["bits"].append(sums["bits"] / count)
            found["selector"].append(sums["selector"] / count)
            found["generated"].append(generated_sum / generated_count if generated_count else None)
            found["prediction"].append(probabilities[own_groups].mean(axis=0))
            found["vector"].append(vectors[own_groups].mean(axis=0))
        self.network.train()
        return found

    @torch.no_grad()
    def measure(self, tuning: EndToEndTuningData) -> dict[str, Any]:
        """Section 6's measures on the tuning molecules: the rival rates by score and cell, the separating-bit rate,
        and the window rank."""
        scores = self.molecule_scores(tuning)
        size = self.network.config.heads.fingerprint_size
        by_cell: dict[str, dict[str, list[float]]] = {}
        separating: dict[str, list[float]] = {}
        for molecule, cell in enumerate(tuning.cells):
            rows = tuning.candidate_rows[tuning.candidate_offsets[molecule] : tuning.candidate_offsets[molecule + 1]]
            if len(rows) < 2 or scores["fused"][molecule] is None:
                continue
            own = by_cell.setdefault(cell, {"fused": [], "bits": [], "generated": [], "selector": []})
            for name in own:
                values = scores[name][molecule]
                rate = rival_share(np.asarray(values, dtype=float)) if values is not None else None
                if rate is not None:
                    own[name].append(rate)
            bits = tuning.structures.dense_bits(rows, size).astype(bool)
            rate = separating_bit_rate(scores["prediction"][molecule], bits[0], bits[1:])
            if rate is not None:
                separating.setdefault(cell, []).append(rate)
        names = ("fused", "bits", "generated", "selector")
        everything = {name: [v for cell in by_cell.values() for v in cell[name]] for name in names}
        all_separating = [v for values in separating.values() for v in values]
        reciprocal, in_300 = self.window_ranks(tuning, scores["vector"])
        return {
            "rival_rate": float(np.mean(everything["fused"])) if everything["fused"] else float("nan"),
            "rival_rates": {name: float(np.mean(v)) if v else float("nan") for name, v in everything.items()},
            "rival_rates_by_cell": {
                cell: {name: float(np.mean(v)) if v else float("nan") for name, v in own.items()}
                for cell, own in by_cell.items()
            },
            "separating_bit_rate": float(np.mean(all_separating)) if all_separating else float("nan"),
            "separating_bit_rate_by_cell": {cell: float(np.mean(v)) for cell, v in separating.items()},
            "window_reciprocal_rank": float(np.mean(reciprocal)) if reciprocal else float("nan"),
            "window_in_300": float(np.mean(in_300)) if in_300 else float("nan"),
            "window_molecules": len(reciprocal),
        }

    def window_ranks(self, tuning: EndToEndTuningData, molecule_vectors: list) -> tuple[list[float], list[float]]:
        """The true structure's place among its window by the bits-only cosine with the molecule's mean reading
        vector: reciprocal ranks (0 past 25) and whether it is in the first 300."""
        reciprocal, in_300 = [], []
        if not len(tuning.window_molecules):
            return reciprocal, in_300
        network = self.network
        self.network.eval()
        for position, molecule in enumerate(tuning.window_molecules):
            vector = molecule_vectors[int(molecule)]
            if vector is None:
                continue
            rows = tuning.window_rows[tuning.window_offsets[position] : tuning.window_offsets[position + 1]]
            values = []
            for start in range(0, len(rows), 65_536):
                part = rows[start : start + 65_536]
                vectors = network.bits_vectors(self.structure_parts(tuning.window_structures, part))
                values.append((vectors @ torch.as_tensor(vector, device=self.device)).cpu().numpy())
            found = np.concatenate(values)
            place = window_place(float(found[0]), found[1:])
            reciprocal.append(1.0 / place if place <= 25 else 0.0)
            in_300.append(float(place <= 300))
        self.network.train()
        return reciprocal, in_300
