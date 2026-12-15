"""Zero-retrain atom-level peak-residual attribution `r(v)` and unexplained measured peaks `Δm_unexp`."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from pydantic import ConfigDict, Field

from src.chem.structure_fragments import CHARGE_CARRIER
from src.common.datamodels import FrozenModel
from src.forward.candidate_features import CandidateFeatures, fragment_element_counts
from src.forward.datamodels import GENERATOR_ADDUCTS, MatchConfig, SpectrumCondition
from src.forward.ensemble_predictor import MeanSpectrumPredictor, supporting_member_indices
from src.forward.forward_scorer import condition_scan_weights, spectrum_condition
from src.forward.fragment_channels import LOSS_ELEMENTS, ChannelGrid, channel_grid
from src.forward.match_score import MeasuredPeaks, peak_assignment
from src.forward.network import EncodedFragments, generator_batch
from src.forward.predictor import FragmentGeneratorPredictor, _padded_channel_valid, passes
from src.spectra.datamodels import Spectrum

_DIRECT_ADDUCTS = frozenset(GENERATOR_ADDUCTS)
DEFAULT_ATTRIBUTION_EPS = 1e-3
DEFAULT_UNEXPLAINED_Q_MIN = 0.02
DEFAULT_UNEXPLAINED_P_MAX = 0.01
DEFAULT_TOP_UNEXPLAINED = 3
DEFAULT_UNEXPLAINED_MERGE_DA = 0.01


class UnexplainedPeak(FrozenModel):
    """One unexplained measured fragment peak (`q_k > 0.02`, `P_k < 0.01`) for repair prioritization."""

    mz: float
    neutral_loss: float
    measured_share: float
    predicted_share: float
    weighted_share: float
    adduct: str
    carrier_mass: float
    spectrum_id: str


class AtomAttribution(FrozenModel):
    """Per-atom spectral support, hallucination, normalized ratio `r(v)`, and top unexplained peaks."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    smiles: str
    atom_count: int
    m_bhatt: float
    pred_prec: float
    sup: np.ndarray  # [N_atoms] float64, sum(sup) == m_bhatt
    hal: np.ndarray  # [N_atoms] float64, sum(hal) == 1 - pred_prec
    r: np.ndarray  # [N_atoms] float64 in (0, 1): (sup + eps) / (sup + hal + 2*eps)
    atom_error: np.ndarray  # [N_atoms] float64 in (0, 1): 1 - r
    unexplained_peaks: tuple[UnexplainedPeak, ...] = Field(default_factory=tuple)
    n_voting_scans: int = 0


class _ChannelVector(FrozenModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    rounded_mzs: np.ndarray  # [N_pos] float64
    shares: np.ndarray  # [N_pos] float64 summing to 1.0
    frag_indices: np.ndarray  # [N_pos] int64 in [0, F)


def _predictors_of(
    predictor: FragmentGeneratorPredictor | MeanSpectrumPredictor | Sequence[FragmentGeneratorPredictor],
) -> tuple[FragmentGeneratorPredictor, ...]:
    if isinstance(predictor, FragmentGeneratorPredictor):
        return (predictor,)
    if isinstance(predictor, MeanSpectrumPredictor):
        return tuple(predictor.members)
    members = tuple(predictor)
    if not members:
        raise ValueError("AtomResidualAttributor requires at least one FragmentGeneratorPredictor")
    return members


def _merge_unexplained_peaks(
    raw_peaks: Sequence[UnexplainedPeak],
    *,
    top_k: int,
    merge_da: float,
) -> tuple[UnexplainedPeak, ...]:
    """Merge duplicate unexplained peaks across scans within `merge_da` per adduct and keep top-`top_k`."""
    if not raw_peaks or top_k <= 0:
        return ()
    ordered = sorted(raw_peaks, key=lambda p: (-p.weighted_share, -p.measured_share, p.mz, p.adduct))
    merged: list[UnexplainedPeak] = []
    for peak in ordered:
        matched_idx: int | None = None
        for idx, existing in enumerate(merged):
            if existing.adduct == peak.adduct and abs(existing.mz - peak.mz) <= merge_da:
                matched_idx = idx
                break
        if matched_idx is None:
            merged.append(peak)
        else:
            prev = merged[matched_idx]
            merged[matched_idx] = UnexplainedPeak(
                mz=prev.mz,
                neutral_loss=prev.neutral_loss,
                measured_share=max(prev.measured_share, peak.measured_share),
                predicted_share=min(prev.predicted_share, peak.predicted_share),
                weighted_share=prev.weighted_share + peak.weighted_share,
                adduct=prev.adduct,
                carrier_mass=prev.carrier_mass,
                spectrum_id=prev.spectrum_id,
            )
    merged.sort(key=lambda p: (-p.weighted_share, -p.measured_share, p.mz, p.adduct))
    return tuple(merged[:top_k])


class AtomResidualAttributor:
    """Zero-retrain atom-level peak-residual attribution `r(v)` + `Δm_unexp` using loaded FG predictors."""

    def __init__(
        self,
        predictor: FragmentGeneratorPredictor | MeanSpectrumPredictor | Sequence[FragmentGeneratorPredictor],
        config: MatchConfig | None = None,
        *,
        epsilon: float = DEFAULT_ATTRIBUTION_EPS,
        unexplained_q_min: float = DEFAULT_UNEXPLAINED_Q_MIN,
        unexplained_p_max: float = DEFAULT_UNEXPLAINED_P_MAX,
        top_unexplained: int = DEFAULT_TOP_UNEXPLAINED,
        unexplained_merge_da: float = DEFAULT_UNEXPLAINED_MERGE_DA,
        mz_decimals: int = 5,
    ):
        if epsilon <= 0.0:
            raise ValueError(f"epsilon must be positive, got {epsilon!r}")
        self.members = _predictors_of(predictor)
        if len({member.network.config.max_bonds for member in self.members}) != 1:
            raise ValueError("all ensemble members must share the same max_bonds to attribute onto one fragment set")
        self.member_adducts = tuple(
            tuple(getattr(member, "adducts", member.network.config.adducts)) for member in self.members
        )
        # Default locks the S109 fallback contract: nondirect_condition_weight=0.0, peak_weight_cap=None.
        self.config = (
            config if config is not None else MatchConfig(nondirect_condition_weight=0.0, peak_weight_cap=None)
        )
        self.epsilon = float(epsilon)
        self.unexplained_q_min = float(unexplained_q_min)
        self.unexplained_p_max = float(unexplained_p_max)
        self.top_unexplained = int(top_unexplained)
        self.unexplained_merge_da = float(unexplained_merge_da)
        self.mz_decimals = int(mz_decimals)

    def _supports(self, condition: SpectrumCondition) -> bool:
        return bool(supporting_member_indices(self.member_adducts, condition.adduct))

    def _voting_entries(self, spectra: Sequence[Spectrum]) -> list[tuple[Spectrum, SpectrumCondition, MeasuredPeaks]]:
        voting: list[tuple[Spectrum, SpectrumCondition, MeasuredPeaks]] = []
        for spectrum in spectra:
            condition = spectrum_condition(spectrum)
            measured = MeasuredPeaks.of(spectrum, self.config)
            if self._supports(condition) and not measured.empty:
                voting.append((spectrum, condition, measured))
        if self.config.nondirect_condition_weight == 0.0 and any(
            condition.adduct in _DIRECT_ADDUCTS for _, condition, _ in voting
        ):
            voting = [entry for entry in voting if entry[1].adduct in _DIRECT_ADDUCTS]
        return voting

    @torch.no_grad()
    def _member_channel_vectors(
        self,
        member: FragmentGeneratorPredictor,
        features_by_uid: Sequence[CandidateFeatures | None],
        conditions: Sequence[SpectrumCondition],
    ) -> dict[tuple[int, int], _ChannelVector]:
        """Run `member.network.encode()` and `.shares()` directly, keeping per-fragment channel provenance."""
        supported = [(col, cond) for col, cond in enumerate(conditions) if member.supports(cond)]
        if not supported or not features_by_uid:
            return {}

        losses = member.network.config.channel_losses
        element_counts_by_uid: list[np.ndarray | None] = [
            fragment_element_counts(feat, LOSS_ELEMENTS) if (losses and feat is not None) else None
            for feat in features_by_uid
        ]

        by_adduct: dict[str, list[tuple[int, SpectrumCondition]]] = {}
        for col, cond in supported:
            by_adduct.setdefault(cond.adduct, []).append((col, cond))

        grids_by_adduct: dict[str, dict[int, ChannelGrid]] = {}
        work_by_adduct: dict[str, list[tuple[int, CandidateFeatures]]] = {}
        adduct_groups: dict[tuple[int, ...], list[str]] = {}

        for adduct in by_adduct:
            adduct_grids: dict[int, ChannelGrid] = {}
            work: list[tuple[int, CandidateFeatures]] = []
            for uid, feat in enumerate(features_by_uid):
                if feat is None:
                    continue
                grid = channel_grid(
                    feat.fragments,
                    adduct,
                    self.config.precursor_margin_below,
                    losses,
                    element_counts_by_uid[uid],
                )
                if grid is not None and grid.valid.any():
                    adduct_grids[uid] = grid
                    work.append((uid, feat))
            work.sort(key=lambda item: item[1].fragments.fragment_count)
            grids_by_adduct[adduct] = adduct_grids
            work_by_adduct[adduct] = work
            if work:
                signature = tuple(uid for uid, _ in work)
                adduct_groups.setdefault(signature, []).append(adduct)

        vectors: dict[tuple[int, int], _ChannelVector] = {}
        for group_adducts in adduct_groups.values():
            primary_adduct = group_adducts[0]
            canonical_work = work_by_adduct[primary_adduct]
            primary_grids_map = grids_by_adduct[primary_adduct]
            cond_width = len(member.condition_row(by_adduct[primary_adduct][0][1]))
            for chunk in passes(canonical_work):
                primary_grids = [primary_grids_map[uid] for uid, _ in chunk]
                batch = generator_batch(
                    [feat for _, feat in chunk],
                    [grid.valid for grid in primary_grids],
                    np.zeros((len(chunk), cond_width), dtype=np.float32),
                ).to(member.device)
                encoded = member.network.encode(batch)
                max_fragments = max(feat.fragments.fragment_count for _, feat in chunk)
                for adduct in group_adducts:
                    adduct_grids = (
                        primary_grids
                        if adduct == primary_adduct
                        else [grids_by_adduct[adduct][uid] for uid, _ in chunk]
                    )
                    if adduct == primary_adduct or all(
                        np.array_equal(a.valid, b.valid) for a, b in zip(adduct_grids, primary_grids, strict=True)
                    ):
                        adduct_encoded = encoded
                    else:
                        adduct_valid = _padded_channel_valid(adduct_grids, max_fragments).to(member.device)
                        adduct_encoded = EncodedFragments(
                            encoded.fragments,
                            encoded.cut,
                            adduct_valid,
                            encoded.graph_vector,
                            encoded.fragment_mask,
                            encoded.depth,
                        )
                    for col, cond in by_adduct[adduct]:
                        row = member.condition_row(cond)
                        cond_tensor = torch.from_numpy(np.stack([row] * len(chunk))).to(member.device)
                        shares_batch = member.network.shares(adduct_encoded, cond_tensor).exp().cpu().numpy()
                        for (uid, _), grid, cand_shares in zip(chunk, adduct_grids, shares_batch, strict=True):
                            _, width = grid.mzs.shape
                            flat_shares = np.asarray(cand_shares[: grid.mzs.size], dtype=np.float64)
                            keep = flat_shares > 0.0
                            if not keep.any():
                                continue
                            pos_shares = flat_shares[keep]
                            total = float(pos_shares.sum())
                            if total <= 0.0:
                                continue
                            pos_shares = pos_shares / total
                            flat_mzs = np.round(np.asarray(grid.mzs.ravel(), dtype=np.float64)[keep], self.mz_decimals)
                            frag_idx = np.flatnonzero(keep) // width
                            vectors[(uid, col)] = _ChannelVector(
                                rounded_mzs=flat_mzs,
                                shares=pos_shares,
                                frag_indices=frag_idx.astype(np.int64, copy=False),
                            )
        return vectors

    def attribute_batch(
        self,
        spectra: Sequence[Spectrum],
        structures: Sequence[str],
    ) -> list[AtomAttribution | None]:
        """Compute exact atom-level peak-residual attribution `r(v)` and `Δm_unexp` for each structure."""
        if not structures:
            return []
        voting = self._voting_entries(spectra)
        if not voting:
            return [None] * len(structures)

        conditions: list[SpectrumCondition] = []
        cond_pos: dict[SpectrumCondition, int] = {}
        for _, cond, _ in voting:
            if cond not in cond_pos:
                cond_pos[cond] = len(conditions)
                conditions.append(cond)

        weights, _ = condition_scan_weights(
            [cond for _, cond, _ in voting],
            [len(measured.mzs) for _, _, measured in voting],
            self.config,
        )

        # Deduplicate repeated SMILES while preserving caller order and atom indexing of each SMILES.
        unique_smiles: list[str] = []
        uid_of: dict[str, int] = {}
        for smiles in structures:
            if smiles not in uid_of:
                uid_of[smiles] = len(unique_smiles)
                unique_smiles.append(smiles)

        primary = self.members[0]
        features_by_uid: list[CandidateFeatures | None] = [primary.features(s) for s in unique_smiles]
        if len(self.members) > 1:
            shared = primary.known_features(unique_smiles)
            for other in self.members[1:]:
                other.add_features(shared)

        active_by_col = [supporting_member_indices(self.member_adducts, cond.adduct) for cond in conditions]
        member_vectors = [self._member_channel_vectors(member, features_by_uid, conditions) for member in self.members]

        unique_results: list[AtomAttribution | None] = [None] * len(unique_smiles)
        for uid, (smiles, feat) in enumerate(zip(unique_smiles, features_by_uid, strict=True)):
            if feat is None:
                continue
            atom_count = feat.graph.atom_count
            if atom_count <= 0:
                continue
            members_mat = feat.fragments.members.astype(np.float64)  # [F, N_atoms]
            frag_sizes = members_mat.sum(axis=1)
            if np.any(frag_sizes <= 0.0):
                safe_sizes = np.where(frag_sizes > 0.0, frag_sizes, 1.0)
                atom_distrib = members_mat / safe_sizes[:, None]
            else:
                atom_distrib = members_mat / frag_sizes[:, None]
            n_frag = feat.fragments.fragment_count

            sup = np.zeros(atom_count, dtype=np.float64)
            hal = np.zeros(atom_count, dtype=np.float64)
            m_bhatt = 0.0
            pred_prec = 0.0
            any_generated = False
            raw_unexplained: list[UnexplainedPeak] = []

            for scan_i, (spectrum, cond, measured) in enumerate(voting):
                w_scan = float(weights[scan_i])
                col = cond_pos[cond]
                active_vecs = [
                    member_vectors[m_idx][(uid, col)]
                    for m_idx in active_by_col[col]
                    if (uid, col) in member_vectors[m_idx]
                ]
                if not active_vecs:
                    # Preserve exact sum(hal) == 1 - pred_prec if a scan has no valid channels.
                    hal += w_scan / float(atom_count)
                    continue

                any_generated = True
                if len(active_vecs) == 1:
                    pos_mzs = active_vecs[0].rounded_mzs
                    pos_w = active_vecs[0].shares
                    pos_frag = active_vecs[0].frag_indices
                else:
                    scale = 1.0 / float(len(active_vecs))
                    pos_mzs = np.concatenate([v.rounded_mzs for v in active_vecs])
                    pos_w = np.concatenate([v.shares * scale for v in active_vecs])
                    pos_frag = np.concatenate([v.frag_indices for v in active_vecs])
                    w_sum = float(pos_w.sum())
                    if w_sum > 0.0:
                        pos_w = pos_w / w_sum

                assign = peak_assignment(pos_mzs, measured.mzs, self.config)
                landed_mask = assign >= 0
                n_peaks = len(measured.mzs)
                landed_p = np.bincount(assign[landed_mask], weights=pos_w[landed_mask], minlength=n_peaks)
                q = measured.shares

                m_scan = float(np.sqrt(q * landed_p).sum())
                prec_scan = float(landed_p.sum())

                frag_credit = np.zeros(n_frag, dtype=np.float64)
                if landed_mask.any():
                    k_idx = assign[landed_mask]
                    p_at_k = landed_p[k_idx]
                    factor = np.where(p_at_k > 0.0, np.sqrt(q[k_idx] / np.maximum(p_at_k, 1e-300)), 0.0)
                    ch_credit = pos_w[landed_mask] * factor
                    frag_credit = np.bincount(pos_frag[landed_mask], weights=ch_credit, minlength=n_frag)

                unlanded_mask = ~landed_mask
                frag_halluc = (
                    np.bincount(pos_frag[unlanded_mask], weights=pos_w[unlanded_mask], minlength=n_frag)
                    if unlanded_mask.any()
                    else np.zeros(n_frag, dtype=np.float64)
                )

                sup += w_scan * (frag_credit @ atom_distrib)
                hal += w_scan * (frag_halluc @ atom_distrib)
                m_bhatt += w_scan * m_scan
                pred_prec += w_scan * prec_scan

                unexp_idx = np.flatnonzero((q > self.unexplained_q_min) & (landed_p < self.unexplained_p_max))
                if len(unexp_idx):
                    carrier = float(CHARGE_CARRIER.get(spectrum.adduct, 0.0))
                    prec_mz = float(spectrum.precursor_mz)
                    for k in unexp_idx.tolist():
                        peak_mz = float(measured.mzs[k])
                        raw_unexplained.append(
                            UnexplainedPeak(
                                mz=peak_mz,
                                neutral_loss=prec_mz - peak_mz,
                                measured_share=float(q[k]),
                                predicted_share=float(landed_p[k]),
                                weighted_share=w_scan * float(q[k]),
                                adduct=spectrum.adduct,
                                carrier_mass=carrier,
                                spectrum_id=spectrum.spectrum_id,
                            )
                        )

            if not any_generated:
                continue

            eps = self.epsilon
            r = (sup + eps) / (sup + hal + 2.0 * eps)
            atom_error = 1.0 - r
            unique_results[uid] = AtomAttribution(
                smiles=smiles,
                atom_count=atom_count,
                m_bhatt=float(m_bhatt),
                pred_prec=float(pred_prec),
                sup=sup,
                hal=hal,
                r=r,
                atom_error=atom_error,
                unexplained_peaks=_merge_unexplained_peaks(
                    raw_unexplained,
                    top_k=self.top_unexplained,
                    merge_da=self.unexplained_merge_da,
                ),
                n_voting_scans=len(voting),
            )

        return [unique_results[uid_of[smiles]] for smiles in structures]

    def attribute_one(self, spectra: Sequence[Spectrum], smiles: str) -> AtomAttribution | None:
        """Convenience wrapper returning `AtomAttribution` for one candidate SMILES."""
        return self.attribute_batch(spectra, [smiles])[0]
