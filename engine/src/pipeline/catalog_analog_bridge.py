
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Collection, Sequence
from typing import Literal, Self

import numpy as np
import torch
from pydantic import ConfigDict, Field, field_validator, model_validator

from src.candidates.datamodels import Candidate, MassEvidence
from src.candidates.fragment_explanation import FragmentExplanationScorer
from src.chem.connectivity_key import ConnectivityKeyer
from src.chem.fingerprint import StructureFingerprinter
from src.chem.mass import exact_mass
from src.common.datamodels import FrozenModel
from src.decoder.analog_bank import formula_arrays_of
from src.decoder.base import BaseStructureWriter
from src.decoder.datamodels import AnalogStreamConfig, CatalogAnalogOverride
from src.decoder.ensemble import EnsembleStructureWriter
from src.forward.ensemble_predictor import MeanSpectrumPredictor
from src.forward.forward_scorer import ForwardMatchScorer
from src.forward.predictor import FragmentFeatureCache, FragmentGeneratorPredictor
from src.graph.network import GraphEncoderNetwork
from src.joint.graph_vectors import GraphRepresenter, graph_of
from src.round_trip_encoder.scorer import RoundTripScorer

CatalogAnalogSource = Literal["database", "pubchem", "edits"]
CatalogAnalogMode = Literal["cat_rte", "cat_dual_fg"]

_DEFAULT_CACHE_LIMIT = 4096


class CatalogAnalogBridgeConfig(FrozenModel):
    """Opt-in Catalog-Before-Writer bridge overriding the writer's Path-2 (`source_id=1`) catalog analog slots.

    Default `None` on `PipelineProfile` leaves every existing profile and settings fingerprint bit-identical.
    """

    top_k: int = Field(default=4, ge=1, le=32)
    sources: tuple[CatalogAnalogSource, ...] = ("database", "pubchem")
    mode: CatalogAnalogMode = "cat_dual_fg"
    fallback_to_bank: bool = True
    # Optional cap on how many top RTE catalog candidates are FG-scored in `cat_dual_fg` mode before selecting `top_k`
    # (`None` scores every distinct catalog candidate; `FragmentGeneratorPredictor._generated` caches them for
    # `pool/fragment-judge` with zero duplicate forward passes).
    fg_shortlist: int | None = Field(default=None, ge=1)
    # Optional explicit fragment-generator release providing `GraphEncoderNetwork` when the active `fragment_judge`

    graph_network: str | None = None
    # Opt-in hybrid Path-2 slot split: reserve this many of `analog_config.catalog_top_k` slots for cross-mass NP bank
    # homologs (`formula_deltas=True`) via `BankAnalogRetriever`'s connectivity-deduplicated fallback. Requires
    # `fallback_to_bank=True`. None preserves exact existing `top_k` behavior.
    reserve_bank_slots: int | None = Field(default=None, ge=0, le=32)
    # Opt-in RTE cosine quality gate (`mean_s(E_s · E_c) >= min_override_cosine`) on catalog override candidates so
    # weak same-mass decoys yield their Path-2 slots to high-cosine NP bank homologs. None disables gating.
    min_override_cosine: float | None = Field(default=None, ge=-1.0, le=1.0)
    # Opt-in per-source cap when selecting across multiple sources (`database`, `pubchem`, `edits`). None = uncapped.
    max_per_source: int | None = Field(default=None, ge=1)

    @field_validator("sources")
    @classmethod
    def _non_empty_unique_sources(cls, value: tuple[CatalogAnalogSource, ...]) -> tuple[CatalogAnalogSource, ...]:
        if not value:
            raise ValueError(
                "catalog_analog_bridge.sources must name at least one source ('database', 'pubchem', or 'edits')"
            )
        return tuple(dict.fromkeys(value))

    @model_validator(mode="after")
    def _hybrid_requires_bank_fallback(self) -> Self:
        if self.reserve_bank_slots is not None and self.reserve_bank_slots > 0 and not self.fallback_to_bank:
            raise ValueError("catalog_analog_bridge.reserve_bank_slots > 0 requires fallback_to_bank=True")
        return self


def writer_analog_stream_config(writer: BaseStructureWriter) -> AnalogStreamConfig | None:
    """Return the active `AnalogStreamConfig` if `writer` (or any ensemble member) has a Path-2 analog retriever."""
    members = writer.members if isinstance(writer, EnsembleStructureWriter) else (writer,)
    for member in members:
        retriever = getattr(member, "analog_retriever", None)
        network = getattr(member, "network", None)
        cfg = getattr(getattr(network, "config", None), "analog_stream", None)
        if retriever is not None and cfg is not None and cfg.catalog_top_k > 0:
            return cfg
    return None


def graph_encoder_from_fragment_scorer(
    fragment_scorer: FragmentExplanationScorer | ForwardMatchScorer | None,
    *,
    member_names: Sequence[str] | None = None,
    expected_network: str | None = None,
) -> GraphEncoderNetwork | None:
    if not isinstance(fragment_scorer, ForwardMatchScorer):
        if expected_network is not None:
            raise ValueError(
                f"fragment_judge {type(fragment_scorer).__name__} cannot provide graph_encoder matching analog bank "
                f"graph_network {expected_network!r}; set catalog_analog_bridge.graph_network={expected_network!r}"
            )
        return None
    predictor = fragment_scorer.predictor
    if isinstance(predictor, FragmentGeneratorPredictor):
        members = (predictor,)
    elif isinstance(predictor, MeanSpectrumPredictor) and predictor.members:
        members = tuple(predictor.members)
    else:
        if expected_network is not None:
            raise ValueError(
                f"fragment_judge predictor {type(predictor).__name__} cannot provide graph_encoder matching analog "
                f"bank graph_network {expected_network!r}; set catalog_analog_bridge.graph_network={expected_network!r}"
            )
        return None
    if expected_network is not None and member_names is not None:
        for name, member in zip(member_names, members, strict=False):
            if name == expected_network:
                return member.network.graph_encoder
        raise ValueError(
            f"fragment_judge members {tuple(member_names)!r} do not include analog bank graph_network "
            f"{expected_network!r}; set catalog_analog_bridge.graph_network={expected_network!r}"
        )
    return members[0].network.graph_encoder


def _standardized(values: np.ndarray) -> np.ndarray:
    """Population z-score over finite entries; non-finite entries map to 0.0."""
    fin = np.isfinite(values)
    if not fin.any():
        return np.zeros(len(values), dtype=np.float64)
    mean = float(np.mean(values[fin]))
    std = float(np.std(values[fin]))
    scale = std if std > 1e-6 else 1.0
    return np.where(fin, (values - mean) / scale, 0.0)


class _EncodedCatalogItem(FrozenModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    morgan_packed: np.ndarray | None
    graph_vector: np.ndarray | None
    structure_vector: np.ndarray | None
    exact_mass: float
    heavy_atoms: np.ndarray | None
    hydrogens: int | None


class CatalogAnalogBridge:
    """Selects and encodes mass-window catalog scaffolds for the writer's Path-2 analog slots."""

    def __init__(
        self,
        config: CatalogAnalogBridgeConfig,
        connectivity_keyer: ConnectivityKeyer,
        structure_fingerprinter: StructureFingerprinter,
        *,
        rte_scorer: RoundTripScorer | None = None,
        graph_encoder: GraphEncoderNetwork | None = None,
        device: torch.device | None = None,
        cache_limit: int = _DEFAULT_CACHE_LIMIT,
        feature_cache: FragmentFeatureCache | None = None,
    ):
        self.config = config
        self.connectivity_keyer = connectivity_keyer
        self.structure_fingerprinter = structure_fingerprinter
        self.rte_scorer = rte_scorer
        self.device = device or torch.device("cpu")
        self._graph_representer = GraphRepresenter(graph_encoder, self.device) if graph_encoder is not None else None
        self._graph_dim = 3 * graph_encoder.config.width if graph_encoder is not None else 0
        self._cache_limit = max(int(cache_limit), 0)
        self._encoded_cache: OrderedDict[tuple[str, int, int, int, bool], _EncodedCatalogItem] = OrderedDict()
        self._feature_cache = feature_cache

    def build_override(
        self,
        evidence: MassEvidence,
        *,
        database_candidates: Sequence[Candidate],
        pubchem_candidates: Sequence[Candidate],
        edits_candidates: Sequence[Candidate] = (),
        analog_config: AnalogStreamConfig,
        fragment_scorer: FragmentExplanationScorer | ForwardMatchScorer | None = None,
        excluded_structure_keys: Collection[str] = (),
        excluded_connectivity_keys: Collection[str] = (),
        edit_candidates: Sequence[Candidate] = (),
        exclude_from_edits: bool = True,
    ) -> CatalogAnalogOverride:
        """Select top-`K` distinct-connectivity catalog structures and encode their Path-2 features."""
        available_slots = (
            analog_config.catalog_top_k
            if self.config.reserve_bank_slots is None
            else max(0, analog_config.catalog_top_k - self.config.reserve_bank_slots)
        )
        target_k = min(self.config.top_k, available_slots)
        if target_k <= 0:
            return CatalogAnalogOverride(
                smiles=(),
                connectivity_keys=(),
                structure_keys=(),
                exact_masses=np.zeros(0, dtype=np.float64),
                fallback_to_bank=self.config.fallback_to_bank,
            )

        excl_skeys = frozenset(excluded_structure_keys)
        excl_ckeys = frozenset(excluded_connectivity_keys)
        merged_edits = (*edits_candidates, *edit_candidates) if edit_candidates else edits_candidates
        limit, lazy_max_per_source = self._collection_bounds(evidence, target_k, fragment_scorer)
        pool = self._collect_catalog_candidates(
            database_candidates,
            pubchem_candidates,
            merged_edits,
            excl_skeys,
            excl_ckeys,
            exclude_from_edits=exclude_from_edits,
            limit=limit,
            max_per_source=lazy_max_per_source,
            target_k=target_k if lazy_max_per_source is not None else None,
        )
        if not pool:
            return CatalogAnalogOverride(
                smiles=(),
                connectivity_keys=(),
                structure_keys=(),
                exact_masses=np.zeros(0, dtype=np.float64),
                fallback_to_bank=self.config.fallback_to_bank,
            )

        selected = self._select_top_k(evidence, pool, target_k, fragment_scorer)
        if not selected:
            return CatalogAnalogOverride(
                smiles=(),
                connectivity_keys=(),
                structure_keys=(),
                exact_masses=np.zeros(0, dtype=np.float64),
                fallback_to_bank=self.config.fallback_to_bank,
            )
        return self._encode_selected(selected, analog_config)

    def _collection_bounds(
        self,
        evidence: MassEvidence,
        target_k: int,
        fragment_scorer: FragmentExplanationScorer | ForwardMatchScorer | None,
    ) -> tuple[int | None, int | None]:
        """Return `(distinct_key_limit, lazy_max_per_source)` for exact lazy connectivity-key collection."""
        uses_fg = self.config.mode == "cat_dual_fg" and fragment_scorer is not None and bool(evidence.spectra)
        if uses_fg:
            if self.config.fg_shortlist is not None:
                return self.config.fg_shortlist, None
            return None, None
        if self.config.min_override_cosine is not None:
            return max(target_k * 4, 16), None
        if self.config.max_per_source is not None:
            return None, self.config.max_per_source
        return target_k, None

    def _collect_catalog_candidates(
        self,
        database_candidates: Sequence[Candidate],
        pubchem_candidates: Sequence[Candidate],
        edits_candidates: Sequence[Candidate],
        excluded_structure_keys: frozenset[str],
        excluded_connectivity_keys: frozenset[str],
        *,
        exclude_from_edits: bool = True,
        limit: int | None = None,
        max_per_source: int | None = None,
        target_k: int | None = None,
    ) -> list[tuple[str, str, str, float, CatalogAnalogSource]]:
        """Return deduplicated `(conn_key, structure_key, smiles, rte_score, source)` sorted by descending RTE score.

        Pre-sorts raw candidates by descending finite `cand.score` (preserving deterministic tie-breaking), skips
        duplicate `structure_key` entries before invoking `TautomerEnumerator`, and computes `connectivity_keyer.key`
        lazily until `limit` distinct connectivity keys (or `target_k` source-capped keys) are collected.
        """
        # `(neg_score, smiles, raw_idx, score, skey, source, apply_exclusions)`
        raw: list[tuple[float, str, int, float, str, CatalogAnalogSource, bool]] = []
        raw_idx = 0

        def _append(source: CatalogAnalogSource, candidates: Sequence[Candidate], apply_exclusions: bool) -> None:
            nonlocal raw_idx
            for cand in candidates:
                if not cand.in_pool:
                    continue
                skey = str(cand.structure_key)
                if apply_exclusions and skey in excluded_structure_keys:
                    raw_idx += 1
                    continue
                smiles = str(cand.smiles)
                if not smiles:
                    raw_idx += 1
                    continue
                score = float(cand.score) if np.isfinite(cand.score) else float("-inf")
                raw.append((-score, smiles, raw_idx, score, skey, source, apply_exclusions))
                raw_idx += 1

        if "database" in self.config.sources:
            _append("database", database_candidates, True)
        if "pubchem" in self.config.sources:
            _append("pubchem", pubchem_candidates, True)
        if "edits" in self.config.sources:
            _append("edits", edits_candidates, exclude_from_edits)

        if not raw:
            return []

        raw.sort(key=lambda entry: (entry[0], entry[1], entry[2]))

        best_by_conn: dict[str, tuple[str, str, float, CatalogAnalogSource]] = {}
        seen_skeys: dict[str, str] = {}
        source_counts: dict[CatalogAnalogSource, int] = {}
        covered = 0
        for _, smiles, _, score, skey, source, apply_exclusions in raw:
            if skey and skey in seen_skeys:
                ckey = seen_skeys[skey]
                if ckey in best_by_conn:
                    continue
                if apply_exclusions and ckey in excluded_connectivity_keys:
                    continue
            else:
                ckey = self.connectivity_keyer.key(smiles)
                if ckey is None:
                    continue
                if skey:
                    seen_skeys[skey] = ckey
                if apply_exclusions and ckey in excluded_connectivity_keys:
                    continue
                if ckey in best_by_conn:
                    continue
            best_by_conn[ckey] = (skey, smiles, score, source)
            if limit is not None and len(best_by_conn) >= limit:
                break
            if max_per_source is not None and target_k is not None:
                count = source_counts.get(source, 0) + 1
                source_counts[source] = count
                if count <= max_per_source:
                    covered += 1
                    if covered >= target_k:
                        break

        items = [(ckey, skey, smiles, score, source) for ckey, (skey, smiles, score, source) in best_by_conn.items()]
        items.sort(key=lambda item: (-item[3], item[2], item[0]))
        return items

    def _select_top_k(
        self,
        evidence: MassEvidence,
        pool: list[tuple[str, str, str, float, CatalogAnalogSource]],
        top_k: int,
        fragment_scorer: FragmentExplanationScorer | ForwardMatchScorer | None,
    ) -> list[tuple[str, str, str, float, CatalogAnalogSource]]:
        if self.config.mode == "cat_rte" or fragment_scorer is None or not evidence.spectra:
            ranked = pool
        else:
            shortlist = pool[: self.config.fg_shortlist] if self.config.fg_shortlist is not None else pool
            smiles = [item[2] for item in shortlist]
            explained = fragment_scorer.explained(evidence.spectra, smiles)
            if explained is None:
                ranked = shortlist
            else:
                fg_scores = np.asarray(explained, dtype=np.float64)
                rte_scores = np.asarray([item[3] for item in shortlist], dtype=np.float64)
                combined = _standardized(rte_scores) + _standardized(fg_scores)
                # Keep unscorable non-finite RTE candidates behind every validly scored candidate rather than at 0.0.
                rte_fin = np.isfinite(rte_scores)
                if rte_fin.any():
                    combined = np.where(rte_fin, combined, float("-inf"))
                order = sorted(
                    range(len(shortlist)),
                    key=lambda i: (-float(combined[i]), -float(rte_scores[i]), shortlist[i][2], shortlist[i][0]),
                )
                ranked = [shortlist[i] for i in order]

        if self.config.min_override_cosine is not None and ranked:
            probe_limit = max(top_k * 4, 16)
            probed = ranked[:probe_limit]
            cosines = self._rte_cosines(evidence, [item[2] for item in probed])
            if cosines is not None:
                ranked = [
                    item
                    for item, cos in zip(probed, cosines, strict=True)
                    if np.isfinite(cos) and float(cos) >= self.config.min_override_cosine
                ]

        if self.config.max_per_source is None:
            return ranked[:top_k]
        counts: dict[str, int] = {}
        selected: list[tuple[str, str, str, float, CatalogAnalogSource]] = []
        for item in ranked:
            source = item[4]
            if counts.get(source, 0) >= self.config.max_per_source:
                continue
            counts[source] = counts.get(source, 0) + 1
            selected.append(item)
            if len(selected) == top_k:
                break
        return selected

    def _rte_cosines(self, evidence: MassEvidence, smiles: Sequence[str]) -> np.ndarray | None:
        """Mean `E_s · E_c` cosine across `evidence.spectra` for quality gating (zero fragment-leg cost)."""
        if self.rte_scorer is None or not evidence.spectra or not smiles:
            return None
        spectrum_vectors_fn = getattr(self.rte_scorer, "spectrum_vectors", None)
        if not callable(spectrum_vectors_fn):
            return None
        spec_vecs = spectrum_vectors_fn(evidence.spectra)
        if spec_vecs is None or len(spec_vecs) == 0:
            return None
        struct_vecs = self.rte_scorer.structure_vectors(list(smiles))
        spec_norm = torch.nn.functional.normalize(spec_vecs.float(), dim=-1)
        struct_norm = torch.nn.functional.normalize(struct_vecs.float().to(spec_norm.device), dim=-1)
        return (spec_norm @ struct_norm.T).mean(dim=0).cpu().numpy()

    def _encode_selected(
        self,
        selected: list[tuple[str, str, str, float, CatalogAnalogSource]],
        analog_config: AnalogStreamConfig,
    ) -> CatalogAnalogOverride:
        fp_bits = analog_config.fingerprint_bits
        fp_radius = analog_config.fingerprint_radius
        want_graph = analog_config.graph_dim
        want_formula = analog_config.formula_deltas
        if want_graph > 0 and self._graph_representer is not None and self._graph_dim != want_graph:
            raise ValueError(
                f"catalog_analog_bridge graph encoder width {self._graph_dim} does not match "
                f"analog_stream.graph_dim {want_graph}"
            )

        # Look up cached encodings and batch-compute only cache misses (at most top_k <= 4 SMILES/mol).
        keys = [(item[2], fp_bits, fp_radius, want_graph, want_formula) for item in selected]
        resolved: list[_EncodedCatalogItem | None] = [
            self._cache_get(k) if k in self._encoded_cache else None for k in keys
        ]
        missing_pos = [i for i, entry in enumerate(resolved) if entry is None]
        if missing_pos:
            miss_smiles = [selected[i][2] for i in missing_pos]
            morgan_arr = self._encode_morgan(miss_smiles, fp_bits, fp_radius)
            graph_arr = self._encode_graph(miss_smiles, want_graph)
            ec_arr = self._encode_rte_structure(miss_smiles)
            masses_arr = np.array([exact_mass(s) or 0.0 for s in miss_smiles], dtype=np.float64)
            if want_formula:
                heavy_arr, hyd_arr = formula_arrays_of(miss_smiles, workers=1)
            else:
                heavy_arr, hyd_arr = None, None
            for loc, pos in enumerate(missing_pos):
                entry = _EncodedCatalogItem(
                    morgan_packed=None if morgan_arr is None else morgan_arr[loc],
                    graph_vector=None if graph_arr is None else graph_arr[loc],
                    structure_vector=None if ec_arr is None else ec_arr[loc],
                    exact_mass=float(masses_arr[loc]),
                    heavy_atoms=None if heavy_arr is None else heavy_arr[loc],
                    hydrogens=None if hyd_arr is None else int(hyd_arr[loc]),
                )
                resolved[pos] = entry
                self._cache_put(keys[pos], entry)

        items = [it for it in resolved if it is not None]
        morgan_packed = (
            np.stack([it.morgan_packed for it in items], axis=0)
            if fp_bits > 0 and all(it.morgan_packed is not None for it in items)
            else None
        )
        graph_vectors = (
            np.stack([it.graph_vector for it in items], axis=0)
            if want_graph > 0 and all(it.graph_vector is not None for it in items)
            else None
        )
        structure_vectors = (
            np.stack([it.structure_vector for it in items], axis=0)
            if all(it.structure_vector is not None for it in items)
            else None
        )
        exact_masses = np.array([it.exact_mass for it in items], dtype=np.float64)
        heavy_atoms = (
            np.stack([it.heavy_atoms for it in items], axis=0)
            if want_formula and all(it.heavy_atoms is not None for it in items)
            else None
        )
        hydrogens = (
            np.array([it.hydrogens for it in items], dtype=np.int16)
            if want_formula and all(it.hydrogens is not None for it in items)
            else None
        )
        return CatalogAnalogOverride(
            smiles=tuple(item[2] for item in selected),
            connectivity_keys=tuple(item[0] for item in selected),
            structure_keys=tuple(item[1] for item in selected),
            structure_vectors=structure_vectors,
            morgan_packed=morgan_packed,
            graph_vectors=graph_vectors,
            exact_masses=exact_masses,
            heavy_atoms=heavy_atoms,
            hydrogens=hydrogens,
            fallback_to_bank=self.config.fallback_to_bank,
        )

    def _encode_morgan(self, smiles: Sequence[str], bits: int, radius: int) -> np.ndarray | None:
        if bits <= 0:
            return None
        fp = self.structure_fingerprinter
        if fp.size != bits or fp.radius != radius:
            fp = StructureFingerprinter(radius=radius, size=bits, cache_size=0)
        return np.packbits(fp.bits(list(smiles)), axis=1)

    def _encode_graph(self, smiles: Sequence[str], graph_dim: int) -> np.ndarray | None:
        if graph_dim <= 0 or self._graph_representer is None:
            return None
        vectors = np.zeros((len(smiles), graph_dim), dtype=np.float16)
        graphs, valid_rows = [], []
        cache = self._feature_cache
        for idx, smi in enumerate(smiles):
            graph = None
            if cache is not None:
                hit, cached = cache.get_if_present(smi)
                if hit and cached is not None:
                    graph = cached.graph
            if graph is None:
                graph = graph_of(smi)
            if graph is not None:
                graphs.append(graph)
                valid_rows.append(idx)
        if graphs:
            vectors[np.asarray(valid_rows, dtype=np.int64)] = self._graph_representer.represent(graphs).astype(
                np.float16
            )
        return vectors

    def _encode_rte_structure(self, smiles: Sequence[str]) -> np.ndarray | None:
        if self.rte_scorer is None:
            return None
        vecs = self.rte_scorer.structure_vectors(list(smiles)).float().cpu().numpy()
        return np.nan_to_num(vecs, nan=0.0).astype(np.float16)

    def _cache_get(self, key: tuple[str, int, int, int, bool]) -> _EncodedCatalogItem:
        val = self._encoded_cache[key]
        self._encoded_cache.move_to_end(key)
        return val

    def _cache_put(self, key: tuple[str, int, int, int, bool], value: _EncodedCatalogItem) -> None:
        if self._cache_limit <= 0:
            return
        self._encoded_cache[key] = value
        self._encoded_cache.move_to_end(key)
        while len(self._encoded_cache) > self._cache_limit:
            self._encoded_cache.popitem(last=False)
