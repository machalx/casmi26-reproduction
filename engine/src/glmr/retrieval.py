"""Score the same candidate spellings with the released GLMR pre-retrieval and generative stages."""

from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Self

import numpy as np
import torch
from rdkit import Chem

from src.common.datamodels import FrozenModel
from src.glmr.release import SOURCE_REVISION, checkpoint_paths, verify_source
from src.spectra.datamodels import Spectrum


class GlmrRanking(FrozenModel):
    pre_retrieval: tuple[str, ...] = ()
    reranked: tuple[str, ...] = ()
    generated_smiles: str = ""
    reranked_count: int = 0


def _raw_peaks(spectrum: Spectrum) -> dict[str, np.ndarray]:
    mz = np.asarray(spectrum.mzs, dtype=np.float64)
    intensity = np.asarray(spectrum.intensities, dtype=np.float64)
    if mz.ndim != 1 or mz.shape != intensity.shape:
        raise ValueError(f"Unpaired peak arrays in {spectrum.spectrum_id}")
    peaks = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (intensity > 0)
    if not peaks.any():
        raise ValueError(f"No positive finite fragment peaks in {spectrum.spectrum_id}")
    mz, intensity = mz[peaks], intensity[peaks]
    order = np.argsort(mz, kind="stable")
    return {"mzs": mz[order].astype(np.float32), "intensities": (intensity[order] / intensity.max()).astype(np.float32)}


def _canonical(smiles: str) -> str:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or molecule.GetNumAtoms() == 0:
        raise ValueError(f"GLMR candidate is not a molecular SMILES: {smiles!r}")
    return Chem.MolToSmiles(molecule)


class GlmrRetriever:
    """Run both stages of the audit's GLMR inference over per-spectrum pools, with no refit."""

    def __init__(self, model, tokenizer, inference, device: torch.device):
        self.model = model
        self.tokenizer = tokenizer
        self.inference = inference
        self.device = device

    @classmethod
    def load(cls, checkpoint_root: Path, variant: str, device: str) -> Self:
        try:
            from msms_models.models.retrieval.chemformer_two_stage import inference, model, tokenizer
        except ModuleNotFoundError as error:
            if error.name != "msms_models":
                raise
            raise ImportError(
                f"Add the src directory of harrylaucngd/msms-models at {SOURCE_REVISION} to PYTHONPATH"
            ) from error
        verify_source(Path(inference.__file__).parent)
        paths = checkpoint_paths(checkpoint_root, variant)
        target = torch.device(device)
        network = model.build_generative_model(*paths).to(target).eval()
        return cls(network, tokenizer.SmilesTokenizer(), inference, target)

    def rank(
        self,
        spectra: Sequence[Spectrum],
        pools: Sequence[Sequence[str]],
        *,
        canonicalize_candidates: bool = True,
        candidate_batch_size: int = 128,
        query_batch_size: int = 8,
    ) -> list[GlmrRanking]:
        """One selected raw scan per pool. Both orders contain the caller's original SMILES.

        CASMI callers deduplicate connectivity keys. The benchmark keeps its supplied slots. Candidates across
        pools share one Chemformer encoding. For an original MassSpecGym replay, pass
        canonicalize_candidates=False to preserve the benchmark's deposited strings and ordering.
        GLMR uses its published top-40, beam-5, 512-token defaults.
        """
        if len(spectra) != len(pools):
            raise ValueError("GLMR needs one spectrum per candidate pool")
        if candidate_batch_size < 1 or query_batch_size < 1:
            raise ValueError("GLMR batch sizes must be positive")
        results = [GlmrRanking() for _ in pools]
        nonempty = [i for i, pool in enumerate(pools) if len(pool)]
        if not nonempty:
            return results
        records = [_raw_peaks(spectra[i]) for i in nonempty]
        unique = dict.fromkeys(s for i in nonempty for s in pools[i])
        canon = {s: _canonical(s) if canonicalize_candidates else s for s in unique}
        model_pools = [[canon[s] for s in pools[i]] for i in nonempty]
        embeddings = self.inference.encode_candidates(
            self.model, canon.values(), self.tokenizer, self.device, batch_size=candidate_batch_size
        )

        # The release returns the final order. Keep the actual pooled vectors from its stage-one
        # forward pass to read the pre-retrieval order with the same precision and padding.
        spectrum_batches = []

        def capture_spectra(peaks, mask):
            vectors = self.model.encode_spectra_pooled(peaks, mask)
            spectrum_batches.append(vectors.detach().cpu().numpy())
            return vectors

        observed_model = SimpleNamespace(
            eval=self.model.eval,
            encode_spectra_pooled=capture_spectra,
            generate=self.model.generate,
            encode_molecules_cls=self.model.encode_molecules_cls,
        )
        ranked = self.inference.rank_two_stage(
            observed_model,
            records,
            model_pools,
            embeddings,
            self.tokenizer,
            self.device,
            eval_batch_size=query_batch_size,
        )
        for i, model_pool, vector, (order, scores, count, generated) in zip(
            nonempty, model_pools, np.concatenate(spectrum_batches), ranked, strict=True
        ):
            similarities = np.stack([embeddings[s] for s in model_pool]) @ vector
            if not np.isfinite(similarities).all() or not np.isfinite(scores).all():
                raise ValueError(f"Nonfinite GLMR similarities for {spectra[i].spectrum_id}")
            pre = np.argsort(-similarities)  # Match the release's NumPy tie ordering.
            results[i] = GlmrRanking(
                pre_retrieval=tuple(pools[i][j] for j in pre),
                reranked=tuple(pools[i][j] for j in order),
                generated_smiles=generated,
                reranked_count=count,
            )
        return results


def conservative_isomer_order(parent, ranked, *, judge_weight=0.25):
    """S93's reciprocal-rank vote of `parent` (B's order) and `ranked` (the judge's): weight 1 / (3 + B's place) plus
    `judge_weight` / (3 + the judge's place), ties in B's order. S93 serves `judge_weight` 0.25."""
    if len(parent) != len(ranked) or set(parent) != set(ranked):
        raise ValueError("within-formula scorer changed its candidate set")
    model_place = {s: i for i, s in enumerate(ranked, 1)}
    weights = [1 / (3 + i) + judge_weight / (3 + model_place[s]) for i, s in enumerate(parent, 1)]
    return [parent[i] for i in sorted(range(len(parent)), key=lambda j: -round(weights[j], 14))]
