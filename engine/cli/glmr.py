"""Run released GLMR inference on measured scans with per-query candidate SMILES."""

import argparse
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from src.common.content_hash import file_sha256
from src.spectra.datamodels import Spectrum


def select_scan(scans):
    """Select one physical scan without reading its molecule's label."""

    def count(row):
        mz, intensity = row.mzs, row.intensities
        return np.count_nonzero(np.isfinite(mz) & (mz > 0) & np.isfinite(intensity) & (intensity > 0))

    return min(scans.itertuples(index=False), key=lambda row: (-count(row), row.spectrum_id))


def query_input(mid, scans, candidates):
    scan = select_scan(scans)
    return {
        "molecule_id": mid,
        "spectrum_id": scan.spectrum_id,
        "adduct": scan.adduct,
        "precursor_mz": scan.precursor_mz,
        "mzs": scan.mzs,
        "intensities": scan.intensities,
        "candidates": candidates,
    }


def rank_frame(retriever, frame, candidate_batch_size, query_batch_size, *, serialization="canonical"):
    """The input has one chosen spectrum and a connectivity-distinct pool per molecule."""
    if not frame.molecule_id.is_unique:
        raise ValueError("the inference input has multiple rows per molecule")
    spectra = [
        Spectrum(
            spectrum_id=r.spectrum_id,
            adduct=r.adduct,
            precursor_mz=r.precursor_mz,
            mzs=r.mzs,
            intensities=r.intensities,
        )
        for r in frame.itertuples()
    ]
    ranked = retriever.rank(
        spectra,
        frame.candidates.tolist(),
        candidate_batch_size=candidate_batch_size,
        query_batch_size=query_batch_size,
        canonicalize_candidates=serialization == "canonical",
    )
    rows = []
    for mid, result in zip(frame.molecule_id, ranked, strict=True):
        rows.append(
            {
                "molecule_id": mid,
                "alignment": result.pre_retrieval[:40],
                "reranked": result.reranked[:40],
                "generated_smiles": result.generated_smiles,
                "reranked_count": result.reranked_count,
            }
        )
    return pd.DataFrame(rows)


def main():
    from src.glmr.retrieval import GlmrRetriever

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queries", type=Path)
    parser.add_argument("output", type=Path, help="New directory for ranks and inference receipt")
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--variant", choices=["corrected", "inflated"], default="corrected")
    parser.add_argument("--serialization", choices=["canonical", "original"], default="canonical")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--candidate-batch-size", type=int, default=128)
    parser.add_argument("--query-batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    start = time.perf_counter()
    torch.set_num_threads(2)
    retriever = GlmrRetriever.load(args.checkpoints, args.variant, args.device)
    frame = pd.read_parquet(args.queries)
    result = rank_frame(
        retriever, frame, args.candidate_batch_size, args.query_batch_size, serialization=args.serialization
    )
    elapsed = time.perf_counter() - start
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        staged = Path(tmp) / "result"
        staged.mkdir()
        result.to_parquet(staged / "ranked.parquet", index=False)
        receipt = {
            "variant": args.variant,
            "serialization": args.serialization,
            "device": args.device,
            "queries": file_sha256(args.queries),
            "ranking": file_sha256(staged / "ranked.parquet"),
            "seconds": elapsed,
            "candidate_batch": args.candidate_batch_size,
            "query_batch": args.query_batch_size,
            "n": len(frame),
        }
        (staged / "receipt.json").write_text(json.dumps(receipt, indent=2))
        staged.rename(args.output)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
