"""The GLMR inference code and two published fits from the MassSpecGym audit release."""

from pathlib import Path

from src.common.content_hash import file_sha256

SOURCE_REVISION = "5f41fe9a47e64fd7eef3d7e7a3d755602320a462"  # harrylaucngd/msms-models
WEIGHTS_REVISION = "a0ca4315c2cea14f819376181c21a164452251c5"  # harrylau/msms-models on Hugging Face
BACKBONE = "chemformer/step=1000000.ckpt"
TWO_STAGE = "chemformer_two_stage"
CHECKPOINT_SHA256 = {
    BACKBONE: "6863bdbed84e22d4f1a33f237116f6b80f74482fcbb0dd683a0ba3a9d83ea0cb",
    f"{TWO_STAGE}/corrected/pre_retrieval.pt": "35ed098523b8041185ab5755c393168dab40357331b416c490786c9b3bedf8a7",
    f"{TWO_STAGE}/corrected/generative.pt": "5922ba4a74132d93437cdbe1a5913f168e4cb86c04ff14f6acd34808e2221366",
    f"{TWO_STAGE}/inflated/pre_retrieval.pt": "f87be96c6b55e576d5a79ad2978f1a7a60834609a5e95b8a914b5802c898d3fc",
    f"{TWO_STAGE}/inflated/generative.pt": "4ba27690b888a2dc25727ee63520783cdd5aac2f5c0bd7430ca666528efb69fe",
}
SOURCE_SHA256 = {
    "data.py": "67a0d433f753d6a9b3810f60df71350bf7f459e38af398daccf2554056387523",
    "inference.py": "0dc092614848be12e4afd8fd7de881f5a5c7fdba713ee75055dfd932ae299406",
    "model.py": "4fb3d6cd7f7451b104136014c54faa446387a701d0be0a15582827c0865c7609",
    "tokenizer.py": "84b1d5961da4d1789c6b605667f777487d7d3aeaa959c2886be5db9534e083ca",
}


def verify_source(directory: Path) -> None:
    for name, digest in SOURCE_SHA256.items():
        if file_sha256(directory / name) != digest:
            raise ValueError(f"{directory / name} differs from msms-models {SOURCE_REVISION}")


def checkpoint_paths(root: Path, variant: str) -> tuple[Path, Path, Path]:
    if variant not in ("corrected", "inflated"):
        raise ValueError(f"Unknown GLMR checkpoint variant {variant!r}")
    folder = f"{TWO_STAGE}/{variant}"
    names = (BACKBONE, f"{folder}/pre_retrieval.pt", f"{folder}/generative.pt")
    for name in names:
        if file_sha256(root / name) != CHECKPOINT_SHA256[name]:
            raise ValueError(f"{root / name} differs from the GLMR weights at {WEIGHTS_REVISION}")
    return root / names[0], root / names[1], root / names[2]
