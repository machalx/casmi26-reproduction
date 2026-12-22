# Two scans, one formula and three proposed structures

[System overview](../README.rst#system-architecture) · [RTE](rte.md) · [Writer](writer.md) · [Judge](judge.md) · [Fragment generator](fragment-generator.md)

What changes when the same molecule has both a proton scan and a sodium scan? We ran the released checkpoints on CPU with the [invented inputs from the RTE guide](rte.md#worked-example-with-two-isomers). Each row has intensities 100, 25 and 9 in the order shown. Instrument and collision energy are unknown.

| Adduct | Precursor m/z | Peak m/z values |
| --- | ---: | --- |
| `[M+H]+` | 61.065 | 31.0184, 43.0542, 29.0386 |
| `[M+Na]+` | 83.047 | 54.0076, 68.0233, 39.9920 |

This exercise supplies **C₃H₈O** to the S109 Writer and passes two of its outputs directly to the scorers. It skips formula selection, catalog search, WR1's analog bank and final ranking. These numbers illustrate model behavior on synthetic inputs. They measure neither identification accuracy nor actual fragmentation in an instrument.

## 1. Ask the Writer for structures

The [R4-50 Writer](writer.md) starts with just the formula and both scans. It returns three distinct canonical structures before database and mass filtering.

| SMILES | Structure | Beam log score |
| --- | --- | ---: |
| `CCCO` | Propan-1-ol | −0.53027 |
| `CC(C)O` | Propan-2-ol | −1.21808 |
| `CCOC` | Methoxyethane | −2.96875 |

Follow the two alcohols. They share the same formula, yet the oxygen attaches at different positions. A retrieved copy of either structure could take the same scoring path.

## 2. Compare the same two candidates

| Evidence using both scans as input | `CCCO` | `CC(C)O` | How the scans enter |
| --- | ---: | ---: | --- |
| S109 RTE place score | 1.11617 | 0.95356 | Weight the proton scan four times as much as sodium. |
| S119 RTE place score | 1.11376 | 0.95404 | Average two sodium specialists first, then use the same 4 to 1 weighting. |
| FP4 Judge net support | +0.28423 | −0.00278 | Average both sequence log scores, then subtract the formula-only score. |
| FG spectrum match | 0.42557 | 0.41696 | A usable direct scan takes precedence, so only the proton scan contributes. |

The [RTE calculation](rte.md#worked-example-with-two-isomers) rewards a one-bond cut that isolates CH₂OH from `CCCO`. The [fragment generator](fragment-generator.md) predicts almost no intensity at that peak. Instead, most of its match for `CCCO` comes from m/z 43.0542. If we remove the proton scan, the all-adduct FG checkpoint scores the sodium scan alone at **0.08312** and **0.02992** respectively.

## 3. See why S119 keeps separate Judge scores

Each row shows scores from one [Judge](judge.md). The last two columns include both scans and subtract that Judge's own formula-only baseline.

| Judge | Proton, `CCCO` | Proton, `CC(C)O` | Net, `CCCO` | Net, `CC(C)O` |
| --- | ---: | ---: | ---: | ---: |
| FP4 | −0.73049 | −0.73963 | +0.28423 | −0.00278 |
| Discriminative FP4 | −0.76527 | −0.64277 | +0.23759 | −0.03356 |
| Ten-adduct | −0.92895 | −0.56105 | +0.25416 | +0.09826 |

On the proton scan, FP4 slightly prefers the straight chain. The other judges prefer the branched alcohol. With both scans and the formula baseline, all three give greater net support to the straight chain. S119's [fusion model](../engine/src/candidates/neon_fusion.py) receives the separate scores alongside other shortlist evidence. To obtain an actual final order, run [replay](../README.rst#1-reproduce-the-submitted-pipelines) on the full inputs.

## Reproduce the numbers on CPU

Use the [README setup](../README.rst#start-here) and point `ASSETS` at a trusted frozen pack. Run from the repository root. No competition files or GPU are needed for this example. The [RTE guide](rte.md#worked-example-with-two-isomers) has the separate command for its two rows. Small floating-point differences are possible.

The command below creates a temporary source tree for each release, verifies the required files with [`checked_asset`](../reproduce.py) and links them under that tree. It runs the shared FG models once, runs R4-50 under S109 and evaluates each entry's judges. The printed candidate columns are always `CCCO` then `CC(C)O`.

```bash
for entry in S109 S119; do
    uv run --frozen python - "$entry" "$ASSETS" <<'PY'
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from reproduce import checked_asset, manifest, prepare_source

torch.set_num_threads(1)
cpu = torch.device("cpu")
entry, pack = sys.argv[1], Path(sys.argv[2])
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    prepare_source(entry, root)
    sys.path.insert(0, tmp)
    from src.decoder.datamodels import FormulaHypothesis, StructureWriterConfig
    from src.decoder.judge import DecoderStructureJudge
    from src.decoder.repository.structure_decoder_repository import StructureDecoderRepository
    from src.decoder.writer import DecoderStructureWriter
    from src.forward.candidate_features import candidate_features, fragment_element_counts
    from src.forward.datamodels import MatchConfig
    from src.forward.ensemble_predictor import MeanSpectrumPredictor, ensemble_explained_by_peak
    from src.forward.fragment_channels import LOSS_ELEMENTS, channel_grid
    from src.forward.predictor import FragmentGeneratorPredictor
    from src.forward.repository.fragment_generator_repository import FragmentGeneratorRepository
    from src.spectra.datamodels import Spectrum, SpectrumPreprocessingConfig
    from src.spectra.preprocessing import SpectrumPreprocessor

    profile = json.loads((root / "src/pipeline/release.json").read_text())["profile"]
    judges = [("FP4", profile["judge"]["network"])]
    if entry == "S119":
        judges.extend(profile["dual_arm_arbitrator"]["extra_judge_networks"])
    models = [f"models/decoder/{name}/" for _, name in judges]
    models.extend(["models/fingerprint/", "models/round_trip_encoder/"])
    if entry == "S109":
        models.extend(["models/decoder/r4-50-everything/", "models/forward/"])
    for key, spec in manifest(entry)["inputs"].items():
        if key.startswith(tuple(models)):
            path = root / key
            path.parent.mkdir(parents=True, exist_ok=True)
            path.symlink_to(checked_asset(pack, spec))

    clean = SpectrumPreprocessor(SpectrumPreprocessingConfig(**profile["spectra"]["preprocessing"]))

    def scan(adduct, precursor, peaks):
        return clean.preprocess(Spectrum(
            spectrum_id=adduct, adduct=adduct, precursor_mz=precursor,
            mzs=np.array(peaks), intensities=np.array([100., 25., 9.])
        ))

    direct = scan("[M+H]+", 61.065, [31.0184, 43.0542, 29.0386])
    sodium = scan("[M+Na]+", 83.047, [54.0076, 68.0233, 39.9920])
    candidates = ["CCCO", "CC(C)O"]
    decoders = StructureDecoderRepository(root)
    for alias, name in judges:
        judge = DecoderStructureJudge(decoders.load(name, cpu), cpu)
        scores = judge.spectrum_log_probabilities([direct, sodium], candidates)
        print(entry, alias, "direct, sodium, formula", scores, "net", scores[:2].mean(axis=0) - scores[2])

    if entry == "S119":
        sys.exit(0)

    name = profile["written"]["network"]
    writer = DecoderStructureWriter(
        decoders.load(name, cpu), decoders.connections(name), cpu,
        StructureWriterConfig(**profile["written"]["writer"])
    )
    formula = FormulaHypothesis(elements={"C": 3, "O": 1}, hydrogens=8)
    for proposal in writer.written([direct, sodium], formula):
        print(proposal.smiles, proposal.log_probability)

    forward = FragmentGeneratorRepository(root)
    block = profile["fragment_judge"]
    config = MatchConfig(nondirect_condition_weight=block["nondirect_condition_weight"])
    members, covered = [], set()
    for name in [*block["ensemble"], block["fallback_adducts_network"]]:
        adducts = forward.supported_adducts(name)
        if name == block["fallback_adducts_network"]:
            adducts = [a for a in adducts if a not in covered]
        members.append(FragmentGeneratorPredictor(
            forward.load(name, cpu, local_scoring=False), config, cpu, adducts=adducts
        ))
        covered.update(adducts)

    example = candidate_features("CCCO")
    grid = channel_grid(
        example.fragments, direct.adduct, config.precursor_margin_below,
        members[0].network.config.channel_losses, fragment_element_counts(example, LOSS_ELEMENTS)
    )
    print("Fragments, slots per fragment, valid channels", grid.valid.shape, grid.valid.sum())
    ensemble = MeanSpectrumPredictor(members)
    for scans in ([direct, sodium], [sodium]):
        result = ensemble_explained_by_peak(ensemble, config, scans, candidates)
        print("FG match", result.scores, "member scores", result.member_scores)
        for peaks, landed in zip(result.evidence.spectra, result.evidence.landed, strict=True):
            print(peaks.mzs, peaks.shares, landed)
PY
done
```
