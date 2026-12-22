# The round-trip encoder in S109 and S119

Given a measured tandem mass spectrum and a candidate structure, **how well does that structure explain this scan?** The round-trip encoder (RTE) gives two answers. A pair of encoders compares the overall patterns in the spectrum and structure. A fragment matcher checks individual peaks against ions the candidate could produce. The pipeline adds these two contributions before combining scans.

Consider propan-1-ol (`CCCO`) and propan-2-ol (`CC(C)O`). Both have formula C₃H₈O and the same neutral mass. Their atom neighborhoods differ. Cutting a single bond can also isolate a CH₂OH group in the first structure. Either difference can affect the ranking.

[System overview](../README.rst#system-architecture) · [Network](#one-scan-and-one-candidate) · [Training and losses](rte-training.md) · [Routing](#how-the-entries-combine-scans) · [Worked example](#worked-example-with-two-isomers) · [Design evidence](#why-these-choices-survived-development)

## One scan and one candidate

[![Neural network showing six heads in each transformer block, two scan layers, the sparse Morgan lookup, formula layers and the fragment network.](rte-neurons.svg)](rte-neurons.svg)

Read left to right. **Blue** follows a scan, **green** follows a structure, and **amber** follows individual ions. Circles show representative units. The numbers give the actual widths. T1 through T4 each contain six parallel attention heads. Lines between blocks summarize the mixing of their outputs. The two solid columns on the right are the normalized vectors. The [attention close-up](#inside-one-attention-block) shows measured weights for the first block.

Follow **A** from the unpooled peak states and **B** from the candidate graph to the lower network. It compares peaks and fragments before adding its contribution to the scaled dot product. The scorer reuses peak states across candidates.

The name **round trip** comes from [training](rte-training.md#what-learns-in-one-update). The model learns to recover a structure’s fingerprint and formula from its own vector as well as from a measured scan. At prediction time the scorer can compare vectors and match ions directly. A separate writer generates new structures.

### Layer dimensions

[![Two encoders produce unit vectors z and z′. Unpooled peak states and one-bond ions feed a separate fragment score. The three outputs meet in the whole score.](rte-network.svg)](rte-network.svg)

The [archived configurations](../training/hyperparameters.json) give **12,232,730 parameters** per checkpoint. The two encoders and fragment matcher account for 7,049,496 of them. The training heads and critic account for the rest.

| Module | Parameters | Role in the whole score |
| --- | ---: | --- |
| Spectrum encoder | 4,403,456 | z and peak states |
| Structure encoder | 2,632,448 | z′ |
| Fragment matcher | 13,592 | Fragment term |
| Fingerprint head | 4,461,568 | Training only |
| Formula head | 131,073 | Training only, shares formula vectors with the structure side |
| Critic | 590,593 | Training only |

### Spectrum encoder E_s

1. **Prepare the scan.** Keep finite positive m/z and intensity pairs at or below precursor m/z + 2. Keep up to 128 of the strongest peaks, take square roots of intensities and normalize the height vector to unit length. The single-scan [preprocessor](../engine/src/spectra/preprocessing.py) sums exact duplicate m/z values first. The training [batch path](../engine/src/spectra/batch_peaks.py) selects directly from the supplied peak rows.
2. **Make a set of tokens.** The [peak transformer](../engine/src/spectra/peak_transformer.py) keeps the 100 tallest peaks, breaking ties by lower m/z, then sorts by m/z and pads. For each peak at mass-to-charge ratio `p` and precursor `P`, encode both `p` and `P − p` with sine and cosine at 64 wavelengths spaced logarithmically from 0.01 to 2,000 Da. Each token has 128 + 128 + 1 = **257 features**. The last is the peak’s square-root height divided by the tallest such height. The gap lets the network recognize a repeated mass loss across different precursors.
3. **Let peaks interact.** Project each token to 192 channels. Four pre-normalized transformer blocks use six attention heads of 32 channels each, a 192 → 768 → 192 feedforward network, GELU and dropout 0.1. Padding is masked. A final LayerNorm gives up to 100 contextual peak vectors of width 192. Save these for the fragment matcher.
4. **Read the whole scan.** Average unmasked vectors and project 192 → 1,024. Add a learned 1,024-vector for the adduct and a linear projection of `P / 1,000`. Apply LayerNorm and ReLU, then twice apply a 1,024 → 1,024 linear layer, ReLU and dropout 0.2. Project to 256, apply LayerNorm and divide by the L2 norm to obtain **z**. Dropout is off at inference.

The [reader](../engine/src/round_trip_encoder/network.py) sees the measured precursor. It receives no candidate formula, precursor mass error, collision energy or instrument label. This distinction matters for public libraries where the reported precursor can be calculated from the answer.

### Structure encoder E_c

The [structure side](../engine/src/round_trip_encoder/network.py) computes two vectors in parallel.

| Path | Inputs and operation | Width |
| --- | --- | ---: |
| Local atom neighborhoods | Use the set positions of an [RDKit Morgan fingerprint](../engine/src/chem/fingerprint.py), radius 2, folded into 4,096 bits. Sum the learned embedding rows at those positions and divide by the square root of the number of active bits, with a denominator of at least one. | 512 |
| Element composition | Transform [14 stored fields into 18 features](../engine/src/round_trip_encoder/formula_counts.py). Apply a linear layer, ReLU and a second linear layer, 18 → 512 → 512. | 512 |

The formula features are `log(1 + count)` for C, H, N, O, P, S, F, Cl, Br, I, Si and B, plus double bond equivalent, H/C, N/C, O/C, heteroatom count and nominal mass divided by 1,000. The ratios use at least one carbon in the denominator. The stored count for other elements contributes to the heteroatom count.

Concatenate the two 512-vectors. A **single linear layer** maps 1,024 → 256 before LayerNorm and L2 normalization produce **z′**. The setting `structure_side="linear"` describes this join. The formula path still has a nonlinearity. One-bond fragments bypass the join (`fragment_input=false`, `fragment_leg=true`).

For the two alcohols the formula features are identical. The Morgan fingerprints have eight and six set bits respectively. If two candidates share both formula and folded bits, they receive identical z′ vectors in the same checkpoint. Different fragments can still break that tie.

### Fragment matcher

The [fragment generator](fragment-generator.md) predicts a spectrum from a structure and acquisition conditions. RTE uses a smaller, separate network that reads the measured peaks directly.

The [fragment leg](../engine/src/round_trip_encoder/fragment_leg.py) checks the match in both directions. Let `M` be the candidate’s neutral mass and `m` a fragment’s neutral mass.

1. **Build the ion list.** Enumerate distinct fragment masses from [one-bond cuts](../engine/src/chem/structure_fragments.py), excluding the intact molecule, at 0.00001 Da resolution. The PubChem window can read the same information from the `pubchem-b1` store. Add the scan adduct’s charge carrier to each mass, then allow −2, −1, 0, +1 or +2 neutral hydrogen masses. For example, sodium stays on the fragment for `[M+Na]+`. Ammonium falls back to a proton for `[M+NH4]+`.
2. **Learn which ions matter.** Concatenate 128 Fourier features of `M − m`, the ratio `m / M` and an eight-dimensional adduct embedding. The 137 → 64 → 64 → 5 network has ReLU after each hidden layer. A sigmoid gives a weight for each shift. One evaluation covers all five.
3. **Learn which peaks matter.** For peak state `u` and square-root height `r`, compute `r × exp(min(30, Linear(u)))`. Give padding zero weight and normalize across peaks. The initial linear layer is zero, so the weights start proportional to height.
4. **Match by mass.** Use the larger of 0.005 Da and 10 ppm of the observed peak m/z. At m/z 300 the tolerance is 0.005 Da. At m/z 800 it is 0.008 Da. The implementation searches the two neighbors at the insertion point in a sorted list.

| Contribution | Calculation | What would lower it? |
| --- | --- | --- |
| Explained peak weight, e₁ | For each peak, take the larger in-tolerance ion weight among its two neighbors, or zero. Sum these values using the normalized peak weights. | An important peak has no plausible ion. |
| Found fragment weight, e₂ | Weight each fragment by the largest of its five ion weights. Compute the fraction of total fragment weight for which **any** shift has a matching peak. Count the fragment once. | The candidate predicts many high-weight fragments that the scan lacks. |

Both shares are zero without fragments. The fragment term is `F = b₁ × e₁ + b₂ × e₂`. The two coefficients start at 4 and 0 and learn with the network. The five ion logits start at 4 apiece, giving initial sigmoid weights near 0.982.

### From two vectors and two shares to one score

[RoundTripScorer.score_parts](../engine/src/round_trip_encoder/scorer.py) returns three quantities. The first is a cosine because both vectors have length one. The second is the fragment term. The third is the ranking score.

```text
cosine = dot(z, z′)
leg    = b₁ × e₁ + b₂ × e₂
whole  = cosine / 0.05 + leg
```

A 0.05 cosine advantage contributes one unit to `whole`. A rival with a fragment advantage greater than one can overtake it. The fixed 0.05 temperature belongs to the identity score. The formula head has a separate learned temperature.

## How the entries combine scans

The [S109 profile](../s109/src/pipeline/release.json) and [S119 profile](../engine/src/pipeline/release.json) select **one architecture with three sets of weights**. All three readers accept ten adducts. The routing rule selects which scores to use. S119’s internal profile name is `s117-super-engine`.

| Routed scan | S109 | S119 |
| --- | --- | --- |
| Direct, `[M+H]+` or `[M-H]-` | `rte-1b-all-everything` | Same base network |
| Other supported adduct | `rtr-d2z-everything` (seed 0) | Mean of `rtr-d2z-everything` and `rtr-d2z-s2-everything` (seeds 0 and 42) |

The other eight are `[M+NH4]+`, `[M-H2O+H]+`, `[M-2H2O+H]+`, `[M+Na]+`, `[M+K]+`, `[M-H2O-H]-`, `[M+CH2O2-H]-` and `[M+Cl]-`. Each checkpoint evaluates its **own** z, z′ and fragment term. S119 averages scores. Mixing a scan vector from one fit with a structure vector from another would compare coordinates that were learned independently.

For a candidate with finite scores, let D and N be mean whole scores over the direct and other readable scans, with counts d and n. The [S109](../s109/src/candidates/round_trip_window_scorer.py) and [S119](../engine/src/candidates/round_trip_window_scorer.py) window scorers combine them as follows.

```text
Mixed scans     (d × D + 0.25 × n × N) / (d + 0.25 × n)
Direct only     D
Other only      N
```

One direct scan has the weight of four non-direct scans when both groups contribute. A scan still counts once if two checkpoints score it. Missing branch scores drop out of the denominator for that candidate. With no usable direct scores the non-direct branch has full weight.

The [place scorer](../engine/src/candidates/round_trip_place_scorer.py) multiplies the combined whole score by **0.05** and maps unavailable scores to zero. A candidate ordered ahead of a rival stays ahead after scaling. A threshold, however, must use the same units as its input. The [pipeline builder](../engine/src/pipeline/builder.py) assigns RTE to the database term, PubChem window, edit parents, group term and formula vote. These assignments use the scalar score. The downstream formula ranker uses votes from scored structures, separate from the RTE training head that predicts formulas. Each entry’s later ranking stages decide the final 25.

### Where the vectors go next

The [Writer](writer.md) and [Judge](judge.md) can use a different RTE output. They read the 256-dimensional scan vector from a [frozen encoder](../engine/src/decoder/conditioning.py). Four separately learned [projections](../engine/src/decoder/network.py) turn that vector into four memory tokens. This path bypasses scan routing and the fragment score.

| Entry | Consumer | RTE input |
| --- | --- | --- |
| Both | FP4 judge (`ws-fp4-rte4-cd30-everything`) | Base scan vector alongside four fingerprint tokens. S119 also uses FP4 as a Writer. |
| S109 | R4-50 writer | No RTE memory stream. Its separate FP4 judge uses the base. |
| S119 | Discriminative FP4 judge (`ws-fp4-judge-disc-everything`) | Base scan vector |
| S119 | WR1 analog writer and [analog bank](../engine/src/decoder/analog_bank.py) | Base encoder for the measured query and matching bank, with additional retrieved analog information |
| S119 | Non-direct writer and ten-adduct judge (`wr-adduct10-rtrd2z-v2-everything` and `ws-rtrd2z-10add-everything`) | Seed-0 D2z scan vector |

S119’s two-seed mean belongs to score routing. A bank built in the base model’s coordinate system requires that same encoder at query time. The [builder](../engine/src/pipeline/builder.py) checks this dependency.

## Worked example with two isomers

We ran the archived weights on CPU using **invented scans** of two adducts. These are arithmetic checks. They say nothing about identification accuracy or what either compound would produce in an instrument. Each list has intensities 100, 25 and 9 in the order shown.

| Adduct | Precursor m/z | Peak m/z values |
| --- | ---: | --- |
| `[M+H]+` | 61.065 | 31.0184, 43.0542, 29.0386 |
| `[M+Na]+` | 83.047 | 54.0076, 68.0233, 39.9920 |

### Inside one attention block

The figure follows the middle token in m/z order. For each of six heads, a learned projection of the normalized 192-channel input gives query, key and value vectors of width 32. The query compares with every unmasked key. Dividing the dot products by √32 and applying softmax across peaks gives the three percentages for that head. Each head takes a weighted sum of its **own** value vectors.

[![Attention from the 31.0184 query to all three peaks. Head 1 assigns 89.3 percent to the query peak and head 5 assigns 71.2 percent to the third peak.](rte-attention.svg)](rte-attention.svg)

The six 32-vectors concatenate to 192 channels. The output projection mixes them and a residual connection adds the original token. The next pre-normalized feedforward layer adds its own residual. Each of the other two peak tokens gets its own six weighted sums. Repeat this computation through all four blocks. The fragment matcher later learns a separate scalar weight for each final peak state.

### Trace the score

**Trace one ion.** Propan-1-ol has six distinct one-bond fragment masses. Propan-2-ol has four. The first list includes 31.01839 Da from CH₂OH. With the sodium carrier and zero hydrogen shift the ion lands near 54.0076, within the 0.005 Da tolerance of the strongest sodium peak. The second structure lacks that cut. Both candidates still have other matches.

**Trace one score.** On the direct scan, the base gives propan-1-ol e₁ = 0.96642 and e₂ = 0.53629. Its fitted coefficients are 7.49823 and 4.00666. Thus the fragment contribution is about 9.3951. The cosine contributes `0.662695 / 0.05 ≈ 13.2539`. The sum is **22.6490**.

| Scan and checkpoint | Propan-1-ol cosine | Leg | Whole | Propan-2-ol cosine | Leg | Whole |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Proton, base | 0.66270 | 9.3951 | 22.6490 | 0.65175 | 6.1477 | 19.1827 |
| Sodium, D2z seed 0 | 0.63081 | 8.4052 | 21.0214 | 0.58901 | 6.8447 | 18.6250 |
| Sodium, D2z seed 42 | 0.60704 | 8.3968 | 20.5377 | 0.59095 | 6.9011 | 18.7201 |

The direct-scan gap is 3.4663. Only 0.2189 comes from the cosine difference. The fragment match contributes the remaining 3.2474. In this example, the strongest evidence for separating the two structures is in the individual peaks.

**Combine the scans.** S109 uses 21.0214 for the first candidate’s sodium scan. S119 uses `(21.0214 + 20.5377) / 2 ≈ 20.7795`. The S119 result is `(22.6490 + 0.25 × 20.7795) / 1.25 ≈ 22.2751`. Each row below uses unrounded values until the final display.

| Entry | Propan-1-ol whole | Place score | Propan-2-ol whole | Place score |
| --- | ---: | ---: | ---: | ---: |
| S109 | 22.32349 | 1.11617 | 19.07120 | 0.95356 |
| S119 | 22.27512 | 1.11376 | 19.08071 | 0.95404 |

Follow the same scans through [structure generation, all three judges and forward spectrum prediction](worked-example.md).

The place score can exceed one because it includes fragment evidence. Treating it as a probability or a bare cosine would give the wrong interpretation.

<details>
<summary>Reproduce the example with the frozen asset pack on CPU</summary>

Run from the repository root with `ASSETS` set as in the [README](../README.rst). This uses only the RTE model descriptions and weights. Each entry runs in its own Python process with the corresponding source overlay. [`checked_asset`](../reproduce.py) validates the files before loading. One-bond masses are computed from SMILES here, so no PubChem store or competition data is needed. Small floating-point differences are possible.

```bash
for entry in S109 S119; do
    uv run --frozen python - "$entry" "$ASSETS" <<'PY'
import json, sys, tempfile
from pathlib import Path
import numpy as np
import torch
from reproduce import checked_asset, manifest, prepare_source

entry, pack = sys.argv[1], Path(sys.argv[2])
torch.set_num_threads(1)
with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    prepare_source(entry, work)
    sys.path.insert(0, tmp)
    from src.candidates.round_trip_place_scorer import RoundTripPlaceScorer
    from src.candidates.round_trip_window_scorer import RoundTripWindowScorer
    from src.chem.fingerprint import StructureFingerprinter
    from src.round_trip_encoder.repository.round_trip_encoder_repository import RoundTripEncoderRepository
    from src.round_trip_encoder.scorer import RoundTripScorer
    from src.spectra.datamodels import Spectrum
    from src.spectra.preprocessing import SpectrumPreprocessor

    for key, spec in manifest(entry)["inputs"].items():
        if key.startswith("models/round_trip_encoder/"):
            (work / key).parent.mkdir(parents=True, exist_ok=True)
            (work / key).symlink_to(checked_asset(pack, spec))

    route = json.loads((work / "src/pipeline/release.json").read_text())["profile"]["round_trip"]
    repo = RoundTripEncoderRepository(work)
    fp, cpu = StructureFingerprinter(radius=2, size=4096), torch.device("cpu")

    def scorer(name):
        return RoundTripScorer(fp, repo.load(name, cpu, local_scoring=False), cpu)

    base = scorer(route["network"])
    clean = SpectrumPreprocessor(base.network.config.reader.preprocessing)

    def scan(adduct, precursor, peaks):
        return clean.preprocess(Spectrum(
            spectrum_id=adduct, adduct=adduct, precursor_mz=precursor,
            mzs=np.array(peaks), intensities=np.array([100., 25., 9.])
        ))

    direct = scan("[M+H]+", 61.065, [31.0184, 43.0542, 29.0386])
    sodium = scan("[M+Na]+", 83.047, [54.0076, 68.0233, 39.9920])
    candidates = ["CCCO", "CC(C)O"]
    names = route.get("nondirect_ensemble") or [route["nondirect_network"]]
    members = [scorer(name) for name in names]
    other = members[0]
    if len(members) > 1:
        from src.round_trip_encoder.scorer import MeanRoundTripScorer
        other = MeanRoundTripScorer(members)

    window = RoundTripWindowScorer(
        None, base, nondirect_scorer=other,
        per_spectrum_routing=route["per_spectrum_routing"],
        nondirect_scan_weight=route["nondirect_scan_weight"],
    )
    print(entry, candidates)
    print("direct", base.score_parts([direct], candidates))

    # Inspect the second token in m/z order in the first attention block.
    from src.spectra.peak_arrays import spectrum_peak_arrays
    from src.spectra.peak_transformer import peak_tokens
    reader = base.network.spectrum_side
    arrays = spectrum_peak_arrays([direct], reader.config)
    with torch.no_grad():
        tokens, mask = peak_tokens(
            torch.from_numpy(arrays.mzs), torch.from_numpy(arrays.intensities),
            torch.from_numpy(arrays.precursor_mzs), reader.transformer, reader.wavelengths,
        )
        layer = reader.encoder.layers[0]
        x = layer.norm1(reader.token_layer(tokens))
        _, attention = layer.self_attn(
            x, x, x, key_padding_mask=mask, need_weights=True, average_attn_weights=False,
        )
        print("attention (%)", np.round(100 * attention[0, :, 1, :3].numpy(), 1))
        parts = base.spectrum_parts([direct], candidates)
        print("b1, b2", parts.explained_weight.item(), parts.found_weight.item())
        print("e1, e2", parts.explained.numpy(), parts.found.numpy())

    for name, member in zip(names, members):
        print(name, member.score_parts([sodium], candidates))
    scans = [direct, sodium]
    print("combined", window.scores(scans, candidates))
    print("place", RoundTripPlaceScorer(window).scores(scans, candidates))
PY
done
```

</details>

## Why these choices survived development

These historical comparisons explain the design. They use **development models** with the [pretraining exposure caveat](rte-training.md#1-reconstruct-the-splits-and-reference-tables). The full-data checkpoints above participated in deployment. The comparisons below do not isolate an effect on private leaderboard scores.

**Why constrain the structure encoder?** An expressive join can learn which structures have appeared as measured targets. That shortcut fails when a catalog-only answer competes with a library structure. On the fixed `rv-tune-v1` tuning set, the linear join (`rte-1b-lin`) gained 0.127 ± 0.015 against `rte-a-nocycle-s28000` on 654 public molecules with library rivals. Freezing the structure side (`rte-1b-fixed`) gave a similar gain there but lost 0.040 ± 0.007 on 1,228 molecules with rivals lacking spectra. The linear join gained 0.017 ± 0.005 on that second group. These are changes in the mean fraction of rivals beaten per molecule, counting ties as half a win. The uncertainty is one paired standard error.

**Why one bond?** On 1,205 public tuning molecules with real rivals, `rte-1b-all` reached a pairwise rate of 0.844, versus 0.793 using its cosine alone and 0.829 for the previous fingerprint separation score plus a fixed one-bond rule (`pt-fp-sep-near` + `fragments:b1`). The paired gain over that rule was 0.015 ± 0.006. Swapping the spectra between molecules left the learned fragment term alone near chance at 0.502 ± 0.007. Adding two-bond fragments (`rte-1b-all-b2`) gained only 0.0035 ± 0.0033 in the comparison averaging seeds 0 and 1 on each side. That missed the two-standard-error criterion and would add fragment enumeration work.

**Why keep two D2z seeds in S119?** The extra measurements fill gaps in adduct coverage. Two fits can still disagree about the ordering within the same mass window. The `EXP-rtr-d2z-s2-ensemble` development comparison used the same first-stage PubChem windows for 211 organizer queries with exclusively non-direct scans (`o-new-held`, folds 0–2). The correct key was in PubChem for 205. Counts below include all 211. Both D2z models used the organizer supplement with held rows filtered, so this is a same-source diagnostic.

| Window scorer | MRR@25 | Hits at 1 / 5 / 25 | Within 1,000 | Within 1,500 |
| --- | ---: | ---: | ---: | ---: |
| `rte-1b-all` | 0.0221 | 3 / 7 / 11 | 48 | 59 |
| `rtr-d2z` | 0.0233 | 3 / 7 / 13 | 51 | 64 |
| `rtr-d2z-s2` | 0.0358 | 6 / 9 / 16 | 56 | 63 |
| Mean of the two D2z scores | 0.0325 | 5 / 9 / 16 | 57 | 64 |

The mean gained **0.0091 ± 0.0055** in window MRR@25 against seed 0, paired by molecule. Seed 42 alone scored higher on this subset but lost ground on other public tuning queries. Averaging recovered six more answers by rank 1,000 than seed 0 and changed nothing in the total at 1,500. It costs a second specialist evaluation on non-direct scans. This measurement concerns the initial PubChem ranking. The later stages can add candidates and change the order again.

[Follow a training batch](rte-training.md#draw-one-batch) · [Run the rebuild](rte-training.md#run-the-stages) · [Return to the README](../README.rst)
