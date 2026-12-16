# The round-trip encoder in S109 and S119

Given a measured tandem mass spectrum and a candidate structure, **how well does that structure explain this scan?** The round-trip encoder (RTE) gives two answers. A pair of encoders compares the overall patterns in the spectrum and structure. A fragment matcher checks individual peaks against ions the candidate could produce. The pipeline adds these two contributions before combining scans.

Consider propan-1-ol (`CCCO`) and propan-2-ol (`CC(C)O`). Both have formula C₃H₈O and the same neutral mass. Their atom neighborhoods differ. Cutting a single bond can also isolate a CH₂OH group in the first structure. Either difference can affect the ranking.

[Network](#one-scan-and-one-candidate) · [Training and losses](rte-training.md) · [Routing](#how-the-entries-combine-scans) · [Release settings](../training/hyperparameters.json) · [Replay](../README.rst)

## One scan and one candidate

[![Neural network showing six heads in each transformer block, two scan layers, the sparse Morgan lookup, formula layers and the fragment network.](rte-neurons.svg)](rte-neurons.svg)

Read left to right. **Blue** follows a scan, **green** follows a structure, and **amber** follows individual ions. Circles show representative units. The numbers give the actual widths. T1 through T4 each contain six parallel attention heads. Lines between blocks summarize the mixing of their outputs. The two solid columns on the right are the normalized vectors.

Follow **A** from the unpooled peak states and **B** from the candidate graph to the lower network. It compares peaks and fragments before adding its contribution to the scaled dot product. The scorer reuses peak states across candidates.

The name **round trip** comes from [training](rte-training.md#what-learns-in-one-update). The model learns to recover a structure’s fingerprint and formula from its own vector as well as from a measured scan. At prediction time the scorer can compare vectors and match ions directly. A separate writer generates new structures.

### Layer dimensions

[![Two encoders produce unit vectors z and z′. Unpooled peak states and one-bond ions feed a separate fragment score. The three outputs meet in the whole score.](rte-network.svg)](rte-network.svg)

Read the outer columns first. Their 256 coordinates place the scan and candidate in the same learned space. The middle column needs both inputs.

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

The [place scorer](../engine/src/candidates/round_trip_place_scorer.py) multiplies the combined whole score by **0.05** and maps unavailable scores to zero. This preserves order among finite values and changes the units of any downstream threshold. The [pipeline builder](../engine/src/pipeline/builder.py) assigns RTE to the database term, PubChem window, edit parents, group term and formula vote. The score is a feature. Each entry’s later ranking stages decide the final 25.
