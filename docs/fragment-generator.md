# Fragment generator · What spectrum would this structure produce?

[System overview](../README.rst#system-architecture) · [RTE](rte.md) · [Writer](writer.md) · [Judge](judge.md) · [CPU example](worked-example.md)

The fragment generator (FG) runs the prediction in the opposite direction from the Writer. Start with a proposed structure, specify how the ion was measured and predict a spectrum. Only then compare the prediction with the observed peaks. This separation lets the same model generate training examples for structures without measured spectra.

[![A cut in CCCO isolates CH₂OH. A graph encoder and condition network predict intensities that the scorer compares with three invented peaks.](fragment-generator.svg)](fragment-generator.svg)

## What the repository calls a fragment

| Component | Input | Result and consumer |
| --- | --- | --- |
| [RTE fragment matcher](../engine/src/round_trip_encoder/fragment_leg.py) | One-bond masses and the measured scan's peak states | Two matching fractions contribute to RTE's structure score. |
| [Fragment generator](../engine/src/forward/predictor.py) | Candidate graph, adduct, instrument and collision energy when available | Predicted ion m/z values and intensity shares. The forward scorer compares them with the measured scan. |
| [Fragment crossover](../engine/src/chem/fragment_crossover.py) | Parts of candidate structures | New structures that can enter S119's generation path. |

In the release profiles, `fragment_judge` configures the forward spectrum comparison. The separate `judge` block configures the [SMILES decoder](judge.md).

## From graph to predicted intensities

The [released networks](../training/hyperparameters.json) share the same architecture. Each has 13,793,526 parameters. The [predictor](../engine/src/forward/predictor.py) can reuse the structural calculation when it needs predictions for several acquisition settings.

1. **Prepare the graph.** [Candidate preparation](../engine/src/forward/candidate_features.py) parses the SMILES and enumerates connected pieces isolated by breaking one or two bonds. It records the atoms on each side and the bonds that separate them. Unreadable structures, structures with more than 96 heavy atoms and those without fragments have no prediction.
2. **Encode the atoms.** The [graph transformer](../engine/src/graph/network.py) has six layers, 12 heads and width 384. Bond type and distance along the graph bias attention. Each atom's output now describes its surroundings.
3. **Represent each cut.** The [fragment network](../engine/src/forward/network.py) averages atom states on each side separately. It adds two more inputs by encoding the cut endpoints and bond types, and projecting 14 composition, mass and cut-count features. Concatenate the four 384-vectors and apply a 1,536 → 768 → 384 network followed by layer normalization.
4. **Specify the measurement.** [Condition encoding](../engine/src/forward/condition_grid.py) combines ten adduct indicators with [seven instrument and eight energy features](../engine/src/spectra/acquisition.py), including unknown settings. A 25 → 384 → 384 network produces a condition vector. Add it to the fragment state.
5. **Distribute intensity.** The head reads the conditioned fragment state, condition and cut vectors. It maps 1,152 → 768 → 384 → 30 scores per fragment. Mask impossible channels and apply one softmax across **all** valid channels of this candidate under this condition. Merge equal m/z values at five decimal places by summing their shares.

### Why there are 30 slots per fragment

A [channel](../engine/src/forward/fragment_channels.py) is one way a fragment could give rise to an ion. Combine five hydrogen shifts (−2 through +2) with six loss choices (none, water, ammonia, carbon monoxide, carbon dioxide or methanol). The adduct determines the charge carrier.

```text
ion m/z = fragment mass + hydrogen shift × hydrogen mass + carrier mass − neutral loss
```

The mask checks atom availability, hydrogen transfer, positive m/z and the precursor exclusion region. For the [invented proton scan](worked-example.md), `CCCO` gives nine fragments and 61 valid channels out of 270 slots. Cutting its middle C–C bond isolates CH₂OH with mass 31.01839 Da. With a proton, a shift of −1 hydrogen and no neutral loss, the channel lands at m/z 31.01784, close to the observed 31.0184.

The peak is possible, yet FG assigns it almost no intensity. RTE can reward the same cut because a plausible ion is present. The two signals measure different properties of the candidate.

## From predicted ions to ranking evidence

The [matching code](../engine/src/forward/match_score.py) squares the preprocessed heights to recover intensities, removes likely isotope copies and excludes peaks within 1.6 Da of the precursor and above. It normalizes the remaining measured intensities to shares. Each predicted ion goes to its nearest observed peak if the difference is at most the larger of **0.002 Da and 10 ppm** of the observed m/z.

For peak `i`, let `qᵢ` be the measured share and `pᵢ` the sum of predicted shares assigned to it. The scan score is `Σᵢ √(qᵢ × pᵢ)`. Unmatched predictions use up intensity without contributing to the score. The scorer keeps that penalty by leaving the assigned shares unnormalized.

| Observed m/z | Measured share | Assigned share for `CCCO` | Contribution |
| ---: | ---: | ---: | ---: |
| 29.0386 | 0.06716 | 0.21171 | 0.11925 |
| 31.0184 | 0.74627 | 0.0000000094 | 0.00008 |
| 43.0542 | 0.18657 | 0.50268 | 0.30624 |

The [CPU example](worked-example.md) gives **0.42557** for the three peaks together. The tallest measured peak contributes the least. The [peak reader](../engine/src/candidates/peak_reader.py) receives the individual matches as well as information about peak location and height rank, so two structures with similar totals can still look different to the selector.

### Which scans contribute?

The [builder](../engine/src/pipeline/builder.py) and [ensemble scorer](../engine/src/forward/ensemble_predictor.py) implement the same main FG routing in both releases.

* **At least one usable direct scan.** Average the spectra predicted by `fg-r1-np-everything` and `fg-r1-general-everything` for `[M+H]+` or `[M-H]-`, then compute the match. The nonlinear square root makes this different from averaging two final scores. The shortlist also has access to individual model scores.
* **Only usable non-direct scans.** Use `fg-all-adducts-everything` for the eight other supported adducts. This model fills gaps in coverage. It has no vote on direct scans.
* **Several scans.** Both profiles set `nondirect_condition_weight` to zero, so a usable direct scan removes non-direct scans from this comparison. The [scorer](../engine/src/forward/forward_scorer.py) averages within each remaining distinct condition, then averages those condition means. With no supported, nonempty scan it returns no evidence.

The [PubChem chooser](../engine/src/candidates/record_chooser.py) also uses FG earlier in retrieval. Its `chooser_records` block specifies the direct-ion `test-v1` grid. This is separate from the main pool scorer, which uses the scan's own conditions. In S119 the [catalog selection step](../engine/src/pipeline/catalog_analog_bridge.py) combines FG and RTE scores to pick examples for WR1. It also reuses the natural-product FG graph encoder to describe those examples.

## Training and reuse

In the [forward trainer](../engine/src/forward/trainer.py), each labeled example supplies a known structure, its acquisition conditions and a measured target spectrum. The three deployed fits minimize one minus the spectrum match, with a small numerical safeguard near zero. The [archived settings](../training/hyperparameters.json) specify 150,000 steps, batches of 128 and no wrong-structure ranking loss for these fits.

The [recipes](../training/recipes.json) then use forward predictions in several ways.

| Stage | Producer | Consumer |
| --- | --- | --- |
| `simulated` | Earlier FG-S1 checkpoint on the direct-ion grid | R4-50 training |
| `simulated` | Natural-product FG on the direct-ion grid | FP4 and WR1 training |
| `wr1` | Natural-product FG graph encoder | Analog bank features |
| `specialists` | All-adduct FG on the eight non-direct adducts | Extra Writer and, together with the direct examples, the ten-adduct Judge |

The [stage guide](../training-guide.txt) separates the development and full-data builds. Frozen replay loads the released weights and banks. It needs no new synthetic training set.
