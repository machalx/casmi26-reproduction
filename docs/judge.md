# Judge · How much do the scans support a structure?

[System overview](../README.rst#system-architecture) · [RTE](rte.md) · [Writer](writer.md) · [Fragment generator](fragment-generator.md) · [CPU example](worked-example.md)

Suppose the catalog returns `CCCO` and the Writer proposes `CC(C)O`. Both satisfy C₃H₈O. A decoder might prefer one spelling even without seeing a scan. The Judge measures that preference, then measures how it changes when the peaks are visible.

[![FP4 scores the fixed tokens of CCCO with two invented scans and with the formula alone. The mean log score rises by 0.2842 when the scans are visible.](judge.svg)](judge.svg)

## Inputs and outputs

[`DecoderStructureJudge.log_probabilities`](../engine/src/decoder/judge.py) takes the preprocessed scans of **one molecule** and a list of complete candidate SMILES, in any proposal order. The [parser](../engine/src/decoder/structure_tokens.py) removes stereochemistry, canonicalizes each structure, and extracts its tokens, heavy-atom counts and total hydrogens. This supplies the formula even for a retrieved candidate outside the Writer's three hypotheses.

All three released judges use a four-layer peak reader and a six-layer causal decoder of width 384 with six attention heads. Each scan supplies its precursor m/z, adduct, peak positions and heights. Two [frozen networks](../engine/src/decoder/conditioning.py) add four tokens from the 4,096 predicted fingerprint probabilities and four from the 256-dimensional RTE scan vector. The judges receive no WR1 analog examples, Writer rank or database source label. The later rankers can use those other signals separately.

| Output | Meaning | Where it goes |
| --- | --- | --- |
| `given_spectra` | Mean of the candidate's sequence log probabilities over scans | `decoder_score` on a [pooled candidate](../engine/src/candidates/candidate_union.py) |
| `given_formula` | Sequence log probability with spectral evidence hidden | `decoder_formula_score` on the same candidate |
| `dec_net` | Scan mean minus formula-only score | Derived feature used to compare candidates within a query |
| `spectrum_log_probabilities` | One row per scan plus a final formula-only row, one column per candidate | [Shortlist features](../engine/src/candidates/wide_v5_features.py) capture variation across scans |

A structure that fails parsing, contains an unknown token or exceeds 200 structure tokens gets missing values. If the query has no scans, the method returns missing values for both scores. The matrix interface represents missing entries with `NaN`.

## How the Judge reads the answer one token at a time

The entire candidate is known, so the [decoder](../engine/src/decoder/network.py) can evaluate all positions in parallel. Each position sees only the prefix up to that point. This is called **teacher forcing**. For `CCCO` the targets are `C`, `C`, `C`, `O` and the end token. For example, after `CC`, the target is the third `C`. The decoder still sees the remaining atom budget.

1. For each scan, sum the log probabilities of the target tokens under the full vocabulary. Include the end token and ignore padding.
2. Repeat the same sequence with a learned no-spectrum token in place of the scan, masking the peaks, fingerprint and RTE inputs. The prefix and formula still constrain what the decoder expects.
3. Average the scan totals and subtract the formula-only total to get net support. The [implementation](../engine/src/decoder/judge.py) batches the hidden reading alongside the visible ones.

The [Writer](writer.md) searches over possible continuations and renormalizes probabilities over legal choices. The Judge scores the supplied sequence without that search mask. Even when both use FP4, the Writer's beam score and the Judge's sequence score answer different questions.

## Why subtract the baseline?

These are the FP4 results for the [two invented scans](worked-example.md). Higher log probabilities indicate greater support. The means and differences use unrounded scores.

| Candidate | Proton | Sodium | Mean with scans | Formula alone | Net support |
| --- | ---: | ---: | ---: | ---: | ---: |
| `CCCO` | −0.7305 | −0.6281 | −0.6793 | −0.9635 | +0.2842 |
| `CC(C)O` | −0.7396 | −0.9377 | −0.8387 | −0.8359 | −0.0028 |

With the peaks hidden, FP4 prefers the branched alcohol. The proton scan alone barely separates the two. The sodium scan shifts the mean toward the straight chain. A positive net score means that the structure became more likely under the decoder when given the scans. It gives no calibrated probability that the structure is correct.

## Which judges run, and when?

| Checkpoint | Scan vector | Job |
| --- | --- | --- |
| `ws-fp4-rte4-cd30-everything` (FP4) | Base RTE | Score the shared S109 pool and supply the main decoder scores on both S119 paths. FP4 also proposes structures in S119. |
| `ws-fp4-judge-disc-everything` (`disc`) | Base RTE | Compare close rivals after fine-tuning FP4 on groups containing Writer mistakes. |
| `ws-rtrd2z-10add-everything` (`rtr10`) | D2z, seed 0 | Add a view trained across all ten adducts, including on queries with direct scans. |

In [S109](../s109/src/pipeline/retrieval.py), the selector and five-component reranker use FP4 alongside RTE, fragment and retrieval evidence. In [S119](../engine/src/pipeline/retrieval.py), the retrieval and generation rankers first build a deduplicated union of up to 40 and 30 candidates respectively. The two extra judges each supply a scan mean and net support for the shortlisted structures. [Fusion](../engine/src/candidates/neon_fusion.py) uses these as separate inputs. A majority vote would lose the size and direction of the differences.

## How the judges learn

The [training recipes](../training/recipes.json) separate learning to read spectra from fitting a final ranking.

* **FP4** learns next-token prediction from the structure prior with measured and simulated scans. Its [reader training](../training/src/decoder/reader_trainer.py) sometimes hides the evidence, giving the model practice at the formula-only reading.
* **Discriminative FP4** starts from the FP4 checkpoint. The `rollouts` stage generates and verifies groups with a known structure and incorrect beam candidates. The [3,000-step fit](../training/cli/ws_judge_disc.py) rewards the correct sequence both by total score and by improvement per token over the parent. [Token prediction and KL penalties](../training/src/decoder/judge_disc.py) keep the visible and hidden readings close to the parent while it learns to separate rivals.
* **Ten-adduct Judge** uses the [specialist training path](../training/cli/writer_rtrd2z.py) with D2z and a mixture of simulated direct and non-direct acquisitions. This is a separate fit from the non-direct Writer.

The `s119-judges` stage scores a saved development union. The `s119-refit` stage then learns how to use those scores with the other evidence. See the [stage guide](../training-guide.txt) for the split boundaries and verification limits.
