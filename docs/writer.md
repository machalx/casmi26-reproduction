# Writer · Which structures could fit these scans?

[System overview](../README.rst#system-architecture) · [RTE](rte.md) · [Judge](judge.md) · [Fragment generator](fragment-generator.md) · [CPU example](worked-example.md)

A formula specifies how many atoms to use. It leaves the bonds open. With C₃H₈O the Writer can make an alcohol such as `CCCO` or an ether such as `CCOC`. It can propose either even if the database search missed it. The scans help decide which partial strings to pursue first.

[![Writer inputs, memory, six decoder layers and beam search for a C₃H₈O prefix.](writer.svg)](writer.svg)

## What goes into a search

The [formula selector](../engine/src/candidates/learned_formula_selector.py) estimates the neutral mass from the precursor readings and adducts. It ranks competing formulas using [mass errors, counts, composition, peak explanations and RTE votes](../engine/src/candidates/formula_features.py). If it has nothing to rank, it falls back to the formulas proposed by the structure search.

[`written_for_hypotheses`](../engine/src/decoder/writer.py) takes one molecule's preprocessed scans and up to three selected formulas in the released pipelines. It returns **one list per formula**. Each item contains a canonical SMILES and a score. The search also needs a vocabulary and a table of allowed atom connections from the decoder release. Formula confidence enters later when the pipeline combines lists.

All writers read the precursor m/z, adduct, peak m/z values and intensities. The other inputs depend on the checkpoint. Here and below, **direct** means `[M+H]+` or `[M-H]-`.

| Entry and query | Writer checkpoint | Additional information per scan |
| --- | --- | --- |
| S109, all | `r4-50-everything` | Peaks and precursor alone supply the spectral evidence. RTE can influence the formula choice upstream. |
| S119, all | `wr1-analog-rag-v2-everything` | Predicted fingerprint, base RTE vector, analogs and neutral-loss flags for the proposed formula |
| S119, all | `ws-fp4-rte4-cd30-everything` | Predicted fingerprint and base RTE vector |
| S119, only when every scan is non-direct | `wr-adduct10-rtrd2z-v2-everything` | Predicted fingerprint and the seed-0 D2z RTE vector |

The [builder](../engine/src/pipeline/builder.py) adds the specialist to the two regular S119 writers. The [generator](../engine/src/candidates/written_generator.py) chooses that three-member ensemble for the whole molecule. A mixture of proton and sodium scans still uses two writers.

## How a scan becomes decoder memory

Memory is the set of vectors the decoder can consult at each step. The [network](../engine/src/decoder/network.py) builds it separately for each scan.

1. **Represent the peaks.** For each of up to 128 peaks, encode its m/z and its distance below the precursor with 48 sine and cosine pairs apiece. Add the preprocessed height and its square root. This gives `96 + 96 + 2 = 194` values. Project them to width 384. A separate precursor token carries precursor m/z, adduct and an indicator for measured or simulated data.
2. **Read the scan.** Four transformer layers with six heads each let the peaks and precursor attend to each other. Mask empty peak positions. R4-50 uses this memory directly.
3. **Add the S119 inputs.** Two [frozen networks](../engine/src/decoder/conditioning.py) independently read the scan. One predicts 4,096 fingerprint bit probabilities. The other produces a 256-value RTE vector. Each vector has four learned projections, giving eight extra tokens of width 384. The RTE input here is available before a candidate exists.
4. **Read the prefix.** Each step adds the current token embedding, position and a projection of the remaining heavy atoms by element plus the formula's total hydrogen count. Six causal decoder layers with six heads each read earlier tokens and attend to the memory. The output layer produces one score per vocabulary token.

### How WR1 uses a retrieved analog

The [analog bank](../engine/src/decoder/analog_bank.py) uses the base RTE scan vector to find neighbors along two paths. One compares the query with stored spectra of known structures. The other compares it with encoded catalog structures. Each path supplies up to four examples per scan.

S119 also runs the current database and PubChem search **before** WR1. The [catalog selection code](../engine/src/pipeline/catalog_analog_bridge.py) considers up to 64 hits for fragment scoring, adds standardized RTE and [FG](fragment-generator.md) scores and checks the mean RTE cosine against 0.30. At most two of the four catalog slots can take these hits. Two stay reserved for bank neighbors and the bank can fill gaps.

An analog token combines a Morgan fingerprint, 1,152 graph features from the natural-product FG encoder, mass, similarity, source, rank and differences from the target formula. WR1 can use a related structure with a different mass. When the proposed formula changes, it recomputes the formula differences and neutral-loss flags while reusing the neighbors. The analog supplies context. The same atom budget and completion checks apply to every proposal.

## From a prefix to a candidate

Consider the prefix `CC` under C₃H₈O. One carbon and one oxygen remain. Extending to `CCC` leaves only oxygen. Opening a branch allows `CC(C)O`. Extending to `CCO` can lead to `CCOC`. A nitrogen or an immediate end token would violate the budget.

At each step the [beam search](../engine/src/decoder/writer.py) averages next-token log probabilities over scans. The [action limiter](../engine/src/decoder/action_limiter.py) checks atom counts, valence, allowed connections, branches and ring closures. The Writer masks forbidden moves, normalizes over the legal choices and adds the chosen log probability to each prefix's running total.

The beam holds up to **40 active prefixes** per formula and writer. The search has a stopping target of 160 finishes and a length limit of `min(200, 4 × heavy atoms + 8)`. It can run out of legal continuations sooner. The [structure parser](../engine/src/decoder/structure_tokens.py) strips stereochemistry and canonicalizes the result. Among valid spellings with the required heavy atoms and hydrogens, each canonical SMILES keeps its best score.

## Where the finished strings go

| | S109 | S119 |
| --- | --- | --- |
| Combine the lists | Add the log formula weight to the R4-50 score. | Pool the [member lists](../engine/src/decoder/ensemble.py) by rank. For the [formula merge](../engine/src/candidates/written_keep.py), a member's rank `r` contributes weight proportional to `(2 + r)⁻²`. Missing members contribute zero. Combine with formula confidence. |
| Admit candidates | The [S109 generator](../s109/src/candidates/written_generator.py) considers the first 25 written proposals, checks novelty and mass, and sends accepted structures to the shared pool. | The [S119 pipeline](../engine/src/pipeline/retrieval.py) retains the full finished beam before that cut. A PubChem hit can regain a place on the retrieval side. Novel mass-compatible structures compete on the generation side, along with products from crossover and attachment relocation. |
| Decide the order | The final reranker considers up to 50 distinct candidates from all sources. | The generation side has up to 30 places before fusion with up to 40 retrieval candidates. |

The [Judge](judge.md) can evaluate any readable candidate, including structures the Writer missed. Even when FP4 does both jobs, its Judge score uses a different calculation.

## How the writers learn

The [recipes](../training/recipes.json) first train a structure-only prior in two rounds of 100,000 steps. The [reader trainer](../training/src/decoder/reader_trainer.py) learns to predict the next token from a known prefix, with cross-entropy over target tokens. It mixes measured examples, [simulated spectra](fragment-generator.md#training-and-reuse) and structure-only examples. Hiding spectral evidence on some examples also trains the formula-only behavior used by the Judge.

| Stage | Full-data fit | What changes |
| --- | ---: | --- |
| `r4` | 40,000 steps | Add a peak reader to the prior. The synthetic spectra come from the earlier FG-S1 model. |
| `fp4` | 120,000 steps | Add fingerprint and RTE inputs. Drop each input stream with probability 0.30 during training. |
| `wr1` | 90,000 steps | Build the two retrieval banks, train with analogs and add an auxiliary fingerprint loss. |
| `specialists` | 10,000 steps for the extra writer | Start from FP4, reset the RTE projection and adapt to non-direct scans with D2z. |

See the [archived settings](../training/hyperparameters.json), [WR1 trainer](../training/cli/writer_analog.py), [non-direct trainer](../training/cli/writer_nondirect.py) and [stage guide](../training-guide.txt) for inputs and rebuild order. To see the three C₃H₈O proposals with the released R4-50 weights, run the [CPU example](worked-example.md).
