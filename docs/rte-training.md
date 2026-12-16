# Training the round-trip encoder

[Network and scoring](rte.md) · [Stage guide](../training-guide.txt) · [Recipes](../training/recipes.json) · [Saved settings](../training/hyperparameters.json)

Start with a peak transformer that can predict a molecular fingerprint from a scan. Give it a new projection into a shared 256-dimensional space. Train it together with a structure encoder, a fragment matcher and two heads that can decode **either** side. Keep the final weights after 30,000 RTE updates.

This happens independently for the base and each D2z specialist. They start from the same **fingerprint reader** within each column below. D2z changes the available training scans. S119’s second specialist changes the random seed.

[Data preparation](#prepare-the-training-data) · [One batch](#draw-one-batch) · [Neural network and losses](#what-learns-in-one-update) · [Optimization](#optimize-and-save) · [Rebuild commands](#run-the-stages)

## Which fit to use

| Artifact | Development | Full-data refit |
| --- | --- | --- |
| Fingerprint reader | `pt-fp` | `pt-fp-all` |
| Prepared rows with fragments | `rte-rows-v2` | `rte-rows-everything-x` |
| Base, seed 0 | `rte-1b-all` | `rte-1b-all-everything` |
| D2z, seed 0 | `rtr-d2z` | `rtr-d2z-everything` |
| D2z, seed 42 | `rtr-d2z-s2` | `rtr-d2z-s2-everything` |

Use the left column for development features, with the exposure qualifications below. Use the right column for prediction. The `all` inside `rte-1b-all` means the linear join and fragment leg were combined. Look for `trained_on_everything` in `model.json` to establish training scope. In the [S109 manifest](../manifests/S109.json) the RTE weights are the base and seed 0. [S119](../manifests/S119.json) adds seed 42. The shared rebuild stage produces all three even when running only S109.

## Prepare the training data

### 1. Reconstruct the splits and reference tables

The [rebuild sequence](../train.py) prepares structures, catalogs and reference libraries from the [pinned snapshots](../training/inputs.json). The `panel` and `exclusions` stages rebuild the organizer splits and verify seven fields over the 6,182-row exclusion roster. The `corpus` stage assembles structure-only data and formula counts. The decoder prior is also built before RTE in the full sequence. Its weights belong to the writer.

**Development.** The fingerprint training library excludes validation structures. The fingerprint split reserves 2% of structure codes for tuning with seed 0. For the RTE rows, [held-rows](../training/cli/round_trip_encoder.py) gathers validation, tuning and organizer `o-new` structures. [HeldLookup](../training/src/round_trip_encoder/held_rows.py) checks structure keys, connectivity keys including tautomer matches, and the structure keys of products reachable by one edit in the two edit sets. Remove held structures from positives, explicit negatives and the structure-only draw. The catalog can retain tuning rows for diagnostics.

**Historical exposure matters.** The RTE row filters cannot remove examples the starting reader already saw. The historical `pt-fp` audit found 58 training structures that were tautomers of tuning structures. The supplied [fingerprint command](../training/cli/fingerprint.py) defaults to excluding tuning tautomers. Treat the archived initialization and a fresh fit as separate artifacts. Check the actual reader hash and connectivity overlap before claiming a clean held-out result.

**Full-data refit.** The `--everything` recipes admit eligible training spectra of validation and tuning structures. They have no tuning panel. The [training guard](../training/cli/round_trip_encoder.py) checks the scope of both reader and rows. The [model loader](../engine/src/round_trip_encoder/repository/round_trip_encoder_repository.py) rejects these checkpoints for local validation. Neither route needs hidden test answers.

### 2. Pretrain the reader

The first command of `fingerprint-dev` or `fingerprint` trains a [peak transformer](../training/src/fingerprint/trainer.py) to predict all 4,096 Morgan bits. Draw 1,024 structures per update, then one scan per draw. Optimize binary cross-entropy on the bit logits for 30,000 steps with AdamW, peak learning rate 0.001, zero weight decay, 5% warm-up and cosine decay toward zero. Development tracks tuning Tanimoto similarity between predicted and true fingerprints. The full-data fit keeps the last step.

[`SpectrumSide.load_reader`](../engine/src/round_trip_encoder/network.py) imports the peak projection, transformer, pooling, metadata projections and hidden layers. It drops the old output head. RTE initializes its 256-dimensional projection and normalization, structure encoder, fragment leg, two prediction heads and critic separately. The second fingerprint command trains `pt-fp-sep` or `pt-fp-sep-all` for a separate downstream feature. Neither initializes RTE.

### 3. Build the candidate lists once

The [row builder](../training/cli/round_trip_encoder.py) prepares the following data before optimization.

1. For development, build the VT0 derivative table and `rte-held-s1m`. Build isomers and the near-isomer table separately for each scope. The production RTE recipes set `with_rows=false`. They take real near rivals from the library, COCONUT and PubChem. The derivative table used to build the held set does not add a batch of derivative negatives.
2. Merge measured structures, real near isomers, the structure database and a sample of up to one million corpus structures. Compute formula counts, exact neutral masses and compressed Morgan bit indices. Exclude unreadable structures. Both row recipes use the default `all-2026-11` corpus and formula counts, including the full-data row recipe. The full-data run changes the eligible measured structures and near table.
3. Save per-target lists for the three negative draws below. Separately, prepare a [formula list](../engine/src/round_trip_encoder/formula_counts.py) for each catalog formula. Put the formula itself first, then the nearest alternatives within 10 ppm of its exact mass, at most **64 total**. Pad with −1. This training task uses the known formula to form its comparison set. Its accuracy cannot measure blind formula retrieval.
4. Run `rows-extend` to attach one-bond fragment masses and offsets. It also builds same-formula rivals without library spectra for tuning. The fragment matcher requires the extended rows. Supplying `rte-rows-v1` or `rte-rows-everything` directly to the selected trainer fails its check.

### 4. Attach the spectra

Keep scans in the [ten supported adducts](rte.md#how-the-entries-combine-scans) and exclude training scans with no valid peak after cleaning. Map each scan to a target by structure key.

The base reads the competition training file. D2z adds `--supplement enveda-zenodo`. The [reference reader](../engine/src/evaluation/public_references.py) filters by source eligibility and, during development, held status. The RTE loader keeps only nonempty scans whose structure is **already a training target**. This changes which scan can be drawn for that structure without adding new target identities. For example, an extra dehydrated scan can teach the encoder how the same structure appears under a different adduct.

The archived D2z training records contain 13,533 additional scans of 4,907 structures for development and 13,855 scans of 5,022 structures for the full refit. Both seeds in each scope used the same supplement. Check `identity.supplements.enveda-zenodo` in a newly trained model’s `model.json`. These counts describe the RTE join. Other trainers can apply different filters to the same library.

## Draw one batch

The [trainer](../training/src/round_trip_encoder/trainer.py) draws **512 measured pairs with replacement**. It first chooses a target structure uniformly and then one of that structure’s eligible scans uniformly. A structure with 40 scans has the same chance of selection as one with two. There is no chemistry balancing or simulated share in these six fits.

For each pair the [sampler](../training/src/round_trip_encoder/wrong_structures.py) supplies up to 32 explicit wrong structures.

| Source | Requested | Rule |
| --- | ---: | --- |
| Near isomers | 16 | Take the nearest real entries in the prepared order. |
| Same formula | 8 | Sample without replacement from up to 64 eligible structures. The stored list excludes the target, matches by known connectivity and identical bit hashes. Mask repeats of near isomers. |
| Same mass, different formula | 8 plus shortages | Draw without replacement from up to 64 database or training structures within 10 ppm. Use spare capacity when the first two groups come up short. |

For example, ten valid near isomers and six additional same-formula candidates leave room for **16** mass rivals. If the mass list holds only five, 21 rivals survive. The implementation allocates 16 + 8 + 32 = **56 slots**, then masks unused entries. The 56 columns leave space for the largest possible mass draw even if the near and formula lists are empty.

Finally draw **1,024 structure-only examples** from eligible sampled corpus keys, with replacement. They need no spectrum. Their role in this draw is to reconstruct their own bits and formula. A corpus key can also occur in a measured training row.

## What learns in one update

[![Identity uses the true pair, other batch targets and explicit rivals. Shared fingerprint and formula decoders read each vector separately. The critic trains on detached pairs.](rte-training.svg)](rte-training.svg)

The two arrows into a shared head represent **two calls with the same weights**. Each takes a single 256-vector. The [trainer’s losses method](../training/src/round_trip_encoder/trainer.py) decides which examples enter each call. The [loss functions](../training/src/round_trip_encoder/losses.py) implement masking and reduction.

### 1. Identify the true structure

Encode the scans as a 512 × 256 matrix Z. Encode the 512 paired structures as Z′, followed by every valid explicit rival and the structure-only examples. The initial in-batch score matrix is `Z @ Z′.T / 0.05`. Each row’s diagonal is its target. Append that row’s own rival logits. With all 56 padded rival slots the score matrix has shape **512 × 568**.

| Entry in row i | Logit | Mask |
| --- | --- | --- |
| Correct target i | 20 × cosine + fragment term | Always kept |
| Another batch target j | 20 × cosine | Mask if the two rows sampled the same target ID |
| Explicit rival of i | 20 × cosine + fragment term | Mask empty or rejected slots |

Apply cross-entropy over each row, then average the rows. A masked slot contributes zero probability. For a row with all 32 rivals and no repeated target, 544 logits compete. **Only 33 pairs need fragment matching** for that row. The diagonal and the close rivals get this expensive comparison. The other batch targets contribute through a matrix multiplication. At inference, each candidate scored with `whole` gets both terms.

### 2. Recover the fingerprint

[`FingerprintHead`](../engine/src/round_trip_encoder/network.py) maps 256 → 1,024 → 4,096 with ReLU in between. From z, its target is the paired structure’s binary Morgan fingerprint. Use mean binary cross-entropy with logits (BCE) across examples and bits. The selected recipes use uniform weights. From z′, reuse the same head to recover each encoded structure’s **own** bits, including all kept rivals and the 1,024 structure-only draws.

### 3. Rank the formula

[`FormulaHead`](../engine/src/round_trip_encoder/network.py) projects the input to 512 dimensions without a bias. For each of up to 64 formulas, take the dot product with its 512-dimensional vector from the structure encoder’s shared formula path. Divide by a positive learned temperature, initialized to 0.1. Mask padding and apply cross-entropy with target column zero.

From z, use the measured target’s formula list. From z′, reconstruct the formula for **each true structure, the first valid explicit rival per row if available, and every structure-only draw**. Each gets its own comparison list. If all rows have 32 rivals, that is 17,920 structure bit targets but only 2,048 structure formula targets. This limits the number of formula lists evaluated per update.

Recovering bits and formula from z′ is the **structure round trip**. Its weight is 0.5. The optional cycle would take soft predictions from z, encode them again and compare the resulting vector with candidates. All six fits explicitly set `--cycle-weight 0`.

### 4. Train the critic separately within the same step

For each pair concatenate `z`, `z′`, their elementwise product and their absolute difference. The critic maps 1,024 → 512 → 128 → 1, with ReLU after both hidden layers. Its cross-entropy compares the true pair with the next 31 batch targets in circular order and up to 32 explicit rivals. It masks repeated target IDs among the other rows and invalid rivals.

The trainer **detaches both vectors** first. This loss updates only the critic. Its logit never enters the deployed RTE whole score. The critic is also the only head here that takes both vectors together.

### 5. Sum the losses

```text
L = identity
  + bits_from_scan + formula_from_scan
  + 0.5 × (bits_from_structure + formula_from_structure)
  + critic
```

| Loss | Parameters receiving its gradient |
| --- | --- |
| Identity | Spectrum encoder, structure encoder and fragment leg |
| Bits from scan | Spectrum encoder and fingerprint head |
| Formula from scan | Spectrum encoder, formula head and shared formula path of E_c |
| Structure round trip | Structure encoder and both shared heads |
| Critic | Critic only |

There is no peak reconstruction loss in these fits. The fragment weights learn through the identity objective without targets for individual fragment assignments.

## Optimize and save

The [optimizer and schedule](../training/src/round_trip_encoder/trainer.py) use AdamW for 30,000 RTE updates per checkpoint. Each fit makes 15,360,000 measured draws with replacement, so a spectrum may appear many times.

| Setting | Selected value |
| --- | --- |
| Inherited spectrum reader | Peak learning rate 0.0001 |
| New projection and normalization, structure encoder, heads, critic and fragment leg | Peak learning rate 0.0003 |
| Schedule | Linear warm-up over 1,500 steps, then cosine decay toward 10% of each peak rate |
| Weight decay and clipping | Weight decay 0.01, global gradient norm clipped at 1 before the update |
| Random draws | Seed × 1,000,003 + step, with a separate generator for the batch |
| Measurement and checkpointing | Read every 2,000 steps. Checkpoint every 2,000 steps or after 20 minutes, and at the final step. |
| Export | `--keep last` selects step 30,000, even if an earlier tuning rate was higher |

Development logs distinguish rivals with and without library spectra, cosine versus whole score, and the same-formula panel. Inspect both kinds of rival. A network could learn that structures in the measured library are more likely to be targets, then fail when a catalog-only answer competes against them. The full refit has no held-out reading to select a checkpoint.

### The later simulated encoder

The downstream [`sim-encoder` stage](../training/cli/rte_simulated.py) starts `rtr-s1b-sim` from the **development base** after the forward model exists. It keeps 512 measured examples and adds `round(512 / 3) = 171` simulated examples per update for 10,000 steps. It fixes the structure encoder, both reconstruction heads and the fragment leg. The spectrum encoder adapts, and the detached critic can still train. The structure round trip and cycle are off. Simulated examples receive no fragment term because the generator used their own structures to create the peaks.

The [analog writer](../training/cli/writer_analog.py) can use this frozen reader for simulated training queries. Neither entry uses `rtr-s1b-sim` to score the PubChem window. The [serving profiles](rte.md#how-the-entries-combine-scans) route measured scans to the base and D2z fits.

## Run the stages

Run these commands from the repository root in the [locked environment](../README.rst). The first group prints the actual plan without launching training or reading competition files.

```bash
uv run --frozen python train.py rebuild both --through rte --dry-run
for stage in fingerprint-dev fingerprint rte-rows-dev rte-dev rte-rows rte; do
    uv run --frozen python train.py plan "$stage"
done
```

For a fresh reconstruction, use the [stage guide](../training-guide.txt) to prepare the required snapshots. `RUN` must name a **new directory outside the checkout**. The rebuild command launches all stages through the full RTE fits, including upstream preparation and decoder prior training. It is a substantial GPU workload.

```bash
export SOURCE=/path/to/source-snapshots
export RUN=/path/to/new-training-run
uv run --frozen python train.py init --source "$SOURCE" --data "$RUN"
uv run --frozen python train.py rebuild both --data "$RUN" --through rte
```

**Restart at a command boundary.** If the base fit completed and neither specialist started, run commands 2 and 3 of `rte` in that same run directory. The numbers are one-based and inclusive. Skip this if the full stage already completed.

```bash
uv run --frozen python train.py run rte --data "$RUN" --start 2 --stop 3
```

**Resume inside a fit.** A partially trained model needs its exact original command plus `--resume`. For example, to continue an interrupted full-data seed-42 specialist, first confirm the checkpoint exists in its model directory. With no checkpoint the CLI starts fresh.

```bash
uv run --frozen python train.py command --data "$RUN" \
    round_trip_encoder train rtr-d2z-s2-everything \
    --everything --rows rte-rows-everything-x --initialize-from pt-fp-all \
    --steps 30000 --batch-size 512 --cycle-weight 0 --structure-side linear \
    --fragment-leg --keep last --seed 42 --supplement enveda-zenodo --resume
```

The trainer checks the stored identity before restoring model, optimizer and scheduler. `training-runs.jsonl` records named stage commands and exit codes. The custom `command` route bypasses that log, so retain its invocation and output separately.

### Check the outputs before continuing

1. Under `$RUN/models/round_trip_encoder/<name>/`, inspect `weights.pt` and `model.json`. Confirm `rows_name`, `identity.initialized_from`, any supplements, `training.seed`, `kept_step`, `trained_on_everything` and `weights_sha256`. Development and serving models must keep their respective scopes.
2. Compare the three full-data configs against [training/hyperparameters.json](../training/hyperparameters.json). For an exact replay, compare the weight digests with the [S109](../manifests/S109.json) or [S119](../manifests/S119.json) inputs. A new fit can differ. The full `train.py compare` inventory also expects downstream models that do not yet exist at this boundary.
3. For the complete rebuild, continue with `uv run --frozen python train.py rebuild both --data "$RUN" --from-stage forward-dev`. Rebuild dependent features with the matching checkpoints. The formula-only replay starts with an existing RTE and cannot establish that the encoders themselves retrain identically.

The [verification record](../manifests/verification.json) covers visible replay and formula refitting. The complete sequence from raw snapshots through all neural fits remains unverified end to end.
