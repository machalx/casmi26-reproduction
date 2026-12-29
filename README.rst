CASMI 2026 Training and Replay
==============================

Given all the tandem mass spectra (MS/MS) of one unknown molecule, **which
structures best explain the scans?** This repository trains and replays two
entries that return up to 25 ranked structures as SMILES strings. Kaggle scored
each molecule by the reciprocal rank of the first matching connectivity key,
with zero for a miss. The leaderboard reports the mean over molecules.

=====  =========================  ======  =======
Entry  Final selection            Public  Private
=====  =========================  ======  =======
S119   Selected, sixth place       0.475    0.455
S109   Submitted, unselected       0.467    0.483
=====  =========================  ======  =======

**Run the code** · `Setup <#start-here>`_ · `Training stages <training-guide.txt>`_ ·
`Verification <#visible-test-verification>`_

**Follow one molecule** · `RTE <docs/rte.md>`_ · `Writer <docs/writer.md>`__ ·
`Judge <docs/judge.md>`__ · `Fragment generator <docs/fragment-generator.md>`__ ·
`Worked example <docs/worked-example.md>`_

License and security
--------------------

I welcome OpenAI, Gemini, researchers and the wider community to use, study and
build on this work under the `MIT + NO CLAUDE License (MITNC-1.0) <LICENSE>`_.

**Anthropic and its affiliates are excluded.** Claude, Claude Code and other
Anthropic systems may not access or use this work for the benefit of Anthropic
or its affiliates. I consider any violation of Section 2 a **serious license
breach and a serious security risk**.

Section 2(c) allows independent users to choose their own tools for their own
non-Anthropic purposes. This gives Anthropic no right to retain the work,
train on it or use it for evaluation.

System architecture
-------------------

Follow one molecule from its scans to the ranked CSV in six steps. **S109**
combines retrieved and written structures in one pool. **S119** ranks two
pools separately and combines their shortlists at the end.

The steps show how information flows. The pipeline calls the round-trip
encoder (RTE) during retrieval and again as new candidates appear.

* **Green arrows carry structure scores.** They guide candidate retrieval,
  edits and formula selection in both entries.
* **Blue arrows carry scan vectors.** They feed S119's writers, WR1's analog
  search and both entries' judges. S109's Writer gets RTE evidence only
  through the selected formulas.

.. image:: docs/system.svg
   :alt: Six steps from scans to ranked structures. RTE scores guide retrieval and formula selection. RTE vectors feed S119's writers and both entries' judges. S109 reranks one pool. S119 ranks two pools and fuses their shortlists.
   :target: docs/system.svg

1. Read the scans
~~~~~~~~~~~~~~~~~

Group all MS/MS scans with the same ``molecule_id``. Each scan gives the
precursor mass-to-charge ratio (m/z), the ion form (adduct) and fragment
peaks with intensities. Use precursor m/z and adduct to estimate neutral
mass and find matching structures in the database and PubChem.

Both entries call ``[M+H]+`` and ``[M-H]-`` **direct** adducts. The other
eight supported forms, including ``[M+Na]+``, are **non-direct**.

2. Follow the two RTE outputs
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**One score per structure.** Given the scans and a candidate, RTE compares
their vectors and checks individual peaks against ions from one-bond cuts.
It combines the scan scores into a single value for that candidate. Step 3
uses this value to rank hits and formulas. Step 5 reuses the scores for
ranking and applies the same scorer to new proposals.

**One vector per scan.** Given just a scan, the
`frozen RTE encoder <engine/src/decoder/conditioning.py>`_ returns 256 values.
WR1 uses the base vector to find analogs in step 3. Each decoder that reads
RTE projects its vector into four memory tokens. A separate fingerprint
model predicts likely atom neighborhoods and supplies four more tokens.

For example, S119 averages two specialists' **scores** for a sodium scan.
WR1 and FP4 still read the base encoder's **vector** for that scan. The
discriminative Judge also reads the base vector. The extra writer and
ten-adduct Judge use the D2z specialist from seed 0.

See the `RTE network guide <docs/rte.md>`_ for the calculation and the
`RTE training guide <docs/rte-training.md>`_ for losses and checkpoints.

3. Retrieve structures and select formulas
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **Formula ranker.** Each formula gets a `vote <engine/src/candidates/tower_formula_selector.py>`_
  from its highest-scoring eligible database structure, when one exists.
  The `formula ranker <engine/src/candidates/learned_formula_selector.py>`_
  combines these votes with mass error, counts and peak evidence. It can also
  consider formulas with no database hit. Up to three formulas go to the Writer.
* **Retrieval and edits.** RTE orders the `database matches <engine/src/candidates/structure_score_generator.py>`_
  and the `PubChem window <engine/src/candidates/pubchem_generator.py>`_.
  Up to 1,500 PubChem hits reach a chooser that uses fragment generator
  evidence when available and initially keeps up to 250. RTE also helps
  `select edit parents and score their products <engine/src/candidates/edit_generator.py>`_.
* **WR1 analogs in S119.** The base RTE scan vector queries the
  `analog bank <engine/src/decoder/analog_bank.py>`_ for up to four spectral
  and four catalog neighbors. RTE and fragment generator scores can place
  `current database or PubChem hits <engine/src/pipeline/catalog_analog_bridge.py>`_
  in up to two of those catalog slots. Only WR1 reads these examples.

4. Propose structures
~~~~~~~~~~~~~~~~~~~~~

**Retrieved structures** include database hits and edits. A separate
`library search <engine/src/candidates/spectral_library_generator.py>`_
adds evidence by comparing measured peaks with reference spectra using
cosine similarity. A retrieved structure can reach the final list even
if the Writer never proposes it.

Writer
^^^^^^

For each selected formula, the Writer searches for structures that fit the scans.
It extends partial SMILES strings while tracking the atoms left to use.
For C₃H₈O the prefix ``CC`` can become ``CCCO`` or ``CC(C)O``. Each finished
string must parse and match the atom counts.

.. list-table::
   :header-rows: 1

   * - Entry and Writer
     - Scan coverage
     - Inputs beyond scans and formula
   * - S109 · R4-50
     - All adducts
     - None. RTE guides the formula choice upstream.
   * - S119 · WR1
     - All adducts
     - Base RTE vector, predicted fingerprint and retrieved analogs
   * - S119 · FP4
     - All adducts
     - Base RTE vector and predicted fingerprint
   * - S119 · D2z writer
     - Only when every scan is non-direct
     - D2z RTE vector and predicted fingerprint

The `Writer guide <docs/writer.md>`_ explains how beam search produces the
candidate lists. S119 can skip writing and use retrieval alone near its
time limit.

5. Score candidates
~~~~~~~~~~~~~~~~~~~

**S109** pools retrieved, edited and written structures. **S119** keeps
retrieval and generation separate. If the Writer reproduces a PubChem hit
that missed the initial cut, that hit can rejoin the retrieval pool.

Each pool uses the RTE structure scores from step 2 alongside two other
comparisons. The fragment generator predicts a spectrum from a structure.
The Judge measures how strongly the scans support that structure.

Fragment generator
^^^^^^^^^^^^^^^^^^

The fragment generator (FG) takes a structure, its adduct and available
instrument and collision energy settings. It predicts how intensity splits
across possible fragment ions. A separate scorer matches that prediction
to the observed peaks. The selector and rankers see the overall match and
how much predicted intensity lands on each peak.

FG also supplies simulated training spectra and graph features for WR1's
analogs. The `fragment generator guide <docs/fragment-generator.md>`_ shows
how a bond cut becomes a predicted peak and how this differs from RTE's
one-bond matcher.

Judge
^^^^^

The Judge takes the scans and a complete SMILES from either source. It
derives the formula from the candidate itself and scores the sequence
with each scan, its RTE vector and its predicted fingerprint. It then
scores the same sequence with the spectral inputs hidden.

Subtracting the formula-only score from the mean scan score measures how
much the scans favor that structure. Both entries use FP4 as a Judge.
In S119 the same checkpoint also writes proposals in step 4. The
`Judge guide <docs/judge.md>`_ explains both readings and the extra judges
used in step 6.

6. Rank and return the predictions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **S109** orders the combined pool with a selector. Four boosted tree
  models and a set transformer rerank up to 50 distinct eligible candidates.
* **S119** ranks each pool and keeps up to 40 retrieval candidates and
  30 generation candidates for the
  `combined shortlist <engine/src/candidates/wide_v6_arbitrator.py>`_.
  After deduplication by connectivity key, the discriminative and ten-adduct
  judges score the union. `Learned fusion <engine/src/candidates/neon_fusion.py>`_
  combines both rankings with the evidence.

Both entries can use their first shortlist to propose new regioisomers or
PubChem edits and rerank if any qualify. In S119 this second pass runs on the
retrieval side before fusion. Each entry returns **up to 25 ranked SMILES
with distinct connectivity keys** per molecule.

The `worked example on CPU <docs/worked-example.md>`_ follows the same two
invented scans through the models and compares their scores for two isomers.

Where to read the code
~~~~~~~~~~~~~~~~~~~~~~

* `run.py <run.py>`_ selects replay, formula refitting or a full rebuild.
  `reproduce.py <reproduce.py>`_ verifies the frozen inputs and assembles
  each entry in isolation.
* `engine/ <engine/>`_ contains the shared implementation and S119 defaults.
  For S109, files in `s109/ <s109/>`_ replace the matching paths in that tree.
  Compare the `S109 profile <s109/src/pipeline/release.json>`_ and
  `S119 profile <engine/src/pipeline/release.json>`_ to see which models run.
* The `pipeline builder <engine/src/pipeline/builder.py>`_ wires the models
  together. Follow one query through `S109 retrieval <s109/src/pipeline/retrieval.py>`_ or
  `S119 retrieval <engine/src/pipeline/retrieval.py>`_ from proposal to ranking.
* `train.py <train.py>`_ overlays `training/ <training/>`_ on the shared code
  and runs the `stage recipes <training/recipes.json>`_. The manifests
  for `S109 <manifests/S109.json>`__ and `S119 <manifests/S119.json>`__
  identify the exact files for replay.

Visible-test verification
-------------------------

On one RTX 5070 Ti, each submitted pipeline produced 25 different connectivity
keys for each of the 400 visible molecules. The table compares each entry with
a second run in which its shared formula ranker was retrained from the verified
feature rows. Every other model was frozen. The figures describe output agreement.

=====  ===============  ================  ================  =================
Entry  Replay minutes   Same first guess  Same ordered 25   Same candidate set
=====  ===============  ================  ================  =================
S109   40.2             400 / 400         400 / 400         400 / 400
S119   46.3             400 / 400         399 / 400         400 / 400
=====  ===============  ================  ================  =================

The S109 CSV matched byte for byte. S119 exchanged positions 5 and 6 for one
molecule. The formula fit repeated exactly from the regenerated rows on this
machine. Its model file differed from the original Kaggle asset. The hidden
scores at the top of this page apply only to the submitted models.

Start here
----------

Use Linux, Python 3.13, uv and a CUDA-capable NVIDIA GPU. Run from the repository root.
Keep all inputs and outputs outside this directory. Load only trusted checkpoints.

.. code-block:: bash

   uv sync --frozen
   uv run --frozen python -m unittest discover -s tests -v
   export COMPETITION=/path/to/competition
   export ASSETS=/path/to/frozen-assets

The competition directory contains the original train.parquet and test.parquet from
the `competition <https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/data>`_.
The separate authorized asset pack contains 159 unique files, about 9.15 GB.
The two entries share many files. Each file in the portable pack is named by its SHA-256 digest.

The `repository license <LICENSE>`_ covers the original code and documentation.
Third-party material retains its existing license.
Competition data, external datasets and the frozen model and reference pack
are distributed separately under their own terms.

1. Reproduce the submitted pipelines
-------------------------------------

.. code-block:: bash

   uv run --frozen python run.py replay --data "$COMPETITION" --assets "$ASSETS" --out ../replay

This verifies the files, assembles each version in isolation, runs each model on
the entire visible test, checks the CSVs and saves report.json. The visible test
contains 400 molecules. The original Kaggle notebook preview ranked its first
24 visible molecules for an execution check. The hidden scoring run processed the
entire test. Only the organizers can rerun and score that hidden set.

Use a new output directory per run. Choose one entry with --release S109 or
--release S119. One GPU is the default. Specify --parts 2 for two GPUs as
in the submitted notebooks. Hardware, batching and floating point differences can
change the order of lower-ranked candidates. An authorized organizer can supply
--test /path/to/hidden/test.parquet. The original training and asset digests
are still required. S119 retains its original 7.8-hour budget.

2. Rebuild the formula model and run inference
----------------------------------------------

.. code-block:: bash

   export CORPUS=/path/to/prepared/decoder/corpora/all-2026-11-everything/structures.parquet
   uv run --frozen python run.py formula --data "$COMPETITION" --assets "$ASSETS" --corpus "$CORPUS" --out ../refit

This route starts from the original training spectra, the prepared structure corpus,
the search and formula-count tables and the trained round-trip encoder. It rebuilds
the training examples and fits five LightGBM models. The deployed formula ranker is
excluded from the input list. The refitted model is used for prediction under a
recalculated run fingerprint. The other models remain frozen. Use --require-exact
to stop if the formula file differs from the submitted model.

The corpus is produced in the corpus stage or may be obtained from an authorized
holder. To repeat the fit from the exact derived training rows, replace --corpus
with --rows /path/to/previous/training. This verifies all three files against
manifests/formula-rows.json. The derived rows stay outside Git.

This refit produced a different model on the verification machine. Its leading
formula agreed with the original on 4,888 of 4,893 calibration queries. This is
agreement between models on the same features. It does not measure held-out
structure identification accuracy. Use replay for the submitted models.

.. code-block:: bash

   uv run --frozen python compare_formula.py --assets "$ASSETS" --training ../refit/training

3. Prepare the data and retrain all components
----------------------------------------------

.. code-block:: bash

   export SOURCE=/path/to/source-snapshots
   uv run --frozen python train.py inputs --source "$SOURCE"
   uv run --frozen python train.py rebuild both --dry-run
   uv run --frozen python run.py scratch --data "$SOURCE" --out ../new-fit

This long reconstruction starts with the 52 files in training/inputs.json and
takes no frozen model pack. It trains the shared components once, then fits and
runs the two ranking pipelines. Read `the stage guide <training-guide.txt>`_
before allocating compute. It covers the data releases, checkpoint boundaries,
commands and the limits of the available verification. The complete production
retraining sequence has not been validated in one uninterrupted run.

Outputs and checks
------------------

The main outputs are S109.csv, S119.csv and report.json in the requested folder.
Each CSV has the columns molecule_id and smiles. Guesses are separated
by semicolons. The checker rejects missing, extra or duplicate molecule IDs,
empty lists, repeated strings, excessive guesses and fallback rows. It does not
use answer labels.

.. code-block:: bash

   uv run --frozen python run.py check --data "$COMPETITION" --out ../replay

For a slower chemistry check, parse every candidate and deduplicate by the
competition connectivity rule. The optional comparison reports rank agreement
against a second set of predictions on the same molecules.

.. code-block:: bash

   uv run --frozen python check_predictions.py --test "$COMPETITION/test.parquet" --predictions ../replay
   uv run --frozen python check_predictions.py --test "$COMPETITION/test.parquet" --predictions ../refit --against ../replay

See `verification results <manifests/verification.json>`_ for the measured
checks and their scope. The original serving configurations are in
engine/src/pipeline/release.json and s109/src/pipeline/release.json.
The S119 profile retained the internal name s117-super-engine.
