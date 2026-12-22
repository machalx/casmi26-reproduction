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

System architecture
-------------------

Both entries look for structures in reference data and write new ones from
the scans. **S109** puts the proposals on one shortlist. **S119** ranks
retrieved and generated candidates separately before combining the lists.
The round-trip encoder (RTE) supplies evidence along both paths. The final
rankers decide which structures reach the CSV and in what order.

.. image:: docs/system.svg
   :alt: Scans feed retrieval and formula-guided writing. RTE, the Judge and the fragment generator supply evidence for S109's shared shortlist or S119's two lists and learned fusion.
   :target: docs/system.svg

Where candidates come from
~~~~~~~~~~~~~~~~~~~~~~~~~~

A query groups scans by ``molecule_id``. Each scan gives a precursor mass-to-charge
ratio (m/z), the ion form (adduct) and fragment peaks with intensities.
Different adducts can put the same neutral molecule at different precursor m/z
values. The pipeline uses them to estimate its mass. Both entries call
``[M+H]+`` and ``[M-H]-`` direct adducts. The other eight supported forms,
including ``[M+Na]+``, are non-direct.

* **Retrieval and edits.** Search spectral libraries, the structure database
  and PubChem. Compare nearby structures, then try local changes such as moving
  a group to a different position. These candidates can reach the ranking even
  if the Writer never proposes them.
* **Formula selection.** The `formula ranker <engine/src/candidates/learned_formula_selector.py>`_
  combines mass error, formula counts, peak evidence and votes from structures
  scored by RTE. It gives the Writer up to three possible atom budgets. A formula
  such as C₃H₈O still leaves several ways to connect the atoms.

Round-trip encoder (RTE)
~~~~~~~~~~~~~~~~~~~~~~~~

RTE supplies two kinds of evidence at different points in the pipeline.

* **Before there is a candidate**, RTE encodes each scan as a 256-dimensional
  vector. The S119 writers and both entries' judges read it alongside the
  peaks. S119 also uses this vector to find similar examples for WR1.
* **Once there is a candidate**, RTE compares the scan vector with a structure
  vector and checks individual peaks against ions from one-bond cuts. The
  resulting score helps search PubChem, choose structures to edit, vote on
  formulas and rank candidates.

The `RTE network guide <docs/rte.md>`_ traces two isomers through the encoders
and the fragment matcher. The `RTE training guide <docs/rte-training.md>`_
covers the losses, shared heads and three checkpoints.

Writer
~~~~~~

**Scans and a formula in, proposed structures out.** The Writer predicts the
next SMILES token while tracking the atoms left to use. It keeps several
partial strings alive at once. For C₃H₈O, the same prefix ``CC`` can lead to
``CCCO`` or ``CC(C)O``. A completed string must parse and match the atom counts.

S109 uses R4-50, which reads the peaks directly. S119 combines WR1 and FP4.
Both read an RTE scan vector and predicted fingerprint bits that describe
likely atom neighborhoods. WR1 also sees retrieved analogs. If every scan has
a non-direct adduct, S119 adds a third writer. The `Writer guide <docs/writer.md>`_
shows the decoder, search rules and how the finished lists enter each pipeline.

Judge
~~~~~

**Scans and a complete structure in, sequence scores out.** The Judge derives
the formula from the candidate itself. It scores the same SMILES once with
each scan and once with the spectral inputs hidden. Subtracting the formula-only
score from the mean scan score shows how much the observations favor that
structure. The Judge can score a catalog hit as easily as a Writer proposal.

Both entries use FP4 as a Judge. In S119 the same checkpoint also writes
proposals. S119 runs two additional judges on the combined shortlist.
The `Judge guide <docs/judge.md>`_ explains both passes and where the three
judges contribute.

Fragment generator
~~~~~~~~~~~~~~~~~~

**A structure and measurement conditions in, a predicted spectrum out.**
The fragment generator (FG) uses the adduct, instrument and collision energy
when available. It cuts the candidate graph and predicts how the ion intensity
splits across possible fragments. A separate scorer matches those predictions
to the observed peaks. The selector and rankers see both the overall match
and how much intensity each candidate predicts at individual peaks.

FG also supplies simulated training spectra. In S119 it helps choose analogs
for WR1 and provides graph features for those examples.
The `fragment generator guide <docs/fragment-generator.md>`_ follows a bond cut
to a predicted peak and explains how this differs from RTE's fragment matcher.

How the final order is chosen
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **S109** combines retrieved, edited and written structures. The selector
  orders the pool. Four boosted tree models and a set transformer rerank
  up to 50 distinct eligible candidates using evidence across the shortlist.
* **S119** keeps up to 40 candidates on the retrieval side and 30 on the
  generation side. The two sides can share evidence. For example, a structure
  found by both searches can earn support from the Writer while retaining its
  retrieval slot. The pipeline merges by connectivity key, scores the union
  with the extra judges and applies `learned fusion <engine/src/candidates/neon_fusion.py>`_.

The `worked example on CPU <docs/worked-example.md>`_ uses the same invented
scans throughout. It shows why the models can value a peak differently and
why their scores have different scales.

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
The `MIT License <LICENSE>`_ covers the code and documentation in this repository.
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
