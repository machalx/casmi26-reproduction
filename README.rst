CASMI 2026 Training and Replay
==============================

The two entries rank up to 25 candidate structures from tandem mass spectra.
Kaggle scored mean reciprocal rank by connectivity key.

=====  =========================  ======  =======
Entry  Final selection            Public  Private
=====  =========================  ======  =======
S119   Selected, sixth place       0.475    0.455
S109   Submitted, unselected       0.467    0.483
=====  =========================  ======  =======

S109 uses a shared 50-candidate pool, an autoregressive writer, a fingerprint-conditioned judge and a five-component ranker.
S119 separates retrieval and generation, conditions its writer on retrieved analogs and combines three judges with a learned fusion model.
Both use a round-trip encoder and a formula ranker.

Inside the round-trip encoder
-----------------------------

.. image:: docs/rte-neurons.svg
   :alt: Scan and structure encoders produce two unit vectors. A learned match between individual peaks and one-bond ions contributes to their score.
   :target: docs/rte.md

The `network guide <docs/rte.md>`_ follows two isomers from their peaks and
fingerprints to a score. The `worked example <docs/rte.md#worked-example-with-two-isomers>`_
shows how six attention heads read the first of two invented scans.
The `training guide for RTE <docs/rte-training.md>`_ explains how to draw each
batch, train the shared prediction heads and rebuild all three checkpoints.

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
