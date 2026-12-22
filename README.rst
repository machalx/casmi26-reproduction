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

Both entries retrieve structures from reference data and write new ones
from the scans. **S109** ranks the proposals together. **S119** ranks
retrieved and generated structures separately before combining the lists.

The round-trip encoder (RTE) helps with both tasks. Follow the **green arrows**
from the structure score to retrieval and formula selection. The **blue arrows**
trace the scan vector to S119's writers, WR1's analog search and both entries'
judges.

.. image:: docs/system.svg
   :alt: RTE scores guide retrieval, edits and formula selection for both entries. Scan vectors also feed S119's writers, WR1's analog search and both entries' judges. S109 reranks one pool. S119 ranks two pools and fuses their shortlists.
   :target: docs/system.svg

The diagram shows the usual inference path. Each writer and judge also
reads the measured peaks directly. A separate fingerprint model predicts
which atom neighborhoods the scan supports. S119 can skip writing and use
retrieval alone when it approaches its time limit.

Where candidates come from
~~~~~~~~~~~~~~~~~~~~~~~~~~

A query groups scans by ``molecule_id``. Each scan gives a precursor mass-to-charge
ratio (m/z), the ion form (adduct) and fragment peaks with intensities.
Different adducts can put the same neutral molecule at different precursor m/z
values. The pipeline uses them to estimate its mass. Both entries call
``[M+H]+`` and ``[M-H]-`` direct adducts. The other eight supported forms,
including ``[M+Na]+``, are non-direct.

* **Database and PubChem.** First find structures that fit the mass.
  RTE orders the `database matches <engine/src/candidates/structure_score_generator.py>`_
  and the `PubChem window <engine/src/candidates/pubchem_generator.py>`_.
  Up to 1,500 PubChem structures reach a chooser that uses fragment generator
  evidence when available and initially keeps up to 250. RTE also helps
  `select edit parents and score their products <engine/src/candidates/edit_generator.py>`_.
* **Spectral library.** A separate `library search <engine/src/candidates/spectral_library_generator.py>`_
  compares observed peaks against reference spectra by cosine similarity.
  A candidate can have both a strong library match and a high RTE score.
* **Formula selection.** For each formula represented among eligible database
  matches, the `formula vote <engine/src/candidates/tower_formula_selector.py>`_
  uses the highest RTE score among those structures. The
  `formula ranker <engine/src/candidates/learned_formula_selector.py>`_ combines
  these votes with mass error, counts and peak evidence. It can also consider
  formulas with no database hit. The Writer takes up to three atom budgets.

Round-trip encoder (RTE)
~~~~~~~~~~~~~~~~~~~~~~~~

* **With a scan and a structure**, RTE compares their vectors and checks
  peaks against ions from one-bond cuts. Both entries combine the scores
  across scans. This supplies the retrieval and formula signals above.
  The rankers can reuse those scores and score newly generated structures.
* **With a scan alone**, the `frozen RTE encoder <engine/src/decoder/conditioning.py>`_
  produces a 256-dimensional vector. Each decoder that uses RTE projects
  it into four memory tokens. Four more tokens carry the predicted fingerprint.
  WR1 also uses the base RTE vector to `search for analogs <engine/src/decoder/analog_bank.py>`_.

For example, S119 averages two RTE **scores** for a sodium scan. WR1 and
FP4 still read the base encoder's **vector** for that scan. The extra writer
and ten-adduct Judge read the D2z vector from seed 0.

The `RTE network guide <docs/rte.md>`_ traces two isomers through the encoders
and the fragment matcher. The `RTE training guide <docs/rte-training.md>`_
covers the losses, shared heads and three checkpoints.

Writer
~~~~~~

**Scans and a formula in, proposed structures out.** The Writer predicts the
next SMILES token while tracking the atoms left to use. It keeps several
partial strings alive at once. For C₃H₈O, the same prefix ``CC`` can lead to
``CCCO`` or ``CC(C)O``. A completed string must parse and match the atom counts.

S109's R4-50 reads the scans and a formula. RTE influences the formula
choice, but R4-50 receives no RTE vector. S119's WR1 and FP4 also receive
the scan vector and predicted fingerprint. WR1 alone sees analogs. Its
`catalog search <engine/src/pipeline/catalog_analog_bridge.py>`_ can fill
two of four catalog slots with current database or PubChem hits using RTE
and fragment generator scores. If every scan has a non-direct adduct,
S119 adds a third writer. The `Writer guide <docs/writer.md>`_ shows the
decoder, search rules and how the finished lists enter each pipeline.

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
* **S119** keeps written-only proposals out of the retrieval pool. A Writer
  match can bring back a PubChem hit that missed the initial cut. Up to
  40 retrieval candidates and 30 generation candidates enter the
  `combined shortlist <engine/src/candidates/wide_v6_arbitrator.py>`_.
  The pipeline merges by connectivity key, scores the union with two
  additional judges and applies `learned fusion <engine/src/candidates/neon_fusion.py>`_.

Both entries can use their first shortlist to propose new regioisomers
or PubChem edits. If new candidates qualify, the pipeline reranks the
expanded pool. In S119 this second pass runs on the retrieval side before
the two lists are combined.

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
