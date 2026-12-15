"""CASMI organizer new splits."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import typer

from src.chem.connectivity_key import ConnectivityKeyer
from src.decoder.repository.structure_decoder_repository import MODELS_DIRECTORY as DECODER_MODELS
from src.encoder.repository.spectrum_encoder_repository import MODELS_DIRECTORY as ENCODER_MODELS
from src.evaluation.organizer_new_cell import (
    ORGANIZER_NEW_FILE,
    ORGANIZER_NEW_LIBRARY,
    OrganizerNewSplitter,
    is_organizer_new_split,
    named_networks,
    networks_trained_with,
    with_query_rows,
)
from src.evaluation.public_references import ACCESSION
from src.evaluation.repository.organizer_new_cell_repository import OrganizerNewCellRepository
from src.evaluation.validation_split import ValidationSplit
from src.fingerprint.repository.fingerprint_model_repository import MODELS_DIRECTORY as FINGERPRINT_MODELS
from src.forward.repository.fragment_generator_repository import MODELS_DIRECTORY as FORWARD_MODELS
from src.joint.repository.joint_encoder_repository import MODELS_DIRECTORY as JOINT_MODELS
from src.pipeline.datamodels import PipelineProfile
from src.spectra.repository.competition_data_repository import CompetitionDataRepository
from src.spectra.repository.prediction_reference_repository import PredictionReferenceRepository
from src.towers.repository.two_tower_repository import MODELS_DIRECTORY as TOWER_MODELS

# Where a network a profile names may be kept, by kind.
NETWORK_DIRECTORIES = (
    TOWER_MODELS,
    DECODER_MODELS,
    FINGERPRINT_MODELS,
    FORWARD_MODELS,
    ENCODER_MODELS,
    JOINT_MODELS,
)


def organizer_new_splits(
    data_dir: Path,
    connectivity_keyer: ConnectivityKeyer,
    names: Sequence[str],
    training_structures: pd.DataFrame,
    training_table: pd.DataFrame,
    external_structures: pd.DataFrame | None,
) -> list[ValidationSplit]:
    """The splits `names` of the cell, from its stored list, each spectrum found again at its row of the reference
    file by its accession. Raises ValueError (FileNotFoundError when the list was not built)."""
    stored = OrganizerNewCellRepository(data_dir).load()
    accessions = (
        pq.read_table(data_dir / ORGANIZER_NEW_FILE, columns=[ACCESSION]).column(0).to_numpy(zero_copy_only=False)
    )
    return OrganizerNewSplitter(connectivity_keyer).split(
        stored.molecules,
        names,
        training_structures,
        training_table,
        external_structures,
        accessions,
        description=f"; list {stored.molecules_sha256[:10]}",
    )


def with_query_spectra(
    data_dir: Path,
    reference_files: Sequence[Path],
    supplement_rows: np.ndarray | None,
    references: pd.DataFrame,
    splits: Sequence[ValidationSplit],
) -> tuple[PredictionReferenceRepository, pd.DataFrame, list[ValidationSplit]]:
    query_files = list(dict.fromkeys(split.query_file for split in splits if split.query_file is not None))
    counts = [pq.ParquetFile(data_dir / path).metadata.num_rows for path in reference_files]
    kept = [np.arange(sum(counts), dtype=np.int64) if supplement_rows is None else np.asarray(supplement_rows)]
    offset, run_first_row = sum(counts), len(references)
    competition_rows = len(references) - len(kept[0])
    numbered: dict[str, tuple[int, np.ndarray]] = {}
    added = []
    for query_file in query_files:
        wanted = np.unique(
            np.concatenate(
                [
                    np.asarray(rows, dtype=np.int64) - competition_rows
                    for split in splits
                    if split.query_file == query_file
                    for rows in split.molecule_rows.values()
                ]
            )
        )
        kept.append(offset + wanted)
        numbered[query_file] = (run_first_row, wanted)
        structures = CompetitionDataRepository(data_dir, training_file=query_file).read_training_structures()
        added.append(structures.iloc[wanted])
        run_first_row += len(wanted)
        offset += pq.ParquetFile(data_dir / query_file).metadata.num_rows
    repository = PredictionReferenceRepository(
        data_dir, *reference_files, *(Path(path) for path in query_files), supplement_rows=np.concatenate(kept)
    )
    references = pd.concat([references, *added], ignore_index=True)
    return (
        repository,
        references,
        [
            split
            if split.query_file is None
            else with_query_rows(split, competition_rows, *numbered[split.query_file])
            for split in splits
        ],
    )


def refuse_networks_trained_with_the_cell(data_dir: Path, profile: PipelineProfile, names: Sequence[str]) -> None:
    """A network trained with the Zenodo release as a supplement (`--supplement enveda-zenodo`) has seen the cell's
    molecules, their spectra and their structures: a profile that names one is refused on `o-new`, `o-new-held` and
    `o-new-fit`. Other splits are not this rule's."""
    if not any(is_organizer_new_split(name) for name in names):
        return
    seen = networks_trained_with(
        [data_dir / directory for directory in NETWORK_DIRECTORIES],
        named_networks(profile.model_dump(mode="json")),
        ORGANIZER_NEW_LIBRARY,
    )
    if seen:
        raise typer.BadParameter(
            f"the networks {', '.join(seen)} were trained with {ORGANIZER_NEW_LIBRARY} (--supplement), whose spectra "
            "and structures make the cell o-new: score o-new with networks trained without it"
        )


def reads_only_the_cell(names: Sequence[str]) -> bool:
    return bool(names) and all(is_organizer_new_split(name) for name in names)
