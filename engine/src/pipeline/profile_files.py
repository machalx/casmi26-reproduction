
from collections.abc import Callable, Sequence
from enum import StrEnum
from functools import partial
from pathlib import Path

from src.candidates.datamodels import SeparationKind
from src.candidates.edit_parent_ranker import EDIT_PARENT_RANKERS_DIRECTORY, edit_parent_ranker_companion_files
from src.candidates.natural_source_index import NATURAL_SOURCE_INDEX_FILE
from src.candidates.pubchem_admission import IMAGE_WEIGHTS
from src.candidates.pubchem_ion_vector import WEIGHTS_PATH as ION_VECTOR_FILE
from src.candidates.pubchem_ion_vector import WEIGHTS_SHA256 as ION_VECTOR_SHA
from src.candidates.record_chooser import PUBCHEM_CHOOSER_DIRECTORY
from src.candidates.repository.derivative_fragments_repository import DerivativeFragmentsRepository
from src.candidates.repository.documented_structure_repository import DocumentedStructureRepository
from src.candidates.repository.formula_count_repository import FormulaCountRepository
from src.candidates.repository.formula_ranker_repository import FormulaRankerRepository
from src.candidates.repository.natural_likeness_repository import NaturalLikenessRepository
from src.candidates.repository.pool_ranker_repository import PoolRankerRepository
from src.candidates.repository.pool_selector_repository import PoolSelectorRepository
from src.candidates.repository.pubchem_structure_repository import PubchemStructureRepository
from src.candidates.repository.public_structure_repository import PUBLIC_STRUCTURE_SOURCES, STRUCTURE_TABLES_DIR
from src.candidates.repository.selector_rank_correction_repository import SelectorRankCorrectionRepository
from src.candidates.repository.structure_database_repository import StructureDatabaseRepository
from src.candidates.repository.table_ranker_repository import TableRankerRepository
from src.common.content_hash import content_fingerprint, file_sha256
from src.decoder.conditioning import ENCODER_STREAMS
from src.decoder.datamodels import AnalogJudgeMode
from src.decoder.repository.analog_bank_repository import MANIFEST_FILE as ANALOG_MANIFEST_FILE
from src.decoder.repository.analog_bank_repository import AnalogBankRepository, omitted_analog_bank_files
from src.decoder.repository.structure_decoder_repository import StructureDecoderRepository
from src.encoder.repository.spectrum_encoder_repository import SpectrumEncoderRepository
from src.evaluation.public_references import PUBLIC_REFERENCE_FILES
from src.evaluation.repository.label_conflict_repository import label_conflicts_file
from src.fingerprint.repository.fingerprint_model_repository import FingerprintModelRepository
from src.forward.repository.fragment_generator_repository import FragmentGeneratorRepository
from src.forward.repository.synthetic_record_repository import MANIFEST_FILE, SyntheticRecordRepository
from src.glmr.submission_bundle import BUNDLE as GLMR_BUNDLE
from src.pipeline.datamodels import (
    PipelineProfile,
    ProfileFile,
    PublishedFold0FingerprintBlock,
    SharedPubchemFingerprintBlock,
)
from src.pipeline.source_order import SOURCE_MODEL
from src.pipeline.spectral_order import CALIBRATION_DIRECTORY, FPCAP1
from src.public_stack.native_fingerprint_bank import (
    NATIVE_FINGERPRINT_FILES,
    native_fingerprint_context_files,
    native_fingerprint_directory,
)
from src.public_stack.natural_fragnet import natural_files
from src.public_stack.published_fold0 import PUBLISHED_FOLD0_FILES, published_fold0_directory
from src.public_stack.released_fragnet import FRAGNET_DIRECTORY, FRAGNET_FILES
from src.public_stack.spectral_residual_model import HEAD_FILE as SPECTRAL_RESIDUAL_HEAD
from src.public_stack.spectral_residual_model import MANIFEST_FILE as SPECTRAL_RESIDUAL_MANIFEST
from src.round_trip_encoder.peak_reader import PEAK_CHANNEL_MODELS
from src.round_trip_encoder.repository.round_trip_encoder_repository import DESCRIPTION_FILE, RoundTripEncoderRepository
from src.round_trip_encoder.rich_release import RICH_FINGERPRINT, RICH_RELEASE_FILES, rich_release_directory
from src.spectra.repository.lotus_references import LOTUS_FILE
from src.spectra.repository.prediction_reference_repository import MASSBANK_FILE, MASSSPECGYM_FILE
from src.towers.repository.two_tower_repository import TwoTowerRepository


def public_source_files(
    references: Sequence[str] = (), structure_tables: Sequence[str] = (), label_conflicts: str | None = None
) -> list[tuple[Path, str]]:
    unknown = [name for name in references if name not in PUBLIC_REFERENCE_FILES]
    unknown += [name for name in structure_tables if name not in PUBLIC_STRUCTURE_SOURCES]
    if unknown:
        raise ValueError(
            f"unknown library or table {unknown[0]!r}: libraries {', '.join(PUBLIC_REFERENCE_FILES)}; "
            f"tables {', '.join(PUBLIC_STRUCTURE_SOURCES)}"
        )
    files = [(PUBLIC_REFERENCE_FILES[name], f"{name} reference spectra") for name in references] + [
        (STRUCTURE_TABLES_DIR / f"{name}.parquet", f"{name} structures") for name in structure_tables
    ]
    if label_conflicts is not None:
        files.append((label_conflicts_file(label_conflicts), f"label conflicts {label_conflicts}"))
    return files


class HashSource(StrEnum):
    """Where a file's hash is taken from."""

    # The one stored beside the file. A file without one has none: nothing is computed.
    STORED = "stored"
    # The stored one, and for a file without one it is computed and stored: seconds a gigabyte, once.
    STORED_OR_COMPUTED = "stored-or-computed"
    # Computed from the file's bytes, and nothing is written: what a Kaggle notebook does with the files attached to
    # it, so that an upload that went wrong is caught.
    CONTENT = "content"


def _expected_sha256(path: Path, expected: str) -> str:
    digest = file_sha256(path)
    if digest != expected:
        raise ValueError(f"{path}: checkpoint SHA-256 differs")
    return digest


def analog_bank_needs_catalog(
    profile: PipelineProfile,
    decoder_repository: StructureDecoderRepository,
    bank_name: str,
) -> bool:
    """Whether serving `profile` needs Path-2 `catalog_*.npy` arrays from `bank_name`.

    Single source of truth shared by `ProfileFiles` (Kaggle/serving bundling) and `RetrievalPipelineBuilder`
    (runtime loading). Returns `False` only when `CatalogAnalogBridge` unconditionally replaces Path 2
    (`fallback_to_bank=False`), `written` is active, and no judge or regioisomer decoder reads `bank_name`.
    """
    bridge = profile.catalog_analog_bridge
    if bridge is None or bridge.fallback_to_bank:
        return True
    if profile.written is None or profile.written.silent:
        return True
    judge_loads_analogs = profile.judge is None or profile.judge.analog_mode != AnalogJudgeMode.OFF
    if not judge_loads_analogs:
        return False
    judges = list(profile.judge.networks) if profile.judge is not None else []
    if (
        profile.regioisomers is not None
        and profile.regioisomers.score_decoder
        and profile.regioisomers.decoder_network is not None
    ):
        judges.append(profile.regioisomers.decoder_network)
    return any(decoder_repository.exists(name) and decoder_repository.analog_bank(name) == bank_name for name in judges)


class _ReadFile:
    """One file a profile reads, before its hash is looked up."""

    def __init__(
        self,
        label: str,
        attached: Path,
        hashed: Path,
        stored_hash: Callable[[], str | None],
        store_hash: Callable[[], str],
        required: bool = True,
        content_hash: Callable[[], str] | None = None,
        omitted_files: tuple[str, ...] = (),
    ):
        self.label = label
        self.attached = attached
        self.hashed = hashed
        self.stored_hash = stored_hash
        self.store_hash = store_hash
        self.content_hash = content_hash or (lambda: file_sha256(hashed))
        # False for a file a run goes on without.
        self.required = required
        self.omitted_files = omitted_files


class ProfileFiles:
    """Lists the files under the data directory that a profile reads, each with the hash of its content."""

    @classmethod
    def at(cls, data_dir: Path) -> "ProfileFiles":
        """The normal profile repositories rooted in one data directory."""
        return cls(
            FingerprintModelRepository(data_dir),
            SpectrumEncoderRepository(data_dir),
            TwoTowerRepository(data_dir),
            StructureDecoderRepository(data_dir),
            FragmentGeneratorRepository(data_dir),
            PoolRankerRepository(data_dir),
            StructureDatabaseRepository(data_dir),
            PubchemStructureRepository(data_dir),
            DocumentedStructureRepository(data_dir),
            NaturalLikenessRepository(data_dir),
            data_dir,
            synthetic_record_repository=SyntheticRecordRepository(data_dir),
            pool_selector_repository=PoolSelectorRepository(data_dir),
            formula_count_repository=FormulaCountRepository(data_dir),
            table_ranker_repository=TableRankerRepository(data_dir),
            round_trip_encoder_repository=RoundTripEncoderRepository(data_dir),
            derivative_fragments_repository=DerivativeFragmentsRepository(data_dir),
        )

    def __init__(
        self,
        fingerprint_model_repository: FingerprintModelRepository,
        spectrum_encoder_repository: SpectrumEncoderRepository,
        two_tower_repository: TwoTowerRepository,
        structure_decoder_repository: StructureDecoderRepository,
        fragment_generator_repository: FragmentGeneratorRepository,
        pool_ranker_repository: PoolRankerRepository,
        structure_database_repository: StructureDatabaseRepository,
        pubchem_structure_repository: PubchemStructureRepository,
        documented_structure_repository: DocumentedStructureRepository,
        natural_likeness_repository: NaturalLikenessRepository,
        data_dir: Path,
        synthetic_record_repository: SyntheticRecordRepository | None = None,
        pool_selector_repository: PoolSelectorRepository | None = None,
        formula_count_repository: FormulaCountRepository | None = None,
        table_ranker_repository: TableRankerRepository | None = None,
        round_trip_encoder_repository: RoundTripEncoderRepository | None = None,
        derivative_fragments_repository: DerivativeFragmentsRepository | None = None,
    ):
        self.fingerprint_model_repository = fingerprint_model_repository
        self.spectrum_encoder_repository = spectrum_encoder_repository
        self.two_tower_repository = two_tower_repository
        self.structure_decoder_repository = structure_decoder_repository
        self.fragment_generator_repository = fragment_generator_repository
        self.pool_ranker_repository = pool_ranker_repository
        self.structure_database_repository = structure_database_repository
        self.pubchem_structure_repository = pubchem_structure_repository
        self.documented_structure_repository = documented_structure_repository
        self.natural_likeness_repository = natural_likeness_repository
        # The paths of the files are given under it.
        self.data_dir = data_dir
        self.synthetic_record_repository = synthetic_record_repository
        self.pool_selector_repository = pool_selector_repository
        self.formula_count_repository = formula_count_repository
        self.table_ranker_repository = table_ranker_repository
        self.round_trip_encoder_repository = round_trip_encoder_repository
        self.derivative_fragments_repository = derivative_fragments_repository

    def files(
        self,
        profile: PipelineProfile,
        hash_source: HashSource = HashSource.STORED,
        *,
        massbank: bool = False,
        lotus: bool = False,
        massspecgym: bool = False,
        reference_data_dir: Path | None = None,
        extra_files: Sequence[tuple[Path, str]] = (),
    ) -> list[ProfileFile]:
        """The files `profile` reads, in the order of its blocks: the external structures, each network, PubChem's         table."""
        files = [self._with_hash(read_file, hash_source) for read_file in self._read_files(profile)]
        block = profile.public_sources
        public = public_source_files(block.references, block.structure_tables, block.label_conflicts) if block else []

        stage = profile.reference_hit_stage
        staged = public_source_files(stage.references, label_conflicts=stage.label_conflicts) if stage else []
        public += [(asset, label) for asset, label in staged if asset not in {path for path, _ in public}]
        public += [(asset, label) for asset, label in extra_files if asset not in {path for path, _ in public}]
        for enabled, asset, label in (
            (massbank, MASSBANK_FILE, "MassBank reference spectra"),
            (lotus, LOTUS_FILE, "LOTUS/ISDB predicted reference spectra"),
            (massspecgym, MASSSPECGYM_FILE, "MassSpecGym reference spectra"),
            *((True, asset, label) for asset, label in public),
        ):
            if enabled:
                path = (reference_data_dir or self.data_dir) / asset
                files.append(
                    ProfileFile(
                        label=label,
                        attached=asset.as_posix(),
                        hashed=asset.as_posix(),
                        exists=path.is_file(),
                        sha256=file_sha256(path) if path.is_file() else None,
                    )
                )
        return files

    def _with_hash(self, read_file: _ReadFile, hash_source: HashSource) -> ProfileFile:
        exists = read_file.hashed.exists()
        sha256 = None
        if exists and hash_source == HashSource.CONTENT:
            sha256 = read_file.content_hash()
        elif exists:
            sha256 = read_file.stored_hash()
            if sha256 is None and hash_source == HashSource.STORED_OR_COMPUTED:
                sha256 = read_file.store_hash()
        return ProfileFile(
            label=read_file.label,
            attached=read_file.attached.relative_to(self.data_dir).as_posix(),
            hashed=read_file.hashed.relative_to(self.data_dir).as_posix(),
            exists=exists,
            required=read_file.required,
            sha256=sha256,
            omitted_files=read_file.omitted_files,
        )

    def _read_files(self, profile: PipelineProfile) -> list[_ReadFile]:
        read_files = []
        fingerprint = profile.shared_pubchem_fingerprint
        native = fingerprint if isinstance(fingerprint, SharedPubchemFingerprintBlock) else None
        for name in native.networks if native is not None else ():
            folder = native_fingerprint_directory(self.data_dir, name)
            for filename in NATIVE_FINGERPRINT_FILES:
                path = folder / filename
                digest = partial(file_sha256, path)
                read_files.append(_ReadFile(f"A fingerprint {name} {filename}", path, path, digest, digest))
        if isinstance(fingerprint, PublishedFold0FingerprintBlock):
            folder = published_fold0_directory(self.data_dir)
            for filename in PUBLISHED_FOLD0_FILES:
                path = folder / filename
                digest = partial(file_sha256, path)
                read_files.append(_ReadFile(f"A published fold0 {filename}", path, path, digest, digest))
        if profile.databases.external:
            database = self.structure_database_repository
            read_files.append(
                _ReadFile(
                    "the external structures",
                    database.path,
                    database.path,
                    database.content_hash,
                    database.store_content_hash,
                    # Without the table a run goes on with the training structures alone.
                    required=False,
                )
            )
        networks = []
        if profile.fingerprint:
            networks.append(("fingerprint network", profile.fingerprint.network, self.fingerprint_model_repository))
        if profile.catalog_fingerprint and (
            profile.fingerprint is None or profile.fingerprint.network != profile.catalog_fingerprint.network
        ):
            model = profile.catalog_fingerprint.network
            networks.append(("catalog fingerprint network", model, self.fingerprint_model_repository))
        separation = profile.fingerprint_separation
        if separation and separation.kind == SeparationKind.NATIVE:
            # B on A's network: the native release's three files, as A's shared fingerprint lists them.
            folder = native_fingerprint_directory(self.data_dir, separation.network)
            for filename in NATIVE_FINGERPRINT_FILES:
                path = folder / filename
                digest = partial(file_sha256, path)
                read_files.append(
                    _ReadFile(f"separation fingerprint {separation.network} {filename}", path, path, digest, digest)
                )
        elif separation:

            already_fp = {
                block.network for block in (profile.fingerprint, profile.catalog_fingerprint) if block is not None
            }
            for sep_network in separation.member_networks:
                if sep_network not in already_fp:
                    networks.append(("separation fingerprint network", sep_network, self.fingerprint_model_repository))
        # The written group's combined keeper (arm WK): its networks where no block of the profile reads them.
        combined = profile.written.generator.combined_keep if profile.written and not profile.written.silent else None
        sep_members = separation.member_networks if separation is not None else ()
        known_fp = {
            *(block.network for block in (profile.fingerprint, profile.catalog_fingerprint) if block is not None),
            *sep_members,
        }
        if combined and combined.fingerprint not in known_fp:
            networks.append(("keeper fingerprint network", combined.fingerprint, self.fingerprint_model_repository))
        window_networks = [
            net
            for net in (
                profile.pubchem_edits.generator.network if profile.pubchem_edits else None,
                profile.pubchem_edit_augmenter.generator.network if profile.pubchem_edit_augmenter else None,
            )
            if net and net not in known_fp
        ]
        for window_network in dict.fromkeys(window_networks):

            networks.append(("window fingerprint network", window_network, self.fingerprint_model_repository))
        if profile.analogs.encoder:
            networks.append(("spectrum encoder", profile.analogs.encoder.network, self.spectrum_encoder_repository))
        if profile.towers:
            networks += [("two towers", name, self.two_tower_repository) for name in profile.towers.networks]
        # Each decoder once, the judge's first: one release in both blocks (S70's), or an ensemble's in both.
        judges = profile.judge.networks if profile.judge else ()
        writers = profile.written.networks if profile.written else ()
        regio_decoders = (
            (profile.regioisomers.decoder_network,)
            if profile.regioisomers is not None
            and profile.regioisomers.score_decoder
            and profile.regioisomers.decoder_network is not None
            else ()
        )
        pe_guard = profile.effective_pubchem_edit_augmenter_guard
        pe_decoders = (
            (pe_guard.decoder_network,)
            if pe_guard is not None and pe_guard.score_decoder and pe_guard.decoder_network is not None
            else ()
        )
        extra_judge_decoders = (
            profile.dual_arm_arbitrator.extra_judge_network_names if profile.dual_arm_arbitrator is not None else ()
        )
        decoders = tuple(dict.fromkeys((*judges, *writers, *regio_decoders, *pe_decoders, *extra_judge_decoders)))
        for name in decoders:
            networks.append(("structure decoder", name, self.structure_decoder_repository))
        # A decoder trained with conditioning streams loads the frozen networks its release names beside it
        # (`StructureDecoderRepository.load`): a round-trip encoder for `rte` and `nat` (`ENCODER_STREAMS`; the
        # natural-product encoder `rtr-s1b-sim` has no refit on everything and ships as it is), a fingerprint network
        # for `fp`.
        conditioners = [
            (stream, network)
            for name in decoders
            if self.structure_decoder_repository.exists(name)
            for stream, network in self.structure_decoder_repository.conditioners(name).items()
        ]
        listed = {(repository, name) for _, name, repository in networks}
        for network in dict.fromkeys(network for stream, network in conditioners if stream == "fp"):
            if (self.fingerprint_model_repository, network) not in listed:
                networks.append(("writer's fingerprint network", network, self.fingerprint_model_repository))
        if profile.fragment_judge:
            seen_fg = set()
            for name in profile.fragment_judge.member_networks:
                if name not in seen_fg:
                    seen_fg.add(name)
                    networks.append(("fragment generator", name, self.fragment_generator_repository))
            for name in profile.fragment_judge.fallback_member_networks:
                if name not in seen_fg:
                    seen_fg.add(name)
                    networks.append(
                        (
                            "fallback adducts fragment generator",
                            name,
                            self.fragment_generator_repository,
                        )
                    )
        chooser = profile.chooser_records
        if chooser:
            existing_fg = {name for _, name, repository in networks if repository is self.fragment_generator_repository}
            for name in chooser.member_networks:
                if name not in existing_fg:
                    existing_fg.add(name)
                    networks.append(("fragment generator", name, self.fragment_generator_repository))
        generators = {name for _, name, repository in networks if repository is self.fragment_generator_repository}
        if combined and combined.judge not in generators:
            networks.append(("keeper fragment generator", combined.judge, self.fragment_generator_repository))
            generators.add(combined.judge)
        if (
            profile.regioisomers is not None
            and profile.regioisomers.forward_network is not None
            and profile.regioisomers.forward_network not in generators
        ):
            networks.append(
                (
                    "regioisomer fragment generator",
                    profile.regioisomers.forward_network,
                    self.fragment_generator_repository,
                )
            )
            generators.add(profile.regioisomers.forward_network)
        if pe_guard is not None and pe_guard.forward_network is not None and pe_guard.forward_network not in generators:
            networks.append(
                (
                    "pubchem-edit augmenter fragment generator",
                    pe_guard.forward_network,
                    self.fragment_generator_repository,
                )
            )
            generators.add(pe_guard.forward_network)
        if (
            profile.catalog_analog_bridge is not None
            and profile.catalog_analog_bridge.graph_network is not None
            and profile.catalog_analog_bridge.graph_network not in generators
        ):
            networks.append(
                (
                    "catalog analog bridge graph generator",
                    profile.catalog_analog_bridge.graph_network,
                    self.fragment_generator_repository,
                )
            )
            generators.add(profile.catalog_analog_bridge.graph_network)
        if profile.fragment_vote:
            read = {name for _, name, repository in networks if repository is self.fragment_generator_repository}
            networks += [
                ("fragment vote generator", name, self.fragment_generator_repository)
                for name in profile.fragment_vote.networks
                if name not in read
            ]
        encoder_names = list(profile.round_trip.networks) if profile.round_trip else []
        if profile.regioisomers is not None and profile.regioisomers.precut_network is not None:
            encoder_names.append(profile.regioisomers.precut_network)
        if pe_guard is not None and pe_guard.precut_network is not None:
            encoder_names.append(pe_guard.precut_network)
        keeper = profile.written.generator.encoder_keep if profile.written else None
        if keeper is not None:
            encoder_names.append(keeper.network)
        if combined is not None:
            encoder_names.append(combined.encoder)
        encoder_names += [network for stream, network in conditioners if stream in ENCODER_STREAMS]
        judge_loads_analogs = profile.judge is None or profile.judge.analog_mode != AnalogJudgeMode.OFF
        analog_decoders = tuple(
            dict.fromkeys(
                (
                    *(judges if judge_loads_analogs else ()),
                    *writers,
                    *(regio_decoders if judge_loads_analogs else ()),
                )
            )
        )
        analog_banks = []
        for name in analog_decoders:
            if not self.structure_decoder_repository.exists(name):
                continue
            bank_name = self.structure_decoder_repository.analog_bank(name)
            if bank_name is not None:
                analog_banks.append(bank_name)
                banks = AnalogBankRepository(self.data_dir)
                if banks.exists(bank_name):
                    encoder_names.append(banks.manifest(bank_name)["encoder_network"])
        for bank_name in dict.fromkeys(analog_banks):
            banks = AnalogBankRepository(self.data_dir)
            manifest = banks.folder(bank_name) / ANALOG_MANIFEST_FILE
            digest = partial(banks.manifest_hash, bank_name)
            include_catalog = analog_bank_needs_catalog(profile, self.structure_decoder_repository, bank_name)
            read_files.append(
                _ReadFile(
                    f"analog bank {bank_name}",
                    banks.folder(bank_name),
                    manifest,
                    digest,
                    digest,
                    omitted_files=omitted_analog_bank_files(include_smiles=False, include_catalog=include_catalog),
                )
            )
        fingerprint_keep = (
            profile.written.generator.fingerprint_keep if profile.written and not profile.written.silent else None
        )
        spectral_fingerprint = FPCAP1 if profile.spectral_order else None
        rich_admission = profile.round_trip.rich_admission if profile.round_trip is not None else None
        rich_fingerprint = RICH_FINGERPRINT if rich_admission is not None else None
        fingerprints = (fingerprint_keep, spectral_fingerprint, rich_fingerprint)
        for name in dict.fromkeys(n for n in fingerprints if n is not None):
            folder = native_fingerprint_directory(self.data_dir, name)
            for filename in (*NATIVE_FINGERPRINT_FILES, SPECTRAL_RESIDUAL_MANIFEST, SPECTRAL_RESIDUAL_HEAD):
                path = folder / filename
                digest = partial(file_sha256, path)
                read_files.append(
                    _ReadFile(
                        f"writer fingerprint {name} {filename}"
                        if name == fingerprint_keep
                        else f"B fingerprint {name} {filename}",
                        path,
                        path,
                        digest,
                        digest,
                    )
                )
        if rich_admission is not None:
            rich_directory = rich_release_directory(self.data_dir, rich_admission)
            for name in RICH_RELEASE_FILES:
                path = rich_directory / name
                digest = partial(file_sha256, path)
                read_files.append(_ReadFile(f"rich RTE admission {name}", path, path, digest, digest))
        for name in dict.fromkeys(encoder_names):


            # written group's finished structures.
            encoders = self.round_trip_encoder_repository or RoundTripEncoderRepository(self.data_dir)
            networks.append(("round-trip encoder", name, encoders))
        for kind, name, repository in networks:
            weights_path = repository.weights_path(name)
            read_files.append(
                _ReadFile(
                    f"{kind} {name}",
                    weights_path.parent,
                    weights_path,
                    # Bound now: `name` and `repository` change with the loop.
                    lambda repository=repository, name=name: repository.weights_hash(name),
                    lambda repository=repository, name=name: repository.store_weights_hash(name),
                )
            )
        if profile.energy_library_rerank is not None:
            encoders = self.round_trip_encoder_repository or RoundTripEncoderRepository(self.data_dir)
            parent = "rte-1b-all"
            weights = encoders.weights_path(parent)
            peaks = self.data_dir / PEAK_CHANNEL_MODELS / profile.energy_library_rerank
            energy_files = [
                (f"energy reranker parent {parent} description", weights.with_name(DESCRIPTION_FILE)),
                ("energy reranker peak model description", peaks / "model.json"),
                ("energy reranker 20-to-40 decoder", peaks / "decoder-20-40.npz"),
            ]
            if parent not in encoder_names:
                energy_files.insert(0, (f"energy reranker parent {parent} weights", weights))
            for label, path in energy_files:
                # The description binds preprocessing as well as weights. Attach and hash each exact file.
                digest = partial(file_sha256, path)
                read_files.append(_ReadFile(label, path, path, digest, digest))
        if native is not None and native.peak_channel is not None:
            already_hashed = {file.hashed for file in read_files}
            for path in native_fingerprint_context_files(self.data_dir, native.peak_channel):
                if path not in already_hashed:
                    digest = partial(file_sha256, path)
                    read_files.append(_ReadFile(f"A fingerprint context {path.name}", path, path, digest, digest))
        judge = profile.fragment_judge
        store_names = [judge.records if judge else None, chooser.records if chooser else None]
        for store in dict.fromkeys(name for name in store_names if name):
            if self.synthetic_record_repository is None:
                break
            # A store's content hash is its manifest's: the manifest names every shard with its own hash.
            stores = self.synthetic_record_repository
            manifest = stores.store_directory(store) / MANIFEST_FILE
            read_files.append(
                _ReadFile(
                    f"record store {store}",
                    stores.store_directory(store),
                    manifest,
                    # Bound now: `store` changes with the loop.
                    lambda stores=stores, store=store: stores.content_hash(store),
                    lambda stores=stores, store=store: stores.content_hash(store),
                )
            )
        fragments_name = profile.round_trip.fragments if profile.round_trip else None
        if fragments_name is not None:
            # A store's content hash is its manifest's: the manifest names every part with its own hash.
            fragments = self.derivative_fragments_repository or DerivativeFragmentsRepository(self.data_dir)
            read_files.append(
                _ReadFile(
                    f"stored fragments {fragments_name}",
                    fragments.folder(fragments_name),
                    fragments.manifest_path(fragments_name),
                    lambda: fragments.content_hash(fragments_name),
                    lambda: fragments.content_hash(fragments_name),
                )
            )
        if profile.ranker:
            rankers, name = self.pool_ranker_repository, profile.ranker
            path = rankers.path(name)
            # A few kilobytes: hashed when asked, and nothing is stored.
            read_files.append(
                _ReadFile(
                    f"pool ranker {name}",
                    path,
                    path,
                    lambda: rankers.content_hash(name),
                    lambda: rankers.content_hash(name),
                )
            )
        if profile.selector:

            selectors = self.pool_selector_repository or PoolSelectorRepository(self.data_dir)
            selector_name = profile.selector.name
            path = selectors.path(selector_name)
            read_files.append(
                _ReadFile(
                    f"pool selector {selector_name}",
                    path,
                    path,
                    lambda: selectors.content_hash(selector_name),
                    lambda: selectors.content_hash(selector_name),
                )
            )
        if profile.pubchem and profile.pubchem.generator.admission == "rte200-image200-source100":
            for label, relative_path in (
                ("PubChem fragment image weights", IMAGE_WEIGHTS),
                ("PubChem natural-source candidate index", NATURAL_SOURCE_INDEX_FILE),
            ):
                path = self.data_dir / relative_path
                digest = partial(file_sha256, path)
                read_files.append(_ReadFile(label, path, path, digest, digest))
        if profile.glmr_isomer_bundle_sha256:
            path = self.data_dir / GLMR_BUNDLE
            verify = partial(_expected_sha256, path, profile.glmr_isomer_bundle_sha256)
            read_files.append(_ReadFile("B GLMR isomer vote", path, path, verify, verify, content_hash=verify))
        if profile.pubchem_ion_vector is not None:
            path = self.data_dir / ION_VECTOR_FILE
            verify = partial(_expected_sha256, path, ION_VECTOR_SHA)
            read_files.append(_ReadFile("B PubChem ion vector", path, path, verify, verify, content_hash=verify))
        if vote := profile.adduct_spectrum_vote:
            path = self.data_dir / vote.relative_path

            verify = partial(_expected_sha256, path, vote.sha256)
            read_files.append(_ReadFile("B adduct spectrum vote", path, path, verify, verify, content_hash=verify))
        if profile.spectral_order:
            paths = [self.data_dir / FRAGNET_DIRECTORY / filename for filename in FRAGNET_FILES]
            paths.append(self.data_dir / CALIBRATION_DIRECTORY / profile.spectral_order / "calibration.json")
            if profile.natural_fragnet:
                paths.extend(self.data_dir / path for path in natural_files(profile.natural_fragnet))
            if profile.spectral_source_order:
                paths.append(self.data_dir / SOURCE_MODEL)
            for path in paths:
                digest = partial(file_sha256, path)
                read_files.append(_ReadFile(f"B spectral order {path.name}", path, path, digest, digest))
        if profile.selector_rank_correction:
            corrections = SelectorRankCorrectionRepository(self.data_dir)
            correction_name = profile.selector_rank_correction
            path = corrections.path(correction_name)
            read_files.append(
                _ReadFile(
                    f"selector rank correction {correction_name}",
                    path,
                    path,
                    lambda: corrections.content_hash(correction_name),
                    lambda: corrections.content_hash(correction_name),
                )
            )
        if profile.edit_parent_ranker_model:
            ep_name = profile.edit_parent_ranker_model
            ep_path = self.data_dir / EDIT_PARENT_RANKERS_DIRECTORY / f"{ep_name}.json"
            ep_digest = partial(file_sha256, ep_path)
            read_files.append(_ReadFile(f"edit parent ranker {ep_name}", ep_path, ep_path, ep_digest, ep_digest))
            if ep_path.is_file():
                for companion in edit_parent_ranker_companion_files(ep_path):
                    companion_path = ep_path.parent / companion
                    companion_digest = partial(file_sha256, companion_path)
                    read_files.append(
                        _ReadFile(
                            f"edit parent ranker {ep_name} {companion}",
                            companion_path,
                            companion_path,
                            companion_digest,
                            companion_digest,
                        )
                    )
        if profile.pubchem_chooser_model:
            chooser_name = profile.pubchem_chooser_model
            chooser_path = self.data_dir / PUBCHEM_CHOOSER_DIRECTORY / f"{chooser_name}.json"
            chooser_digest = partial(file_sha256, chooser_path)
            read_files.append(
                _ReadFile(
                    f"pubchem chooser {chooser_name}",
                    chooser_path,
                    chooser_path,
                    chooser_digest,
                    chooser_digest,
                )
            )
        if profile.table_ranker:

            table_rankers = self.table_ranker_repository or TableRankerRepository(self.data_dir)
            table_ranker_name = profile.table_ranker.name
            path = table_rankers.path(table_ranker_name)
            digest = partial(table_rankers.content_hash, table_ranker_name)
            read_files.append(
                _ReadFile(
                    f"table ranker {table_ranker_name}",
                    path,
                    path,
                    digest,
                    digest,
                    content_hash=digest,
                )
            )
        for name in profile.written.networks if profile.written else ():
            # The rules the decoder writes under read it: a table built again changes what is written.
            decoders = self.structure_decoder_repository
            path = decoders.connections_path(name)
            read_files.append(
                _ReadFile(
                    f"connections of structure decoder {name}",
                    path,
                    path,
                    partial(decoders.connections_hash, name),
                    partial(decoders.store_connections_hash, name),
                )
            )
        mass_formulas = profile.written.generator.mass_formulas if profile.written else None
        if mass_formulas is not None:

            counts = self.formula_count_repository or FormulaCountRepository(self.data_dir)
            corpus = mass_formulas.counts
            path = counts.path(corpus)
            read_files.append(
                _ReadFile(
                    f"formula counts of {corpus}",
                    path,
                    path,
                    lambda: counts.content_hash(corpus),
                    lambda: counts.store_content_hash(corpus),
                    # Without the file every molecule keeps the towers' formulas, and the run goes on.
                    required=False,
                )
            )
        learned_formulas = profile.written.generator.learned_formulas if profile.written else None
        if learned_formulas is not None:

            # 4): a run refuses to go on without either.
            rankers = FormulaRankerRepository(self.data_dir)
            ranker_name, corpus_name = learned_formulas.ranker, learned_formulas.counts
            ranker_path = rankers.path(ranker_name)
            read_files.append(
                _ReadFile(
                    f"formula ranker {ranker_name}",
                    ranker_path,
                    ranker_path,
                    lambda: rankers.content_hash(ranker_name),
                    lambda: rankers.content_hash(ranker_name),
                )
            )
            learned_counts = self.formula_count_repository or FormulaCountRepository(self.data_dir)
            counts_path = learned_counts.path(corpus_name)
            read_files.append(
                _ReadFile(
                    f"formula counts of {corpus_name}",
                    counts_path,
                    counts_path,
                    lambda: learned_counts.content_hash(corpus_name),
                    lambda: learned_counts.store_content_hash(corpus_name),
                )
            )
        formula_rules = profile.written.generator.formula_rules if profile.written else None


        edit_parents = (
            (profile.edits is not None and profile.edits.generator.pubchem_parent_tolerance_ppm is not None)
            or profile.pubchem_edits is not None
            or profile.pubchem_edit_augmenter is not None
        )
        if profile.pubchem or (formula_rules is not None and formula_rules.pubchem_weight > 0) or edit_parents:
            pubchem = self.pubchem_structure_repository
            read_files.append(
                _ReadFile(
                    "PubChem's structures", pubchem.path, pubchem.path, pubchem.content_hash, pubchem.store_content_hash
                )
            )
        if profile.reads_documentation:
            documented, table = self.documented_structure_repository, profile.documentation_table
            read_files.append(
                _ReadFile(
                    "the documented structures",
                    documented.path(table),
                    documented.path(table),
                    lambda: documented.content_hash(table),
                    lambda: documented.store_content_hash(table),
                )
            )
        channel_prior = profile.lists.channel_prior if profile.lists is not None else None
        if channel_prior is not None:
            documented, channel_table = self.documented_structure_repository, channel_prior.table
            read_files.append(
                _ReadFile(
                    "the channel prior's table",
                    documented.path(channel_table),
                    documented.path(channel_table),
                    lambda: documented.content_hash(channel_table),
                    lambda: documented.store_content_hash(channel_table),
                )
            )
        if profile.likeness:
            likeness = self.natural_likeness_repository
            read_files.append(
                _ReadFile(
                    "the natural product-likeness",
                    likeness.path,
                    likeness.path,
                    likeness.content_hash,
                    likeness.store_content_hash,
                )
            )
        return read_files


def files_without_hash(files: Sequence[ProfileFile]) -> list[ProfileFile]:
    """The files that exist and have no hash: what keeps a run from having a fingerprint."""
    return [file for file in files if file.exists and file.sha256 is None]


def run_fingerprint(profile: PipelineProfile, files: Sequence[ProfileFile]) -> str | None:
    if files_without_hash(files):
        return None
    return content_fingerprint(
        {"settings": profile.settings_fingerprint, "files": {file.hashed: file.sha256 for file in files if file.exists}}
    )
