
import json
import pickle
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import ConfigDict

from src.candidates.analog_max_evidence import ANALOG_MAX_FIELDS
from src.candidates.datamodels import Candidate, PooledCandidate, PoolGroupName
from src.candidates.peak_reader import PEAKS, CompactPeakTokens
from src.common.content_hash import file_sha256
from src.common.datamodels import FrozenModel
from src.evaluation.tuning_exam import IN_NO_DATABASE
from src.forward.datamodels import LandedSpectrum, SpectrumCondition
from src.spectra.datamodels import Spectrum

KEPT_POOLS_DIR = Path("scratch") / "2026-11-18-analogs" / "pools"
# Where recorded runs keep their files, under the data directory, unless a validation names another output folder.
RUNS_DIR = Path("validation") / "runs"
MOLECULES_FILE = "kept_molecules.parquet"
SPECTRA_FILE = "kept_spectra.parquet"
POOL_FILE = "kept_pool.parquet"
ANSWERS_FILE = "kept_answers.parquet"
MANIFEST_FILE = "kept_pools.json"
KEPT_FILES = (MOLECULES_FILE, SPECTRA_FILE, POOL_FILE, ANSWERS_FILE)

# SHA-256 of the file in its own small manifest: kept by a traced run, or made later for one.
LANDED_FILE = "kept_landed.parquet"
LANDED_MANIFEST_FILE = "kept_landed.json"
SCHEMA_VERSION = 1
GROUP_SEPARATOR = "+"
# The pooled candidate's fields, in its order: the columns of the pool and the answers.
POOLED_FIELDS = tuple(PooledCandidate.model_fields)

# `lists` fills them, so every other profile's kept pools keep the bytes they had. A file without one reads as None.

# --write-column` fills it; and the round-trip encoder's score, which only `round-trip-encoder column` fills, and its
# projection with the few-peak share, which only `round-trip-encoder embedding-column` fills; and a reader's analog

# `analogs max-columns` or the block `analog_max` fills.
FILLED_ONLY_FIELDS = frozenset(
    {
        "channel_prior",
        "pubchem_admission_rank",
        "window_fit_mean",
        "window_fit_spread",
        "table_ranker_score",
        "round_trip_score",
        "round_trip_projection",
        "round_trip_few_peaks",
        "reader_analog_score",
        "writer_beam_rank",
        "writer_keep_score",
        "writer_member_share",
        "writer_seq_score",
        "writer_seq_rank",
        "writer_zipf_weight",
        "in_wr1",
        "in_fp4",
        "arm_d_rank",
        "cbw_max_tan",
        "is_cbw_echo",
        "rho_novel_cat",
        "n_raw_beam",
        "top1_in_cat",
        "pc_rte_fg_tan",
        *ANALOG_MAX_FIELDS,
    }
)


class KeptMolecule(FrozenModel):
    """One molecule of a kept run: its pool as scored, the padding after it, its true structure and its spectra."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    molecule_id: str
    true_smiles: str
    pool: tuple[PooledCandidate, ...]
    padding: tuple[Candidate, ...]
    spectra: tuple[Spectrum, ...]
    # The training file's row of each spectrum: where its acquisition conditions are read.
    spectrum_rows: tuple[int, ...]
    # The run's own reciprocal rank of the true structure; None when the pools were scored again after the run.
    stored_reciprocal_rank: float | None
    # The true structure's key as the split gives it; empty for a scratch pickle that lacks it.
    true_structure_key: str = ""

    answer: PooledCandidate | None = None


class KeptPools(FrozenModel):
    """A run's kept pools on one split."""

    run_id: str
    split: str
    # False for a split whose true structures are in no database: their copies only PubChem holds are dropped.
    pubchem_holds_solutions: bool
    molecules: tuple[KeptMolecule, ...]


class KeptPoolRepository:
    """Saves and reads the kept pools of a run, one folder a split; reads a scratch pickle where no folder is kept."""

    def __init__(self, data_dir: Path, runs_dir: Path | None = None, pickles_dir: Path | None = None):


        self.directory = pickles_dir if pickles_dir is not None else data_dir / KEPT_POOLS_DIR
        self.runs_dir = runs_dir if runs_dir is not None else data_dir / RUNS_DIR

    def path(self, run_id: str, split: str) -> Path:
        return self.directory / f"{run_id}_{split}.pkl"

    def split_dir(self, run_id: str, split: str) -> Path:
        return self.runs_dir / run_id / split

    def exists(self, run_id: str, split: str) -> bool:
        return (self.split_dir(run_id, split) / MANIFEST_FILE).exists() or self.path(run_id, split).exists()

    def kept_splits(self, run_id: str) -> list[str]:
        """The splits of the run with kept pools, a folder's first, then the pickles'."""
        folders = sorted(path.parent.name for path in (self.runs_dir / run_id).glob(f"*/{MANIFEST_FILE}"))
        pickles = sorted(
            path.stem.removeprefix(f"{run_id}_")
            for path in self.directory.glob(f"{run_id}_*.pkl")
            if not path.stem.endswith("_rescored")
        )
        return list(dict.fromkeys([*folders, *pickles]))

    def save(self, kept_pools: KeptPools) -> Path:
        """Write the four kept files and their manifest to the split's folder, through a temporary folder first; a
        run kept again replaces them."""
        target = self.split_dir(kept_pools.run_id, kept_pools.split)
        staging = target.with_name(f".{target.name}.kept-staging")
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True)
        molecules = kept_pools.molecules
        pq.write_table(_molecules_table(molecules), staging / MOLECULES_FILE)
        pq.write_table(_spectra_table(molecules), staging / SPECTRA_FILE)
        pq.write_table(_pool_table(molecules), staging / POOL_FILE)
        pq.write_table(_answers_table(molecules), staging / ANSWERS_FILE)
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "run_id": kept_pools.run_id,
            "split": kept_pools.split,
            "pubchem_holds_solutions": kept_pools.pubchem_holds_solutions,
            "molecules": len(molecules),
            "files": {name: file_sha256(staging / name) for name in KEPT_FILES},
        }
        (staging / MANIFEST_FILE).write_text(json.dumps(manifest, indent=1))
        target.mkdir(parents=True, exist_ok=True)
        for name in (*KEPT_FILES, MANIFEST_FILE):
            (staging / name).replace(target / name)
        shutil.rmtree(staging)
        return target

    def copy_with_column(
        self,
        run_id: str,
        split: str,
        target_run: str,
        field: str,
        pool_values: Sequence[float | None],
        answer_values: Sequence[float | None],
    ) -> Path:
        """Keep `run_id`'s split again under `target_run` with the pooled candidates' and answers' `field` replaced
        (or added when the source parquet does not yet hold `field`), without building the pools."""
        return self.copy_with_columns(
            run_id,
            split,
            target_run,
            {field: pool_values},
            {field: answer_values},
        )

    def copy_with_columns(
        self,
        run_id: str,
        split: str,
        target_run: str,
        pool_columns: Mapping[str, Sequence[float | None]],
        answer_columns: Mapping[str, Sequence[float | None]],
    ) -> Path:
        """Keep `run_id`'s split again under `target_run` with one or more float64 columns replaced or added in both
        `kept_pool.parquet` and `kept_answers.parquet`, without building the pools (a few hundred megabytes where
        `load` and `save` take gigabytes). Every other column and file of the split folder is copied as it is; the
        manifest is written anew."""
        if set(pool_columns) != set(answer_columns):
            raise ValueError("pool_columns and answer_columns must name the same fields")
        source = self.split_dir(run_id, split)
        manifest = self._checked_manifest(source)
        target = self.split_dir(target_run, split)
        if target.exists():
            raise FileExistsError(f"{target_run} already keeps {split}")
        staging = target.with_name(f".{target.name}.kept-staging")
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True)
        for name, columns in ((POOL_FILE, pool_columns), (ANSWERS_FILE, answer_columns)):
            table = pq.read_table(source / name)
            for field, values in columns.items():
                if table.num_rows != len(values):
                    raise ValueError(
                        f"{name} of {run_id}/{split} has {table.num_rows} rows, and {len(values)} values for {field}"
                    )
                field_info = PooledCandidate.model_fields.get(field)
                dtype = _field_arrow_type(field, field_info) if field_info is not None else pa.float64()
                replaced = pa.array(values, type=dtype)
                column = table.schema.get_field_index(field)
                if column >= 0:
                    table = table.set_column(column, pa.field(field, dtype), replaced)
                else:
                    table = table.append_column(pa.field(field, dtype), replaced)
            pq.write_table(table, staging / name)
        for name in (MOLECULES_FILE, SPECTRA_FILE):
            shutil.copy2(source / name, staging / name)
        written = manifest | {"run_id": target_run, "files": {name: file_sha256(staging / name) for name in KEPT_FILES}}
        (staging / MANIFEST_FILE).write_text(json.dumps(written, indent=1))
        target.mkdir(parents=True)
        for path in source.iterdir():
            if path.is_file() and path.name not in (*KEPT_FILES, MANIFEST_FILE):
                shutil.copy2(path, target / path.name)
        for name in (*KEPT_FILES, MANIFEST_FILE):
            (staging / name).replace(target / name)
        shutil.rmtree(staging)
        return target

    def has_landed(self, run_id: str, split: str) -> bool:
        return (self.split_dir(run_id, split) / LANDED_MANIFEST_FILE).exists()

    def save_landed(self, run_id: str, split: str, rows: Sequence[LandedSpectrum], source: str = "run") -> Path:
        folder = self.split_dir(run_id, split)
        folder.mkdir(parents=True, exist_ok=True)
        half = pa.list_(pa.float16())
        table = pa.Table.from_pylist(
            [
                {
                    "molecule_id": row.molecule_id,
                    "spectrum_id": row.spectrum_id,
                    "condition": row.condition.model_dump_json(),
                    "precursor_mz": float(row.precursor_mz),
                    "peak_mzs": np.asarray(row.peak_mzs, dtype=np.float64).tolist(),
                    "peak_shares": np.asarray(row.peak_shares, dtype=np.float16).tolist(),
                    "landed": [list(values) for values in np.asarray(row.landed, dtype=np.float16)],
                    "rest": np.asarray(row.rest, dtype=np.float16).tolist(),
                    "lost": np.asarray(row.lost, dtype=np.float16).tolist(),
                    "generated": np.asarray(row.generated, dtype=bool).tolist(),
                }
                for row in rows
            ],
            schema=pa.schema(
                [
                    ("molecule_id", pa.string()),
                    ("spectrum_id", pa.string()),
                    ("condition", pa.string()),
                    ("precursor_mz", pa.float64()),
                    ("peak_mzs", pa.list_(pa.float64())),
                    ("peak_shares", half),
                    ("landed", pa.list_(half)),
                    ("rest", half),
                    ("lost", half),
                    ("generated", pa.list_(pa.bool_())),
                ]
            ),
        )
        path = folder / LANDED_FILE
        pq.write_table(table, path)
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "rows": len(rows),
            "source": source,
            "files": {LANDED_FILE: file_sha256(path)},
        }
        (folder / LANDED_MANIFEST_FILE).write_text(json.dumps(manifest, indent=1))
        return path

    def load_landed(self, run_id: str, split: str) -> list[LandedSpectrum]:
        """Raises FileNotFoundError when none are kept, ValueError when the file changed after it was written."""
        folder = self.split_dir(run_id, split)
        if not (folder / LANDED_MANIFEST_FILE).exists():
            raise FileNotFoundError(
                f"no landed shares of run {run_id} on {split} at {folder}: make them with `selector landed {run_id}`"
            )
        manifest = json.loads((folder / LANDED_MANIFEST_FILE).read_text())
        if file_sha256(folder / LANDED_FILE) != manifest["files"][LANDED_FILE]:
            raise ValueError(f"{folder / LANDED_FILE} changed after it was kept: its hash is not the manifest's")
        return [
            LandedSpectrum(
                molecule_id=row["molecule_id"],
                spectrum_id=row["spectrum_id"],
                condition=SpectrumCondition.model_validate_json(row["condition"]),
                precursor_mz=row["precursor_mz"],
                peak_mzs=np.asarray(row["peak_mzs"], dtype=np.float64),
                peak_shares=np.asarray(row["peak_shares"], dtype=np.float64),
                landed=np.asarray(row["landed"], dtype=np.float64).reshape(len(row["landed"]), len(row["peak_mzs"])),
                rest=np.asarray(row["rest"], dtype=np.float64),
                lost=np.asarray(row["lost"], dtype=np.float64),
                generated=np.asarray(row["generated"], dtype=bool),
            )
            for row in pq.read_table(folder / LANDED_FILE).to_pylist()
        ]

    def load_compact_peak_tokens(
        self,
        run_id: str,
        split: str,
        candidate_counts: Mapping[str, int],
        peaks: int = PEAKS,
    ) -> dict[str, CompactPeakTokens]:
        """Read `kept_landed.parquet` directly from PyArrow buffers into memory-compact `CompactPeakTokens`
        (bit-exact with `peak_tokens(load_landed(...))` at ~14x lower RAM and ~20x faster load time).

        Only molecules present in `candidate_counts` are constructed; others are skipped without copying."""
        folder = self.split_dir(run_id, split)
        if not (folder / LANDED_MANIFEST_FILE).exists():
            raise FileNotFoundError(
                f"no landed shares of run {run_id} on {split} at {folder}: make them with `selector landed {run_id}`"
            )
        manifest = json.loads((folder / LANDED_MANIFEST_FILE).read_text())
        if file_sha256(folder / LANDED_FILE) != manifest["files"][LANDED_FILE]:
            raise ValueError(f"{folder / LANDED_FILE} changed after it was kept: its hash is not the manifest's")
        table = pq.read_table(
            folder / LANDED_FILE,
            columns=["molecule_id", "precursor_mz", "peak_mzs", "peak_shares", "landed", "generated"],
        )
        mids = table.column("molecule_id").to_pylist()
        by_mid: dict[str, list[int]] = {}
        for row_idx, mid in enumerate(mids):
            if mid in candidate_counts:
                by_mid.setdefault(mid, []).append(row_idx)
        precursors = table.column("precursor_mz").to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        mzs_col = table.column("peak_mzs").combine_chunks()
        mzs_off = mzs_col.offsets.to_numpy()
        mzs_vals = mzs_col.flatten().to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        shares_col = table.column("peak_shares").combine_chunks()
        shares_off = shares_col.offsets.to_numpy()
        shares_vals = shares_col.flatten().to_numpy(zero_copy_only=False)
        gen_col = table.column("generated").combine_chunks()
        gen_off = gen_col.offsets.to_numpy()
        gen_vals = gen_col.flatten().to_numpy(zero_copy_only=False)
        landed_col = table.column("landed").combine_chunks()
        landed_outer_off = landed_col.offsets.to_numpy()
        landed_inner = landed_col.flatten()
        landed_inner_off = landed_inner.offsets.to_numpy()
        landed_flat = landed_inner.flatten().to_numpy(zero_copy_only=False)

        result: dict[str, CompactPeakTokens] = {}
        for mid, count in candidate_counts.items():
            row_indices = by_mid.get(mid)
            if not row_indices:
                result[mid] = CompactPeakTokens.empty(count)
                continue
            n_spec = len(row_indices)
            width = n_spec * peaks
            landed_f16 = np.zeros((count, width), dtype=np.float16)
            sqrt_shares = np.zeros(width, dtype=np.float64)
            mz_ratio = np.zeros(width, dtype=np.float32)
            inv_rank = np.zeros(width, dtype=np.float32)
            generated = np.zeros((count, n_spec), dtype=np.bool_)
            token_spectrum = np.full(width, -1, dtype=np.int16)
            for s_idx, r in enumerate(row_indices):
                c_start, c_end = int(landed_outer_off[r]), int(landed_outer_off[r + 1])
                n_cand = c_end - c_start
                if n_cand != count:
                    raise ValueError(f"{mid}: {n_cand} candidates landed, the pool has {count}")
                p_start, p_end = int(mzs_off[r]), int(mzs_off[r + 1])
                n_peaks = p_end - p_start
                s_start, s_end = int(shares_off[r]), int(shares_off[r + 1])
                shares = shares_vals[s_start:s_end].astype(np.float64)
                order = np.argsort(-shares, kind="stable")
                kept = order[:peaks]
                rank = np.empty(len(shares), dtype=np.float64)
                rank[order] = np.arange(1, len(shares) + 1)
                n_kept = len(kept)
                g_start, g_end = int(gen_off[r]), int(gen_off[r + 1])
                generated[:, s_idx] = gen_vals[g_start:g_end]
                if n_kept == 0:
                    continue
                b_start = s_idx * peaks
                b_end = b_start + n_kept
                v_start, v_end = int(landed_inner_off[c_start]), int(landed_inner_off[c_end])
                mat = landed_flat[v_start:v_end].reshape(n_cand, n_peaks)[:, kept]
                landed_f16[:, b_start:b_end] = np.clip(mat, np.float16(0.0), None)
                sqrt_shares[b_start:b_end] = np.sqrt(shares[kept])
                mz_ratio[b_start:b_end] = (mzs_vals[p_start:p_end][kept] / precursors[r]).astype(np.float32)
                inv_rank[b_start:b_end] = (1.0 / rank[kept]).astype(np.float32)
                token_spectrum[b_start:b_end] = s_idx
            result[mid] = CompactPeakTokens(
                landed_f16=landed_f16,
                sqrt_shares=sqrt_shares,
                mz_ratio=mz_ratio,
                inv_rank=inv_rank,
                generated=generated,
                token_spectrum=token_spectrum,
                n_spectra=n_spec,
            )
        return result

    def load_true_structures(self, run_id: str, split: str) -> pd.DataFrame:
        """The molecules of a kept split without their pools: `molecule_id`, `true_smiles`, `true_structure_key`.
        Raises FileNotFoundError when the run kept no folder of `split`."""
        path = self.split_dir(run_id, split) / MOLECULES_FILE
        if not path.exists():
            raise FileNotFoundError(f"run {run_id} kept no molecules of {split} at {path}")
        return pd.read_parquet(path, columns=["molecule_id", "true_smiles", "true_structure_key"])

    def load_pool_columns(self, run_id: str, split: str, columns: Sequence[str]) -> pd.DataFrame:
        """Some columns of a kept split's pools, one row a pooled candidate, without building the pools: a few
        hundred megabytes where `load` takes gigabytes. Raises FileNotFoundError when the run kept no folder of
        `split`."""
        path = self.split_dir(run_id, split) / POOL_FILE
        if not path.exists():
            raise FileNotFoundError(f"run {run_id} kept no pools of {split} at {path}")
        return pd.read_parquet(path, columns=list(columns))

    def load_answer_columns(self, run_id: str, split: str, columns: Sequence[str]) -> pd.DataFrame:
        """Some columns of a kept split's answers, one row a molecule whose true structure the run scored as an
        answer, without building the pools. Raises FileNotFoundError when the run kept no folder of `split`."""
        path = self.split_dir(run_id, split) / ANSWERS_FILE
        if not path.exists():
            raise FileNotFoundError(f"run {run_id} kept no answers of {split} at {path}")
        return pd.read_parquet(path, columns=list(columns))

    def load_spectrum_rows(self, run_id: str, split: str) -> dict[str, tuple[int, ...]]:
        """Each kept molecule's spectra as rows of the training file, without its pool. Raises FileNotFoundError
        when the run kept no folder of `split`."""
        path = self.split_dir(run_id, split) / MOLECULES_FILE
        if not path.exists():
            raise FileNotFoundError(f"run {run_id} kept no molecules of {split} at {path}")
        table = pd.read_parquet(path, columns=["molecule_id", "spectrum_rows"])
        return {
            molecule_id: tuple(int(row) for row in rows)
            for molecule_id, rows in zip(table.molecule_id, table.spectrum_rows, strict=True)
        }

    def load_spectrum_adducts(self, run_id: str, split: str) -> pd.DataFrame:
        """Each kept spectrum's molecule, row of the training file and adduct (`molecule_id`, `row`, `adduct`),
        without its peaks. Raises FileNotFoundError when the run kept no folder of `split`."""
        path = self.split_dir(run_id, split) / SPECTRA_FILE
        if not path.exists():
            raise FileNotFoundError(f"run {run_id} kept no spectra of {split} at {path}")
        return pd.read_parquet(path, columns=["molecule_id", "row", "adduct"])

    def load_spectrum_peaks(self, run_id: str, split: str) -> pd.DataFrame:
        """Each kept spectrum's row of the training file, precursor m/z and peaks' m/z (`row`, `precursor_mz`,
        `mzs`). Raises FileNotFoundError when the run kept no folder of `split`."""
        path = self.split_dir(run_id, split) / SPECTRA_FILE
        if not path.exists():
            raise FileNotFoundError(f"run {run_id} kept no spectra of {split} at {path}")
        return pd.read_parquet(path, columns=["row", "precursor_mz", "mzs"])

    def load(self, run_id: str, split: str) -> KeptPools:
        """Raises FileNotFoundError when the run kept no pools of `split`, and ValueError when a kept file changed
        after its manifest was written."""
        folder = self.split_dir(run_id, split)
        if (folder / MANIFEST_FILE).exists():
            return self._load_folder(run_id, folder)
        path = self.path(run_id, split)
        if not path.exists():
            raise FileNotFoundError(
                f"no kept pools of run {run_id} on {split} at {folder} or {path}: keep them with "
                f"`retrieve validate --profile P --splits {split} --record {run_id} --trace`"
            )
        return self._load_pickle(run_id, path)

    def load_without_pools(self, run_id: str, split: str) -> KeptPools:
        """The kept molecules with their spectra, spectrum rows and true structures, and no pool, padding or answer:
        what a reading of the spectra alone needs, in a few megabytes where `load` builds every pooled candidate
        (`round-trip-encoder rival-scores`, `window-places`). A scratch pickle is loaded whole and its pools dropped.
        Raises as `load` does; only the molecules' and the spectra's files are checked against the manifest."""
        folder = self.split_dir(run_id, split)
        if not (folder / MANIFEST_FILE).exists():
            kept = self.load(run_id, split)
            molecules = tuple(m.model_copy(update={"pool": (), "padding": (), "answer": None}) for m in kept.molecules)
            return kept.model_copy(update={"molecules": molecules})
        manifest = self._checked_manifest(folder, (MOLECULES_FILE, SPECTRA_FILE))
        spectra = _spectra_of(folder)
        molecules = tuple(
            KeptMolecule(
                molecule_id=row["molecule_id"],
                true_smiles=row["true_smiles"],
                true_structure_key=row["true_structure_key"],
                pool=(),
                padding=(),
                spectra=tuple(spectra.get(row["molecule_id"], ())),
                spectrum_rows=tuple(row["spectrum_rows"]),
                stored_reciprocal_rank=row["reciprocal_rank"],
            )
            for row in pq.read_table(folder / MOLECULES_FILE).to_pylist()
        )
        return KeptPools(
            run_id=run_id,
            split=manifest["split"],
            pubchem_holds_solutions=manifest["pubchem_holds_solutions"],
            molecules=molecules,
        )

    @staticmethod
    def _checked_manifest(folder: Path, names: Sequence[str] | None = None) -> dict:
        """The folder's manifest, once each of its files (or of NAMES) has the hash it lists."""
        manifest = json.loads((folder / MANIFEST_FILE).read_text())
        for name, digest in manifest["files"].items():
            if names is not None and name not in names:
                continue
            if file_sha256(folder / name) != digest:
                raise ValueError(f"{folder / name} changed after the run kept it: its hash is not the manifest's")
        return manifest

    def _load_folder(self, run_id: str, folder: Path) -> KeptPools:
        manifest = self._checked_manifest(folder)
        pools: dict[str, list[PooledCandidate]] = {}
        padding: dict[str, list[Candidate]] = {}
        for row in pq.read_table(folder / POOL_FILE).to_pylist():
            molecule_id = row.pop("molecule_id")
            row.pop("place")
            score = row.pop("score")
            groups = row.pop("groups")
            if row.pop("in_pool"):
                pools.setdefault(molecule_id, []).append(PooledCandidate(**row, groups=_groups(groups)))
            else:
                padding.setdefault(molecule_id, []).append(
                    Candidate(
                        structure_key=row["structure_key"],
                        smiles=row["smiles"],
                        score=score,
                        mass_error_ppm=row["mass_error_ppm"],
                        in_pool=False,
                    )
                )
        answers = {}
        for row in pq.read_table(folder / ANSWERS_FILE).to_pylist():
            molecule_id = row.pop("molecule_id")
            groups = row.pop("groups")
            answers[molecule_id] = PooledCandidate(**row, groups=_groups(groups))
        spectra = _spectra_of(folder)
        molecules = tuple(
            KeptMolecule(
                molecule_id=row["molecule_id"],
                true_smiles=row["true_smiles"],
                true_structure_key=row["true_structure_key"],
                pool=tuple(pools.get(row["molecule_id"], ())),
                padding=tuple(padding.get(row["molecule_id"], ())),
                spectra=tuple(spectra.get(row["molecule_id"], ())),
                spectrum_rows=tuple(row["spectrum_rows"]),
                stored_reciprocal_rank=row["reciprocal_rank"],
                answer=answers.get(row["molecule_id"]),
            )
            for row in pq.read_table(folder / MOLECULES_FILE).to_pylist()
        )
        return KeptPools(
            run_id=run_id,
            split=manifest["split"],
            pubchem_holds_solutions=manifest["pubchem_holds_solutions"],
            molecules=molecules,
        )

    @staticmethod
    def _load_pickle(run_id: str, path: Path) -> KeptPools:
        payload = pickle.loads(path.read_bytes())
        spectra: dict[str, list[tuple[int, Spectrum]]] = {}

        for (molecule, spectrum_id), entry in payload.get("hits", {}).items():
            row = int(str(spectrum_id).removeprefix("train_"))
            spectra.setdefault(molecule, []).append(
                (
                    row,
                    Spectrum(
                        spectrum_id=str(spectrum_id),
                        adduct=entry["adduct"],
                        precursor_mz=float(entry["precursor_mz"]),
                        mzs=np.asarray(entry["mzs"], dtype=np.float64),
                        intensities=np.asarray(entry["intensities"], dtype=np.float64),
                    ),
                )
            )
        true_structure_keys = payload.get("true_structure_keys", {})
        molecules = tuple(
            KeptMolecule(
                molecule_id=molecule,
                true_smiles=true_smiles,
                true_structure_key=true_structure_keys.get(molecule, ""),
                pool=tuple(PooledCandidate(**candidate) for candidate in payload["scored_pools"].get(molecule, [])),
                padding=tuple(Candidate(**candidate) for candidate in payload["padding"].get(molecule, [])),
                spectra=tuple(spectrum for _, spectrum in spectra.get(molecule, [])),
                spectrum_rows=tuple(row for row, _ in spectra.get(molecule, [])),
                stored_reciprocal_rank=payload["reciprocal_ranks"].get(molecule),
            )
            for molecule, true_smiles in payload["solution"].items()
        )
        return KeptPools(
            run_id=run_id,
            split=payload["split"],
            # A pickle that does not say is read by its split's name, as the split was built.
            pubchem_holds_solutions=bool(
                payload.get("pubchem_holds_solutions", payload["split"] not in IN_NO_DATABASE)
            ),
            molecules=molecules,
        )


def _spectra_of(folder: Path) -> dict[str, list[Spectrum]]:
    """Each kept molecule's spectra, in the order the run kept them."""
    spectra: dict[str, list[Spectrum]] = {}
    for row in pq.read_table(folder / SPECTRA_FILE).to_pylist():
        spectra.setdefault(row["molecule_id"], []).append(
            Spectrum(
                spectrum_id=row["spectrum_id"],
                adduct=row["adduct"],
                precursor_mz=row["precursor_mz"],
                mzs=np.asarray(row["mzs"], dtype=np.float64),
                intensities=np.asarray(row["intensities"], dtype=np.float64),
            )
        )
    return spectra


def _groups(joined: str | None) -> frozenset[PoolGroupName]:
    return frozenset(PoolGroupName(name) for name in (joined or "").split(GROUP_SEPARATOR) if name)


def _joined(groups: frozenset[PoolGroupName]) -> str:
    return GROUP_SEPARATOR.join(sorted(group.value for group in groups))


def _candidate_row(candidate: PooledCandidate) -> dict:
    row = candidate.model_dump()
    row["groups"] = _joined(candidate.groups)
    return row


def _molecules_table(molecules: Sequence[KeptMolecule]) -> pa.Table:
    return pa.Table.from_pylist(
        [
            {
                "molecule_id": molecule.molecule_id,
                "true_smiles": molecule.true_smiles,
                "true_structure_key": molecule.true_structure_key,
                "spectrum_rows": list(molecule.spectrum_rows),
                "reciprocal_rank": molecule.stored_reciprocal_rank,
            }
            for molecule in molecules
        ],
        schema=pa.schema(
            [
                ("molecule_id", pa.string()),
                ("true_smiles", pa.string()),
                ("true_structure_key", pa.string()),
                ("spectrum_rows", pa.list_(pa.int64())),
                ("reciprocal_rank", pa.float64()),
            ]
        ),
    )


def _spectra_table(molecules: Sequence[KeptMolecule]) -> pa.Table:
    return pa.Table.from_pylist(
        [
            {
                "molecule_id": molecule.molecule_id,
                "spectrum_id": spectrum.spectrum_id,
                "row": row,
                "adduct": spectrum.adduct,
                "precursor_mz": float(spectrum.precursor_mz),
                "mzs": np.asarray(spectrum.mzs, dtype=np.float64).tolist(),
                "intensities": np.asarray(spectrum.intensities, dtype=np.float64).tolist(),
            }
            for molecule in molecules
            for spectrum, row in zip(molecule.spectra, molecule.spectrum_rows, strict=True)
        ],
        schema=pa.schema(
            [
                ("molecule_id", pa.string()),
                ("spectrum_id", pa.string()),
                ("row", pa.int64()),
                ("adduct", pa.string()),
                ("precursor_mz", pa.float64()),
                ("mzs", pa.list_(pa.float64())),
                ("intensities", pa.list_(pa.float64())),
            ]
        ),
    )


def _field_arrow_type(name: str, field_info) -> pa.DataType:
    """Arrow storage type matching one `PooledCandidate` field annotation."""
    types = {"structure_key": pa.string(), "smiles": pa.string(), "groups": pa.string()}
    if name in types:
        return types[name]
    ann = str(field_info.annotation)
    if ann.startswith("tuple"):
        return pa.list_(pa.float64())
    if "bool" in ann:
        return pa.bool_()
    if "int" in ann:
        return pa.int64()
    return pa.float64()


def _pooled_schema(prefix: Sequence[tuple[str, pa.DataType]], candidates: Sequence[PooledCandidate]) -> pa.Schema:
    """The columns of a pooled candidate's fields, after `prefix`: a string, a float, an integer, a bool or a list of
    floats (a tuple field) each, null for None. A field of `FILLED_ONLY_FIELDS` is a column only when one of
    `candidates` fills it."""
    filled = {
        name for name in FILLED_ONLY_FIELDS if any(getattr(candidate, name) is not None for candidate in candidates)
    }
    fields = list(prefix)
    for name, field in PooledCandidate.model_fields.items():
        if name in FILLED_ONLY_FIELDS and name not in filled:
            continue
        fields.append((name, _field_arrow_type(name, field)))
    return pa.schema(fields)


def _pool_table(molecules: Sequence[KeptMolecule]) -> pa.Table:
    rows = []
    for molecule in molecules:
        for place, candidate in enumerate(molecule.pool):
            rows.append(
                {"molecule_id": molecule.molecule_id, "place": place, "in_pool": True, "score": None}
                | _candidate_row(candidate)
            )
        for place, candidate in enumerate(molecule.padding, start=len(molecule.pool)):
            rows.append(
                {
                    "molecule_id": molecule.molecule_id,
                    "place": place,
                    "in_pool": False,
                    "score": candidate.score,
                    "structure_key": candidate.structure_key,
                    "smiles": candidate.smiles,
                    "mass_error_ppm": candidate.mass_error_ppm,
                    "groups": "",
                }
            )
    schema = _pooled_schema(
        [("molecule_id", pa.string()), ("place", pa.int64()), ("in_pool", pa.bool_()), ("score", pa.float64())],
        [candidate for molecule in molecules for candidate in molecule.pool],
    )
    return pa.Table.from_pylist(rows, schema=schema)


def _answers_table(molecules: Sequence[KeptMolecule]) -> pa.Table:
    answers = [molecule.answer for molecule in molecules if molecule.answer is not None]
    rows = [
        {"molecule_id": molecule.molecule_id} | _candidate_row(molecule.answer)
        for molecule in molecules
        if molecule.answer is not None
    ]
    return pa.Table.from_pylist(rows, schema=_pooled_schema([("molecule_id", pa.string())], answers))
