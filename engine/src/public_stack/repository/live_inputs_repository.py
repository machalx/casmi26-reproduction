
import json
from pathlib import Path

from src.public_stack.datamodels import (
    InputStageReport,
    LiveInputsRecord,
    MainEngineListing,
    PinnedListInputs,
    SecondPassListing,
)
from src.public_stack.repository.channel_list_repository import CHANNEL_LISTS_FILE, ChannelListRepository
from src.public_stack.repository.second_engine_list_repository import (
    SECOND_ENGINE_LISTS_FILE,
    SecondEngineListRepository,
)

MAIN_LISTS_FILE = "main_lists.json"
SECOND_PASS_FILE = "second_pass.json"
MERGE_INPUTS_FILE = "fr2_inputs.json"
INPUT_STAGES_FILE = "fr2_input_stages.json"


class LiveInputsRepository:
    """Writes and reads one run's live inputs. It owns the files' names in the run's working folder."""

    def __init__(self, working_folder: Path):
        self.working_folder = working_folder

    def write(self, record: LiveInputsRecord, second_pass: SecondPassListing | None = None) -> None:
        """The record's lists, stages and merge's inputs, and the second pass when it ran."""
        self.working_folder.mkdir(parents=True, exist_ok=True)
        SecondEngineListRepository(self.working_folder / SECOND_ENGINE_LISTS_FILE).write(record.second)
        ChannelListRepository(self.working_folder / CHANNEL_LISTS_FILE).write(record.channel)
        (self.working_folder / MAIN_LISTS_FILE).write_text(record.main.model_dump_json(), encoding="utf-8")
        if second_pass is not None:
            (self.working_folder / SECOND_PASS_FILE).write_text(second_pass.model_dump_json(), encoding="utf-8")
        if record.merge_inputs is not None:
            # Written by `json`, which keeps a missing pool fit (nan) as their files do; pydantic would write null.
            kept = record.merge_inputs.model_copy(update={"spectra": {}}).model_dump(mode="python")
            (self.working_folder / MERGE_INPUTS_FILE).write_text(json.dumps(kept, default=sorted), encoding="utf-8")
        stages = [stage.model_dump(mode="json") for stage in record.stages]
        (self.working_folder / INPUT_STAGES_FILE).write_text(json.dumps(stages, indent=1), encoding="utf-8")

    def exists(self) -> bool:
        return (self.working_folder / MERGE_INPUTS_FILE).is_file()

    def merge_inputs(self) -> PinnedListInputs:
        """The merge's inputs as the run handed them, without the spectra."""
        stored = json.loads((self.working_folder / MERGE_INPUTS_FILE).read_text("utf-8"))
        return PinnedListInputs.model_validate(stored)

    def main_listing(self) -> MainEngineListing:
        return MainEngineListing.model_validate_json((self.working_folder / MAIN_LISTS_FILE).read_text("utf-8"))

    def stages(self) -> list[InputStageReport]:
        path = self.working_folder / INPUT_STAGES_FILE
        if not path.is_file():
            return []
        return [InputStageReport.model_validate(stage) for stage in json.loads(path.read_text("utf-8"))]
