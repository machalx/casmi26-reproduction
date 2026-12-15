"""Resolve the registered trainers and their command lines in isolation."""

import unittest
import subprocess
import sys
import tempfile
from pathlib import Path

import train


class TrainingCommands(unittest.TestCase):
    def test_stage_commands(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            train.materialize(root)
            for name in train.RAW:
                file = root / "data" / name
                file.parent.mkdir(parents=True, exist_ok=True)
                file.touch()
            code = """
import sys
import os
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
sys.path.extend(str(p.resolve()) for p in Path("fits").iterdir() if p.is_dir())
os.environ["CASMI_DATA_DIR"]=str(Path("data").resolve())
import json
import shlex
import importlib
import runpy
from typer.main import get_command
from src.pipeline.factory import named_profile,profile_names
expected=json.load(open(sys.argv[2]))
assert {k:named_profile(k).settings_fingerprint for k in profile_names()} == expected
for stage in json.load(open(sys.argv[1])).values():
    for step in stage["steps"]:
        name, *args = shlex.split(step.replace("{prior}","0.2,0.2,0.3,0.3"))
        if name.startswith("fits/"):
            runpy.run_path(name,run_name="test_import")
            continue
        mod=importlib.import_module("cli."+name)
        if hasattr(mod,"app"):
            command=get_command(mod.app)
            if hasattr(command,"commands"):
                command=command.commands[args.pop(0)]
            command.make_context(name,args.copy())
        if "--profile" in args:
            named_profile(args[args.index("--profile")+1])
from cli.formula_ranker import vote_profile
vote_profile("rte",True)
"""
            subprocess.run(
                [
                    sys.executable,
                    "-IB",
                    "-c",
                    code,
                    str(train.TRAINING / "recipes.json"),
                    str(train.ROOT / "manifests/training-settings.json"),
                ],
                cwd=root,
                check=True,
            )
