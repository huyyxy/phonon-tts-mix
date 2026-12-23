"""Exercise Colab automatic restarts without connecting to Google or allocating a GPU."""
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest


@pytest.mark.parametrize("stage", ["text", "synthesis", "qc", "features", "train", "infer"])
def test_notebook_dispatch(tmp_path, monkeypatch, stage):
    project = Path(__file__).resolve().parents[1]
    doc = json.loads((project / "notebooks/colab_pipeline.ipynb").read_text())
    cells = ["".join(c["source"]) for c in doc["cells"] if c["cell_type"] == "code"]
    assert len(cells) == 9
    for src in cells:
        compile(src, "<notebook>", "exec")
    monkeypatch.setitem(sys.modules, "google.colab", MagicMock())
    monkeypatch.setitem(sys.modules, "IPython.display", MagicMock())
    root = tmp_path / "drive/MyDrive/Mini-Phonon/runs/pilot-v1"
    stages = ["text", "synthesis", "qc", "features", "train", "infer"]
    markers = ["manifests/text.jsonl", "audio/index.jsonl", "qc/accepted.jsonl", "features/index.json"]
    for path in markers[:stages.index(stage)]:
        item = root / path
        item.parent.mkdir(parents=True, exist_ok=True)
        item.touch()
    src = cells[0].replace("/content", str(tmp_path))
    if stage == "infer":
        src = src.replace('START = "auto"', 'START = "infer"')
    env = {}
    exec(src, env)
    assert env["ROOT"] == root
    assert env["stage"] == stage
    assert [s for s in stages if env["active"](s)] == stages[stages.index(stage):]
