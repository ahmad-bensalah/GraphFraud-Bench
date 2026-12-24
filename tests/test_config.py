import argparse
from pathlib import Path

import pytest

from gfb.cli import _settings, output_dir
from gfb.config import DEFAULTS, load_config


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(text)
    return path


def test_the_repository_config_matches_the_defaults(monkeypatch):
    """config.toml documents the defaults; a full run with it gives the published results."""
    monkeypatch.delenv("GFB_DATA_ROOT", raising=False)
    monkeypatch.delenv("GFB_CONFIG", raising=False)
    assert load_config("config.toml") == DEFAULTS


def test_the_file_overrides_the_defaults(tmp_path, monkeypatch):
    monkeypatch.delenv("GFB_DATA_ROOT", raising=False)
    config = load_config(write(tmp_path, '[run]\nseeds = 2\n[data]\nsource = "synthetic"\n'))
    assert config["run"]["seeds"] == 2
    assert config["data"]["source"] == "synthetic"
    assert config["run"]["models"] == "all"


def test_the_environment_overrides_the_file(tmp_path, monkeypatch):
    monkeypatch.setenv("GFB_DATA_ROOT", "/elsewhere")
    assert load_config(write(tmp_path, '[data]\nroot = "here"\n'))["data"]["root"] == "/elsewhere"


def test_gfb_config_points_to_another_file(tmp_path, monkeypatch):
    monkeypatch.setenv("GFB_CONFIG", str(write(tmp_path, "[run]\nseeds = 3\n")))
    assert load_config()["run"]["seeds"] == 3


@pytest.mark.parametrize(
    "text",
    [
        "[runs]\nseeds = 2\n",
        "[run]\nseed = 2\n",
        '[data]\nsource = "kaggle"\n',
        "[run]\nseeds = 0\n",
    ],
    ids=["section", "key", "source", "seeds"],
)
def test_a_wrong_file_is_refused(tmp_path, text):
    with pytest.raises(ValueError):
        load_config(write(tmp_path, text))


def test_a_flag_overrides_the_file(tmp_path, monkeypatch):
    monkeypatch.delenv("GFB_DATA_ROOT", raising=False)
    path = write(tmp_path, '[run]\nseeds = 2\nmodels = "xgb"\n')
    args = argparse.Namespace(config=path, data=None, root=None, model=None, seeds=4, out=None)
    _settings(args)
    assert (args.seeds, args.model, args.data) == (4, "xgb", "elliptic")


def test_only_a_full_elliptic_run_writes_to_reports():
    assert output_dir("elliptic", "all", "") == Path("reports")
    assert output_dir("elliptic", "xgb", "") == Path("reports-partial")
    assert output_dir("synthetic", "all", "") == Path("reports-synthetic")
    assert output_dir("synthetic", "all", "/tmp/x") == Path("/tmp/x")
