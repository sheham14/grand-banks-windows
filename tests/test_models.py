"""Tests for ingest/models.py and config/models.yaml.

The comparisons against data/raw/ use real files received on 2026-10-28.
data/ isn't in git, so those tests skip on a machine without downloads.
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

from ingest.filenames import parse_filename
from ingest.models import REPO_ROOT, expected_files, load_models

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
MODELS = load_models()


def utc(*args):
    return datetime(*args, tzinfo=timezone.utc)


def test_files_per_run():
    # 49 lead hours (000-048 inclusive), not 48: the fencepost check.
    assert MODELS["HRDPS"].files_per_run == 4 * 49 == 196
    assert MODELS["RDWPS"].files_per_run == 2 * 49 == 98


def test_expected_set_has_that_many_names():
    # A set drops duplicates, so this also proves no name is built twice.
    assert len(expected_files(MODELS["HRDPS"], utc(2026, 10, 28, 12))) == 196


@pytest.mark.parametrize(
    "model, folder, run_time",
    [
        ("HRDPS", "hrdps", utc(2026, 10, 28, 12)),
        ("RDWPS", "rdwps", utc(2026, 10, 28, 6)),
    ],
)
def test_expected_matches_real_run(model, folder, run_time):
    # The names we build must be exactly the names ECCC sent:
    # nothing missing, nothing extra, every character the same.
    prefix = run_time.strftime("%Y%m%dT%HZ")
    received = {p.name for p in (RAW / folder).glob(prefix + "_*.grib2")}
    if not received:
        pytest.skip(f"no {model} {prefix} files in {RAW / folder}")
    assert expected_files(MODELS[model], run_time) == received


@pytest.mark.parametrize("model", ["HRDPS", "RDWPS"])
def test_names_parse_back(model):
    # Every name models.py builds must be read back the same way by
    # filenames.py, so the two halves of the code can't drift apart.
    cfg = MODELS[model]
    run_time = utc(2026, 10, 28, 18)
    for name in expected_files(cfg, run_time):
        f = parse_filename(name)
        assert f.model == model
        assert f.run_time == run_time
        assert f.variable in {v.name for v in cfg.variables}
        assert f.lead_hours in cfg.lead_hours


@pytest.mark.parametrize(
    "run_time",
    [
        utc(2026, 10, 28, 3),                     # no 03Z run
        utc(2026, 10, 28, 12, 30),                # not on the hour
        datetime(2026, 10, 28, 12),               # naive: no time zone
        datetime(2026, 10, 28, 9, 30,             # 12Z, but written in NDT
                 tzinfo=timezone(timedelta(hours=-2.5))),
    ],
)
def test_bad_run_times_are_rejected(run_time):
    with pytest.raises(ValueError):
        expected_files(MODELS["HRDPS"], run_time)


def test_sea_mask_must_be_a_downloaded_variable(tmp_path):
    # A land field we never download would make every run fail later.
    raw = yaml.safe_load((REPO_ROOT / "config" / "models.yaml").read_text())
    raw["models"]["HRDPS"]["sea_mask"] = "LAND"
    path = tmp_path / "models.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="sea_mask LAND isn't one of its variables"):
        load_models(path)


def test_skip_sites_default_to_none():
    assert load_models()["HRDPS"].skip_sites == {}


def test_gfs_run_has_three_fields_for_121_hours():
    gfs = load_models()["GFS"]
    assert gfs.files_per_run == 3 * 121
    run = datetime(2026, 12, 8, 12, tzinfo=timezone.utc)
    assert "20261208T12Z_NOAA_GFS_UGRD_AGL-10m_LatLon0.25_PT120H.grib2" in expected_files(gfs, run)


def test_gfswave_skips_st_johns_with_a_reason():
    assert "sheltered" in load_models()["GFSWAVE"].skip_sites["st_johns_smartatlantic"]


def _models_with(tmp_path, **changes):
    raw = yaml.safe_load((REPO_ROOT / "config" / "models.yaml").read_text())
    for model, (key, value) in changes.items():
        if value is None:
            raw["models"][model].pop(key)
        else:
            raw["models"][model][key] = value
    path = tmp_path / "models.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def test_model_needs_exactly_one_source(tmp_path):
    both = _models_with(tmp_path, GFS=("datamart_path", "x/{name}"))
    with pytest.raises(ValueError, match="exactly one of datamart_path and s3_url"):
        load_models(both)


def test_s3_variables_need_their_index_text(tmp_path):
    raw = yaml.safe_load((REPO_ROOT / "config" / "models.yaml").read_text())
    del raw["models"]["GFS"]["variables"][0]["index"]
    path = tmp_path / "models.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="needs its 'index' text"):
        load_models(path)
