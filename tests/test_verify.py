"""Tests for ingest/verify.py.

The rules are tested on small hand-made pairs, where the right answer
can be worked out on paper. One test then runs a whole snapshot against
the test database (skips without Postgres): two models, a day of buoy
reports with one suspect hour, to check the pieces fit together,
including the obs_on_the_hour view's window-centre matching.

These hand-made values are test inputs, not data: nothing here is
stored outside the throwaway test database.
"""

import math
from datetime import datetime, timedelta, timezone

import pytest

from ingest.models import load_models
from ingest.observations import load_buoy_sites
from ingest.verify import (
    Pair,
    VerifyError,
    bucket_of,
    build_pairs,
    compute,
    error,
    load_config,
    score,
    speed_bin,
    stability_class,
    wind_factor,
)

CFG = load_config()
T0 = datetime(2026, 12, 1, 0, tzinfo=timezone.utc)


def h(n: int) -> datetime:
    """T0 plus n hours."""
    return T0 + timedelta(hours=n)


# --- the small rules ------------------------------------------------------------

def test_wind_factor_5m_to_10m():
    # ln(10/0.0002) / ln(5/0.0002) = 10.820 / 10.127
    assert wind_factor(5, 10, 0.0002) == pytest.approx(1.068, abs=0.001)


def test_lead_buckets_have_no_shared_edges():
    assert bucket_of(0, CFG["lead_buckets"]) == "analysis"
    assert bucket_of(24, CFG["lead_buckets"]) == "1-24"
    assert bucket_of(25, CFG["lead_buckets"]) == "25-48"
    assert bucket_of(48, CFG["lead_buckets"]) == "25-48"
    assert bucket_of(121, CFG["lead_buckets"]) is None


def test_overlapping_buckets_are_refused(tmp_path):
    p = tmp_path / "v.yaml"
    p.write_text("lead_buckets: [[1, 24], [24, 48]]\n")
    with pytest.raises(VerifyError, match="24-48"):
        load_config(p)


def test_direction_error_goes_the_short_way():
    assert error(350, 10, True) == -20   # 20 degrees anticlockwise, not +340
    assert error(10, 350, True) == 20
    assert error(350, 10, False) == 340  # speeds are plain differences


def test_stability_and_speed_slices():
    assert stability_class(6.6, 7.7, 1.0) == "unstable"   # 44139 on Dec 9 14Z
    assert stability_class(7.0, 7.5, 1.0) == "neutral"
    assert stability_class(9.0, 7.5, 1.0) == "stable"
    assert stability_class(None, 7.5, 1.0) is None
    edges = CFG["subsets"]["obs_speed_bins_ms"]
    assert speed_bin(4.99, edges) == "0-5"
    assert speed_bin(5.0, edges) == "5-10"
    assert speed_bin(22.0, edges) == "15+"


# --- pairing --------------------------------------------------------------------

def test_pairing_rules():
    obs = {
        ("wind_speed", h(0)): (10.0, "ok"),
        ("wind_speed", h(1)): (12.0, "ok"),
        ("wind_speed", h(2)): (14.0, "suspect"),   # QC: excluded, counted as such
        ("wind_speed", h(3)): (None, "missing"),   # reported missing: excluded too
        # h(4): no report at all, so no pair and not "excluded"
    }
    forecasts = [(h(0), lead, h(lead), 11.0) for lead in range(5)]
    pairs, excluded = build_pairs(forecasts, obs, "wind_speed", "wind_speed", CFG)
    assert [p.lead for p in pairs] == [0, 1]
    assert excluded == [(h(0), 2), (h(0), 3)]
    assert pairs[1].persistence == 10.0  # the buoy at the run's start time


def test_scaled_pairs_scale_persistence_too():
    obs = {("wind_speed", h(0)): (10.0, "ok"), ("wind_speed", h(1)): (10.0, "ok")}
    pairs, _ = build_pairs([(h(0), 1, h(1), 11.0)], obs, "wind_speed", "wind_speed", CFG, factor=1.068)
    assert pairs[0].obs == pytest.approx(10.68)
    assert pairs[0].persistence == pytest.approx(10.68)


def test_calm_hours_skip_direction():
    obs = {("wind_direction", h(1)): (200.0, "ok"), ("wind_speed", h(1)): (2.5, "ok"),
           ("wind_direction", h(2)): (200.0, "ok"), ("wind_speed", h(2)): (3.0, "ok")}
    forecasts = [(h(0), 1, h(1), 250.0), (h(0), 2, h(2), 250.0)]
    pairs, excluded = build_pairs(forecasts, obs, "wind_direction", "wind_direction", CFG)
    assert [p.lead for p in pairs] == [2]  # 2.5 m/s is calm, 3.0 isn't
    assert excluded == []                  # skipped by rule, not by QC


def test_flat_seas_skip_period():
    obs = {("wave_period_peak", h(1)): (4.0, "ok"), ("wave_height", h(1)): (0.4, "ok"),
           ("wave_period_peak", h(2)): (9.0, "ok"), ("wave_height", h(2)): (2.0, "ok")}
    forecasts = [(h(0), 1, h(1), 8.0), (h(0), 2, h(2), 9.5)]
    pairs, _ = build_pairs(forecasts, obs, "wave_period_peak", "wave_period_peak", CFG)
    assert [p.lead for p in pairs] == [2]


# --- scoring --------------------------------------------------------------------

def _pair(lead, forecast, obs, persistence=None):
    return Pair(h(0), lead, h(lead), forecast, obs, persistence, None, None)


def test_score_by_hand():
    # Errors +1, -1, +2: bias 2/3, MAE 4/3, RMSE sqrt(6/3), median |e| 1.
    pairs = [_pair(1, 11, 10, 10), _pair(2, 9, 10, 10), _pair(3, 12, 10, 13)]
    s = score(pairs, "wind_speed", CFG)
    assert s["bias"] == pytest.approx(2 / 3)
    assert s["mae"] == pytest.approx(4 / 3)
    assert s["rmse"] == pytest.approx(math.sqrt(2))
    assert s["median_ae"] == 1
    assert (s["n_pairs"], s["n_hours"], s["n_runs"], s["n_days"]) == (3, 3, 1, 1)
    # Persistence errors 0, 0, 3.
    assert s["persistence_mae"] == pytest.approx(1.0)
    assert s["n_persistence"] == 3
    assert s["within_fraction"] is None  # period only


def test_period_flips_and_within_15_percent():
    # Errors 0.5 (within 15% of 10), -2 (not), +6 (a flip: swell vs wind sea).
    pairs = [_pair(1, 10.5, 10), _pair(2, 8, 10), _pair(3, 16, 10)]
    s = score(pairs, "wave_period_peak", CFG)
    assert s["within_fraction"] == pytest.approx(1 / 3)
    assert s["n_flips"] == 1


# --- a whole snapshot against the test database --------------------------------------

def _run(conn, model, run_time, values, unit="m/s", variable="wind_speed"):
    run_id = conn.execute(
        """INSERT INTO runs (model, run_time, files_expected, status, extracted_at)
           VALUES (%s, %s, 1, 'complete', now()) RETURNING id""", (model, run_time)).fetchone()[0]
    for lead, value in values.items():
        conn.execute(
            """INSERT INTO point_forecasts (run_id, site_id, variable, lead_hours, valid_time, value, unit)
               VALUES (%s, 'banquereau_bank', %s, %s, %s, %s, %s)""",
            (run_id, variable, lead, run_time + timedelta(hours=lead), value, unit))


def test_whole_snapshot(conn):
    # A day of 44139 reports at hh:05, wind 10 m/s averaged :55-:05, so
    # centred on the hour. The 06:05 report is suspect.
    for n in range(32):
        t = h(n) + timedelta(minutes=5)
        conn.execute(
            """INSERT INTO observations (site_id, source, obs_time, variable, value, unit,
                   window_start, window_end, height_m, source_flag, qc_status, source_ref)
               VALUES ('banquereau_bank', 'eccc_swob', %s, 'wind_speed', 10.0, 'm/s', %s, %s, 5, 100, %s, 'test')""",
            (t, t - timedelta(minutes=10), t, "suspect" if n == 6 else "ok"))
    # HRDPS forecasts 11 everywhere; GFS 9, but has no lead 10.
    _run(conn, "HRDPS", T0, {lead: 11.0 for lead in range(31)})
    _run(conn, "GFS", T0, {lead: 9.0 for lead in range(31) if lead != 10})

    sites = {s.id: s for s in load_buoy_sites()}
    now = h(24 * 4)  # 48 h settling still leaves all 31 hours scored
    cutoff, rows, not_scored = compute(conn, CFG, now, sites, load_models())
    assert cutoff == now - timedelta(hours=48)

    def row(model, sample="all", bucket="1-24", adjustment="raw", period="since_start", subset="all"):
        found = [r for r in rows if (r["model"], r["sample"], r["lead_bucket"], r["adjustment"],
                                     r["period"], r["subset"], r["variable"])
                 == (model, sample, bucket, adjustment, period, subset, "wind_speed")]
        assert len(found) == 1
        return found[0]

    hrdps = row("HRDPS")
    assert (hrdps["n_pairs"], hrdps["n_excluded_qc"]) == (23, 1)  # 24 leads, the suspect hour out
    assert hrdps["bias"] == pytest.approx(1.0)
    assert hrdps["persistence_mae"] == pytest.approx(0.0)        # the buoy never changed
    assert row("GFS")["n_pairs"] == 22                            # no lead 10 either
    assert row("HRDPS", bucket="analysis")["n_pairs"] == 1
    assert row("HRDPS", bucket="25-48")["n_pairs"] == 6           # leads 25-30
    # Head to head: both scored on the same 22 pairs.
    assert row("HRDPS", sample="common")["n_pairs"] == 22
    assert row("GFS", sample="common")["compared_with"] == "HRDPS"
    # 5 m -> 10 m: 10 m/s becomes 10.68, so HRDPS's +1 bias shrinks.
    assert row("HRDPS", adjustment="neutral_10m")["bias"] == pytest.approx(11 - 10 * wind_factor(5, 10, 0.0002))
    # Not scored, with reasons: GFS and GFS-Wave at St. John's.
    skipped = {(n["site"], n["model"]) for n in not_scored}
    assert {("st_johns_smartatlantic", "GFS"), ("st_johns_smartatlantic", "GFSWAVE")} <= skipped
