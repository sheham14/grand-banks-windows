"""Nightly verification: how good have the forecasts been at the buoys? (Phase 2a, build step 5)

Pairs every stored forecast value with the buoy observation for the same
site and hour, and scores the errors (forecast minus observation) per
site x model x variable x lead-time bucket:

    bias   mean error         + = the model forecasts too high
    MAE    mean absolute error the typical miss
    RMSE   root mean square   like MAE, but big misses count more

Each row also carries how much data is behind it, how many buoy values
QC kept out, and the score of PERSISTENCE (the no-skill forecast "it
stays as the buoy measured at the run's start") on the same pairs: a
model that can't beat persistence isn't adding anything.

The rules live in config/verification.yaml; how an observation is put on
a forecast hour (the middle of its averaging window, rounded to the
nearest hour) is the obs_on_the_hour view in db/init/007_verification.sql.
The scores go to the verification_scores table, one snapshot per night,
each recomputed from all history.

The pieces, in the order a run uses them:

    load_forecasts / load_obs   read one site's data from the database
    build_pairs                 forecast + observation per (run, lead), filtered
    score                       bias, MAE, RMSE... of a list of pairs
    compute                     every site, model, variable, sample and bucket
    save_snapshot               one snapshot and its rows, in one transaction

Everything between loading and saving is plain Python on lists, so the
tests can check each rule with a handful of hand-made pairs.

Run it:
    python -m ingest.verify                  # every night at 03:00 UTC, until Ctrl+C
    python -m ingest.verify --once           # compute and save one snapshot now
    python -m ingest.verify --report         # print the newest snapshot
    python -m ingest.verify --pairs banquereau_bank HRDPS wind_speed
                                             # the matched pairs behind a score, as CSV

Simplifications, said plainly: two buoys; scores from about six weeks;
no confidence intervals yet (the Phase 4 scorecard); verification in
real offices uses dedicated tools (e.g. NOAA's MET), not a script like this.
"""

import argparse
import csv
import hashlib
import logging
import math
import statistics
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import psycopg
import yaml
from psycopg.types.json import Jsonb

from ingest.db import connect
from ingest.models import REPO_ROOT, load_models
from ingest.observations import DEFAULT_OBS_MAP, BuoySite, load_buoy_sites
from ingest.sitegrid import DEFAULT_SITES

log = logging.getLogger("ingest.verify")

DEFAULT_CONFIG = REPO_ROOT / "config" / "verification.yaml"

# The nightly run: at 03:00 UTC the previous day's buoy reports and the
# 18Z runs are all stored. The loop checks every 10 minutes whether
# tonight's snapshot exists yet, so a restart (or a VM reboot at 03:05)
# still gets one, and never two.
RUN_AT_HOUR = 3
CHECK_SECONDS = 600


class VerifyError(Exception):
    """The data or config can't be scored as asked (e.g. units differ)."""


@dataclass(frozen=True)
class Pair:
    """One forecast value with the buoy value it's scored against."""

    run_time: datetime
    lead: int                   # hours after run_time
    valid_time: datetime        # the hour both values are for
    forecast: float
    obs: float                  # already scaled to 10 m if this is the neutral_10m pairing
    persistence: float | None   # the buoy at run_time (same scaling); None = no counted value then
    stability: str | None       # 'unstable' / 'neutral' / 'stable'; None = no temperatures
    obs_speed: float | None     # buoy wind speed that hour, raw, for the speed slices


# (variable, hour) -> (value, qc_status). value None = reported missing.
ObsIndex = dict[tuple[str, datetime], tuple[float | None, str]]


# --- config ----------------------------------------------------------------------

def load_config(path: Path = DEFAULT_CONFIG) -> dict:
    """Read config/verification.yaml, refusing lead buckets that overlap or touch lead 0."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    previous_end = 0
    for start, end in cfg["lead_buckets"]:
        if start <= previous_end or end < start:
            raise VerifyError(f"lead bucket {start}-{end}: buckets must start after 0, "
                              f"not overlap, and go upward")
        previous_end = end
    return cfg


def config_hash(paths=(DEFAULT_CONFIG, DEFAULT_OBS_MAP, DEFAULT_SITES)) -> str:
    """A short fingerprint of every config file a score depends on."""
    h = hashlib.sha256()
    for p in paths:
        h.update(Path(p).read_bytes())
    return h.hexdigest()[:12]


# --- the rules, one small function each ---------------------------------------------

def wind_factor(anemometer_m: float, model_m: float, roughness_m: float) -> float:
    """Neutral log-profile factor from anemometer height to model height.

    1.068 for 5 m -> 10 m with roughness 0.2 mm. See verification.yaml
    for why this is an estimate.
    """
    return math.log(model_m / roughness_m) / math.log(anemometer_m / roughness_m)


def bucket_of(lead: int, buckets: list[list[int]]) -> str | None:
    """'analysis' for lead 0, '1-24' etc. for the rest, None if outside every bucket."""
    if lead == 0:
        return "analysis"
    for start, end in buckets:
        if start <= lead <= end:
            return f"{start}-{end}"
    return None


def error(forecast: float, obs: float, is_direction: bool) -> float:
    """Forecast minus observation; for directions, the shortest way round.

    350 forecast vs 10 observed is -20 (20 degrees anticlockwise), not 340.
    The result is always in -180..+180.
    """
    e = forecast - obs
    return (e + 180) % 360 - 180 if is_direction else e


def stability_class(air: float | None, sea: float | None, threshold: float) -> str | None:
    """Air colder than the sea by more than threshold = unstable, warmer = stable."""
    if air is None or sea is None:
        return None
    diff = air - sea
    return "unstable" if diff < -threshold else "stable" if diff > threshold else "neutral"


def speed_bin(speed: float | None, edges: list[float]) -> str | None:
    """'0-5', '5-10', ..., and '15+' for the last, open-ended bin."""
    if speed is None:
        return None
    for low, high in zip(edges, edges[1:]):
        if low <= speed < high:
            return f"{low:g}-{high:g}"
    return f"{edges[-1]:g}+" if speed >= edges[-1] else None


# --- pairing -----------------------------------------------------------------------

def counted(obs: ObsIndex, variable: str, hour: datetime, qc_counted: set[str]) -> float | None:
    """The buoy's value for that hour if it exists and QC counts it, else None."""
    value, status = obs.get((variable, hour), (None, None))
    return value if value is not None and status in qc_counted else None


def build_pairs(forecasts: list[tuple], obs: ObsIndex, variable: str, obs_variable: str,
                cfg: dict, factor: float = 1.0) -> tuple[list[Pair], list[tuple[datetime, int]]]:
    """Pair each forecast with its buoy value. Returns (pairs, excluded).

    forecasts: (run_time, lead_hours, valid_time, value) rows of one
      site, model and variable.
    factor: multiplies the buoy's wind speed (the neutral_10m pairing);
      1.0 = raw.
    excluded: (run_time, lead) of forecasts whose hour HAS a buoy report
      that QC didn't count (suspect, rejected, missing). Forecasts for
      hours with no report at all are neither paired nor counted.

    Hours dropped by a rule rather than by QC (near-calm for direction,
    near-flat sea for period) are left out silently: there the
    comparison doesn't mean much, whatever the data quality.
    """
    qc_ok = set(cfg["qc_counted"])
    is_direction = "direction" in variable
    is_period = "period" in variable
    pairs, excluded = [], []
    for run_time, lead, valid_time, value in forecasts:
        if (obs_variable, valid_time) not in obs:
            continue
        o = counted(obs, obs_variable, valid_time, qc_ok)
        if o is None:
            excluded.append((run_time, lead))
            continue
        speed = counted(obs, "wind_speed", valid_time, qc_ok)
        if is_direction and (speed is None or speed < cfg["direction"]["calm_below_ms"]):
            continue
        if is_period:
            hs = counted(obs, "wave_height", valid_time, qc_ok)
            if hs is None or hs < cfg["period"]["min_wave_height_m"]:
                continue
        p = counted(obs, obs_variable, run_time, qc_ok)
        pairs.append(Pair(
            run_time=run_time, lead=lead, valid_time=valid_time, forecast=value,
            obs=o * factor, persistence=None if p is None else p * factor,
            stability=stability_class(counted(obs, "air_temperature", valid_time, qc_ok),
                                      counted(obs, "sea_temperature", valid_time, qc_ok),
                                      cfg["subsets"]["stability_deg_c"]),
            obs_speed=speed,
        ))
    return pairs, excluded


# --- scoring -----------------------------------------------------------------------

def score(pairs: list[Pair], variable: str, cfg: dict) -> dict:
    """Bias, MAE, RMSE, median absolute error, data counts and persistence for some pairs."""
    is_direction = "direction" in variable
    errors = [error(p.forecast, p.obs, is_direction) for p in pairs]
    absolute = [abs(e) for e in errors]
    valid = [p.valid_time for p in pairs]
    out = {
        "n_pairs": len(pairs),
        "n_hours": len(set(valid)),
        "n_runs": len({p.run_time for p in pairs}),
        "n_days": len({t.date() for t in valid}),
        "first_valid": min(valid, default=None),
        "last_valid": max(valid, default=None),
        "bias": statistics.fmean(errors) if errors else None,
        "mae": statistics.fmean(absolute) if errors else None,
        "rmse": math.sqrt(statistics.fmean(e * e for e in errors)) if errors else None,
        "median_ae": statistics.median(absolute) if errors else None,
        "within_fraction": None,
        "n_flips": None,
    }
    if "period" in variable and pairs:
        frac, flip = cfg["period"]["within_fraction"], cfg["period"]["flip_s"]
        out["within_fraction"] = sum(abs(e) <= frac * p.obs for e, p in zip(errors, pairs)) / len(pairs)
        out["n_flips"] = sum(a > flip for a in absolute)
    persistence = [abs(error(p.persistence, p.obs, is_direction)) for p in pairs if p.persistence is not None]
    out["n_persistence"] = len(persistence)
    out["persistence_mae"] = statistics.fmean(persistence) if persistence else None
    out["persistence_rmse"] = math.sqrt(statistics.fmean(a * a for a in persistence)) if persistence else None
    return out


def bucket_rows(pairs: list[Pair], excluded: list[tuple[datetime, int]], variable: str,
                cfg: dict, labels: dict) -> list[dict]:
    """One row per lead bucket that has pairs (or QC exclusions).

    labels: the columns that are the same for every row (site, model,
    period, sample...).
    """
    by_bucket: dict[str, list[Pair]] = defaultdict(list)
    for p in pairs:
        b = bucket_of(p.lead, cfg["lead_buckets"])
        if b:
            by_bucket[b].append(p)
    excluded_by_bucket: dict[str, int] = defaultdict(int)
    for _, lead in excluded:
        b = bucket_of(lead, cfg["lead_buckets"])
        if b:
            excluded_by_bucket[b] += 1
    rows = []
    for b in sorted(set(by_bucket) | set(excluded_by_bucket), key=_bucket_order):
        rows.append({**labels, "lead_bucket": b, "n_excluded_qc": excluded_by_bucket[b],
                     **score(by_bucket[b], variable, cfg)})
    return rows


def _bucket_order(label: str) -> int:
    return -1 if label == "analysis" else int(label.split("-")[0])


# --- the database ------------------------------------------------------------------

def load_forecasts(conn: psycopg.Connection, site_id: str, model: str, variable: str,
                   cutoff: datetime) -> tuple[list[tuple], str | None]:
    """One site/model/variable's forecasts valid before cutoff, from good runs only.

    "Good": extracted, and not refused by the extractor (extract_error).
    Returns (rows, unit); rows are (run_time, lead_hours, valid_time, value).
    """
    rows = conn.execute(
        """
        SELECT r.run_time, p.lead_hours, p.valid_time, p.value, p.unit
        FROM point_forecasts p JOIN runs r ON r.id = p.run_id
        WHERE r.model = %s AND p.site_id = %s AND p.variable = %s AND p.member IS NULL
          AND r.extracted_at IS NOT NULL AND r.extract_error IS NULL
          AND p.valid_time < %s
        ORDER BY r.run_time, p.lead_hours
        """,
        (model, site_id, variable, cutoff),
    ).fetchall()
    units = {r[4] for r in rows}
    if len(units) > 1:
        raise VerifyError(f"{model} {site_id} {variable}: stored in several units {sorted(units)}")
    return [r[:4] for r in rows], units.pop() if units else None


def load_obs(conn: psycopg.Connection, site_id: str, source: str,
             cutoff: datetime) -> tuple[ObsIndex, dict[str, str]]:
    """One site's buoy values on the hour (obs_on_the_hour), and each variable's unit."""
    rows = conn.execute(
        """SELECT variable, valid_time, value, unit, qc_status FROM obs_on_the_hour
           WHERE site_id = %s AND source = %s AND valid_time < %s""",
        (site_id, source, cutoff),
    ).fetchall()
    return ({(v, t): (value, status) for v, t, value, _, status in rows},
            {v: unit for v, _, _, unit, _ in rows})


# --- one whole run -------------------------------------------------------------------

def collect_pairs(conn: psycopg.Connection, cfg: dict, cutoff: datetime,
                  sites: dict[str, BuoySite], models: dict) -> tuple[dict, list[dict]]:
    """Every pairing to score, and every site/model deliberately left out.

    Returns ({(site, model, variable, obs_variable, adjustment, unit): (pairs, excluded)},
             [{"site", "model", "reason"}]).
    """
    pairings: dict[tuple, tuple] = {}
    not_scored: list[dict] = []
    for site_id, site_cfg in cfg["sites"].items():
        site = sites[site_id]
        obs, obs_units = load_obs(conn, site_id, site.primary_source, cutoff)
        for variable, reason in (site_cfg.get("not_scored_variables") or {}).items():
            not_scored.append({"site": site_id, "model": "all", "variable": variable, "reason": reason})
        for model_name, model in models.items():
            reason = (site_cfg.get("skip_models") or {}).get(model_name) or model.skip_sites.get(site_id)
            if reason:
                not_scored.append({"site": site_id, "model": model_name, "variable": "all", "reason": reason})
                continue
            for variable, obs_variable in site_cfg["variables"].items():
                forecasts, unit = load_forecasts(conn, site_id, model_name, variable, cutoff)
                if not forecasts:
                    continue  # this model doesn't forecast this variable
                if obs_units.get(obs_variable, unit) != unit:
                    raise VerifyError(f"{site_id} {model_name} {variable}: forecast in {unit}, "
                                      f"buoy {obs_variable} in {obs_units[obs_variable]}")
                adjustments = {"raw": 1.0}
                height = site.anemometer_height_m
                wh = cfg["wind_height"]
                if variable == "wind_speed" and height and height != wh["model_height_m"]:
                    adjustments["neutral_10m"] = wind_factor(height, wh["model_height_m"], wh["roughness_m"])
                for adjustment, factor in adjustments.items():
                    pairings[(site_id, model_name, variable, obs_variable, adjustment, unit)] = \
                        build_pairs(forecasts, obs, variable, obs_variable, cfg, factor)
    return pairings, not_scored


def compute(conn: psycopg.Connection, cfg: dict, now: datetime,
            sites: dict[str, BuoySite], models: dict) -> tuple[datetime, list[dict], list[dict]]:
    """All score rows for a snapshot taken at `now`. Returns (cutoff, rows, not_scored)."""
    conn.execute("SET TIME ZONE 'UTC'")  # every hour and date below is a UTC one
    cutoff = now - timedelta(hours=cfg["settle_hours"])
    pairings, not_scored = collect_pairs(conn, cfg, cutoff, sites, models)

    recent = f"last_{cfg['recent_days']}_days"
    periods = {"since_start": None, recent: cutoff - timedelta(days=cfg["recent_days"])}
    rows: list[dict] = []
    for period, start in periods.items():
        def in_period(pairs, excluded):
            if start is None:
                return pairs, excluded
            # An excluded forecast's valid time is run_time + lead.
            return ([p for p in pairs if p.valid_time >= start],
                    [(r, l) for r, l in excluded if r + timedelta(hours=l) >= start])

        # Sample "all": every pair each model has.
        for (site_id, model, variable, obs_variable, adjustment, unit), (pairs, excluded) in pairings.items():
            pairs, excluded = in_period(pairs, excluded)
            labels = dict(period=period, sample="all", compared_with=None, site_id=site_id, model=model,
                          variable=variable, obs_variable=obs_variable, adjustment=adjustment,
                          subset="all", unit=unit)
            rows += bucket_rows(pairs, excluded, variable, cfg, labels)
            # Slices of the raw wind-speed pairs, since the start only.
            if variable == "wind_speed" and adjustment == "raw" and start is None:
                rows += _subset_rows(pairs, variable, cfg, labels)

        # Sample "common": head to head, on the pairs both models have.
        for comparison in cfg["comparisons"]:
            a, b = comparison["models"]
            for key in pairings:
                site_id, model, variable, obs_variable, adjustment, unit = key
                if model != a or variable not in comparison["variables"] \
                        or not cfg["sites"][site_id].get("compare"):
                    continue
                other = (site_id, b, variable, obs_variable, adjustment, unit)
                if other not in pairings:
                    continue
                (pa, ea), (pb, eb) = in_period(*pairings[key]), in_period(*pairings[other])
                both = {(p.run_time, p.lead) for p in pa} & {(p.run_time, p.lead) for p in pb}
                both_excluded = set(ea) & set(eb)
                for name, pairs, excluded, rival in ((a, pa, ea, b), (b, pb, eb, a)):
                    labels = dict(period=period, sample="common", compared_with=rival, site_id=site_id,
                                  model=name, variable=variable, obs_variable=obs_variable,
                                  adjustment=adjustment, subset="all", unit=unit)
                    rows += bucket_rows([p for p in pairs if (p.run_time, p.lead) in both],
                                        [e for e in excluded if e in both_excluded], variable, cfg, labels)
    return cutoff, rows, not_scored


def _subset_rows(pairs: list[Pair], variable: str, cfg: dict, labels: dict) -> list[dict]:
    """The same scores, split by air-sea stability and by observed wind speed."""
    rows = []
    slices: dict[str, list[Pair]] = defaultdict(list)
    for p in pairs:
        if p.stability:
            slices[f"stability:{p.stability}"].append(p)
        label = speed_bin(p.obs_speed, cfg["subsets"]["obs_speed_bins_ms"])
        if label:
            slices[f"obs_speed:{label}"].append(p)
    for subset, chosen in sorted(slices.items()):
        rows += bucket_rows(chosen, [], variable, cfg, {**labels, "subset": subset})
    return rows


COLUMNS = ("period", "sample", "compared_with", "site_id", "model", "variable", "obs_variable",
           "adjustment", "subset", "lead_bucket", "unit", "n_pairs", "n_hours", "n_runs", "n_days",
           "first_valid", "last_valid", "n_excluded_qc", "bias", "mae", "rmse", "median_ae",
           "within_fraction", "n_flips", "persistence_mae", "persistence_rmse", "n_persistence")


def save_snapshot(conn: psycopg.Connection, cfg: dict, now: datetime, cutoff: datetime,
                  rows: list[dict], not_scored: list[dict], fingerprint: str) -> int:
    """Store one snapshot and all its rows together (all or nothing). Returns its id."""
    with conn.transaction():
        snapshot_id = conn.execute(
            """INSERT INTO verification_snapshots (computed_at, cutoff, config_hash, qc_counted, not_scored, caveats)
               VALUES (%s, %s, %s, %s, %s, %s) RETURNING id""",
            (now, cutoff, fingerprint, cfg["qc_counted"], Jsonb(not_scored), Jsonb(cfg["caveats"])),
        ).fetchone()[0]
        with conn.cursor() as cur:
            cur.executemany(
                f"INSERT INTO verification_scores (snapshot_id, {', '.join(COLUMNS)}) "
                f"VALUES (%s, {', '.join(['%s'] * len(COLUMNS))})",
                [(snapshot_id, *(r[c] for c in COLUMNS)) for r in rows],
            )
    return snapshot_id


def run_once(conn: psycopg.Connection, cfg: dict) -> int:
    now = datetime.now(timezone.utc)
    sites = {s.id: s for s in load_buoy_sites()}
    cutoff, rows, not_scored = compute(conn, cfg, now, sites, load_models())
    snapshot_id = save_snapshot(conn, cfg, now, cutoff, rows, not_scored, config_hash())
    log.info("snapshot %d: %d rows, forecasts valid before %s", snapshot_id, len(rows),
             f"{cutoff:%Y-%m-%d %H:%MZ}")
    return snapshot_id


def due(conn: psycopg.Connection, now: datetime) -> bool:
    """Is tonight's snapshot due: past 03:00 UTC and none computed yet today?"""
    if now.hour < RUN_AT_HOUR:
        return False
    today = now.replace(hour=0, minute=0, second=0, microsecond=0)
    done = conn.execute("SELECT 1 FROM verification_snapshots WHERE computed_at >= %s LIMIT 1",
                        (today,)).fetchone()
    return done is None


# --- reading it back --------------------------------------------------------------------

def print_report(conn: psycopg.Connection) -> None:
    """The newest snapshot's main table: since the start, all leads by bucket, no slices."""
    snap = conn.execute(
        "SELECT id, computed_at, cutoff, config_hash, not_scored, caveats "
        "FROM verification_snapshots ORDER BY computed_at DESC LIMIT 1").fetchone()
    if snap is None:
        print("no snapshot yet: run python -m ingest.verify --once")
        return
    snapshot_id, computed_at, cutoff, fingerprint, not_scored, caveats = snap
    print(f"Snapshot {snapshot_id}, computed {computed_at:%Y-%m-%d %H:%MZ}, "
          f"forecasts valid before {cutoff:%Y-%m-%d %H:%MZ}, config {fingerprint}\n")
    rows = conn.execute(
        """SELECT sample, compared_with, site_id, variable, obs_variable, adjustment, model, lead_bucket,
                  unit, n_pairs, n_days, bias, mae, rmse, persistence_mae, n_excluded_qc,
                  within_fraction, n_flips
           FROM verification_scores
           WHERE snapshot_id = %s AND period = 'since_start' AND subset = 'all'
           ORDER BY site_id, variable, adjustment, sample, model,
                    CASE WHEN lead_bucket = 'analysis' THEN -1
                         ELSE split_part(lead_bucket, '-', 1)::int END""",
        (snapshot_id,),
    ).fetchall()
    heading = None
    for (sample, rival, site, variable, obs_variable, adjustment, model, bucket, unit, n, days,
         bias, mae, rmse, pmae, nx, within, flips) in rows:
        h = (site, variable, adjustment, sample)
        if h != heading:
            heading = h
            vs = f" vs {obs_variable}" if obs_variable != variable else ""
            print(f"\n{site}  {variable}{vs} ({unit}, {adjustment}), sample {sample}")
            print(f"  {'model':8s} {'lead h':9s} {'n':>6s} {'days':>4s} {'bias':>7s} {'MAE':>6s} "
                  f"{'RMSE':>6s} {'persist':>7s} {'QC out':>6s}")
        extra = f"  within15% {within:.0%} flips {flips}" if within is not None else ""
        rival_note = f" (vs {rival})" if rival else ""
        print(f"  {model:8s} {bucket:9s} {n:6d} {days:4d} {_f(bias):>7s} {_f(mae):>6s} {_f(rmse):>6s} "
              f"{_f(pmae):>7s} {nx:6d}{extra}{rival_note}")
    print("\nNot scored:")
    for item in not_scored:
        print(f"  {item['site']} {item['model']} {item['variable']}: {item['reason']}")
    print("\nCaveats:")
    for c in caveats:
        print(f"  - {c}")


def _f(x: float | None) -> str:
    return "-" if x is None else f"{x:.2f}"


def print_pairs(conn: psycopg.Connection, cfg: dict, site_id: str, model: str, variable: str) -> None:
    """Every matched pair behind one site/model/variable's scores, as CSV on stdout."""
    conn.execute("SET TIME ZONE 'UTC'")
    sites = {s.id: s for s in load_buoy_sites()}
    cutoff = datetime.now(timezone.utc) - timedelta(hours=cfg["settle_hours"])
    one_site = {**cfg, "sites": {site_id: cfg["sites"][site_id]}}
    pairings, _ = collect_pairs(conn, one_site, cutoff, {site_id: sites[site_id]},
                                {model: load_models()[model]})
    writer = csv.writer(sys.stdout)
    writer.writerow(["adjustment", "run_time", "lead", "valid_time", "forecast", "obs", "error", "persistence"])
    for (s, m, v, _, adjustment, _), (pairs, _) in pairings.items():
        if (s, m, v) != (site_id, model, variable):
            continue
        for p in pairs:
            writer.writerow([adjustment, f"{p.run_time:%Y-%m-%dT%H:%MZ}", p.lead, f"{p.valid_time:%Y-%m-%dT%H:%MZ}",
                             round(p.forecast, 3), round(p.obs, 3),
                             round(error(p.forecast, p.obs, "direction" in v), 3),
                             "" if p.persistence is None else round(p.persistence, 3)])


def main() -> None:
    parser = argparse.ArgumentParser(description="Score forecasts against buoy observations.")
    parser.add_argument("--once", action="store_true", help="compute and save one snapshot now, then exit")
    parser.add_argument("--report", action="store_true", help="print the newest snapshot, then exit")
    parser.add_argument("--pairs", nargs=3, metavar=("SITE", "MODEL", "VARIABLE"),
                        help="print the matched pairs behind one score as CSV, then exit")
    args = parser.parse_args()

    logging.Formatter.converter = time.gmtime
    logging.basicConfig(level=logging.INFO, format="%(asctime)sZ %(levelname)s %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S")

    cfg = load_config()  # once, at start-up: a config mistake stops the job here
    with connect() as conn:
        if args.report:
            print_report(conn)
        elif args.pairs:
            print_pairs(conn, cfg, *args.pairs)
        elif args.once:
            run_once(conn, cfg)
        else:
            while True:
                if due(conn, datetime.now(timezone.utc)):
                    run_once(conn, cfg)
                time.sleep(CHECK_SECONDS)


# Runs main() only when started as a program, not when imported.
if __name__ == "__main__":
    main()
