"""Buoy observations into the database, ready to score forecasts against (Phase 2a, build step 4).

Three sources, three shapes, one table (db/init/006_observations.sql):

    eccc_swob             ECCC's SWOB-ML XML, one file per buoy per hour,
                          already saved by sr3 into data/raw/swob since Oct 28
    smartatlantic_erddap  SmartAtlantic's ERDDAP server, half-hourly CSV rows
    ndbc_realtime2        NDBC's text copy of ECCC buoys, last 25 hours only

config/obs_map.yaml says which field of each is which of our variables
and in what unit; config/sites.yaml says which buoy belongs to which
site, its anemometer height, and which source is the one scored
(primary_source). Every unit is checked against the config in every file
and converted with the same table the forecasts use (params.CONVERSIONS),
so a buoy's wind_speed and a model's wind_speed are the same thing in
the same unit.

Each pass:
  1. SWOB: parse files from the last day (every file, the first time).
  2. SmartAtlantic: re-fetch the last 48 hours (from Oct 28, the first time).
  3. NDBC: fetch all 25 rows. Every 30 minutes, not daily, because rows
     older than 25 hours are gone for good.
  4. QC (ingest/obsqc.py) over everything that came in, plus 12 hours
     before it so spikes and stuck sensors can be seen against neighbours.

Saving is idempotent: a report already stored is skipped, so re-running
a pass, or a whole backfill, adds nothing twice. If a source later sends
a different value or flag for the same report, the row is updated and its
verdict recomputed.

Run it:
    python -m ingest.observations               # every 30 minutes, until Ctrl+C
    python -m ingest.observations --once        # one pass, then exit
    python -m ingest.observations --qc-all      # re-run QC over all history (after changing a rule)
    python -m ingest.observations --crosscheck  # NDBC vs our SWOB parsing, hour by hour
    python -m ingest.observations --refetch-from 2026-10-28   # re-read history after an obs_map change
"""

import argparse
import csv
import io
import logging
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import psycopg
import yaml

from ingest.db import connect
from ingest.models import REPO_ROOT
from ingest.obsqc import Row, assess
from ingest.params import CONVERSIONS
from ingest.sitegrid import DEFAULT_SITES

log = logging.getLogger("ingest.observations")

DEFAULT_OBS_MAP = REPO_ROOT / "config" / "obs_map.yaml"
SWOB_FOLDER = REPO_ROOT / "data" / "raw" / "swob"
USER_AGENT = "grand-banks-windows observations (buoy verification, public data)"
PASS_SECONDS = 1800
TIMEOUT = 60

# Where the first SmartAtlantic fetch starts: the day our forecasts start.
HISTORY_START = datetime(2026, 10, 28, tzinfo=timezone.utc)
# How far back each later pass looks again, to pick up late or revised rows.
REFETCH = {"eccc_swob": timedelta(days=1), "smartatlantic_erddap": timedelta(hours=48)}
# Extra history loaded around new rows for the QC pass's neighbour checks.
QC_CONTEXT = timedelta(hours=12)

# SWOB-ML's two XML namespaces (the prefixes in the file's first line).
_NS = {"om": "http://www.opengis.net/om/1.0", "d": "http://dms.ec.gc.ca/schema/point-observation/2.0"}


class ObsError(Exception):
    """A file or response doesn't match config/obs_map.yaml (e.g. a unit changed)."""


@dataclass(frozen=True)
class FieldMap:
    """One source field and what it becomes (an entry in obs_map.yaml)."""

    name: str                   # the source's name, e.g. avg_wnd_spd_pst10mts
    variable: str               # ours, e.g. wind_speed
    unit_in_file: str
    unit: str
    window_minutes: int | None  # averaging period ending at the report time; None = undocumented
    wind_sensor: bool
    # For a direction from magnetic north: the source's declination by
    # year, ((2025, -17.45), (2026, -17.25)). Empty = already true north.
    declination: tuple[tuple[int, float], ...] = ()

    def convert(self, value: float, year: int | None = None) -> float:
        """The value in our unit; `year` is needed only for a magnetic direction."""
        v = CONVERSIONS[(self.unit_in_file, self.unit)](value)
        if self.declination:
            v += declination_for(self.declination, year)
        # 360 and 0 are the same direction; store one of them.
        return v % 360 if self.unit == "degrees" and "direction" in self.variable else v


def declination_for(table: tuple[tuple[int, float], ...], year: int | None) -> float:
    """The declination for `year`: that year's entry, else the latest year before it.

    A year past the table (say 2027, before anyone updates the config)
    uses the newest value, about 0.2 degrees out: far better than
    stopping the job on January 1. A year BEFORE the table is an error,
    since nothing older is known.
    """
    known = [(y, d) for y, d in table if year is not None and y <= year]
    if not known:
        raise ObsError(f"no magnetic declination for {year} (table starts {min(y for y, _ in table)})")
    return max(known)[1]


@dataclass(frozen=True)
class BuoySite:
    """A site with a buoy, from config/sites.yaml."""

    id: str
    lat: float
    lon: float
    buoy_id: str | None          # ECCC/WMO number, e.g. "44139"
    erddap_dataset: str | None   # e.g. "SMA_st_johns"
    primary_source: str | None
    anemometer_height_m: float | None


@dataclass(frozen=True)
class Obs:
    """One observation, ready to save: a row of the observations table."""

    site_id: str
    source: str
    obs_time: datetime
    variable: str
    value: float | None        # None = reported missing
    unit: str
    window_start: datetime | None
    window_end: datetime | None
    height_m: float | None
    source_flag: int | None
    source_ref: str


# --- config -----------------------------------------------------------------

def load_obs_map(path: Path = DEFAULT_OBS_MAP) -> tuple[dict, dict[str, list[FieldMap]], dict]:
    """Read config/obs_map.yaml: (each source's settings, its fields, the QC rules).

    Unknown unit conversions are refused here, at start-up, like param_map.
    """
    with open(path) as f:
        raw = yaml.safe_load(f)
    fields = {}
    for source, cfg in raw["sources"].items():
        fields[source] = []
        table = tuple(sorted((int(y), float(d)) for y, d in (cfg.get("magnetic_declination") or {}).items()))
        for name, spec in cfg["fields"].items():
            if (spec["unit_in_file"], spec["unit"]) not in CONVERSIONS:
                raise ObsError(f"{source} {name}: no known conversion from "
                               f"{spec['unit_in_file']!r} to {spec['unit']!r} (add one to params.CONVERSIONS)")
            # A magnetic field without a declination table would be stored
            # silently 17 degrees off: refuse it at start-up instead.
            if spec.get("magnetic") and not table:
                raise ObsError(f"{source} {name}: marked magnetic, but {source} has no magnetic_declination")
            fields[source].append(FieldMap(
                name=name, variable=spec["variable"], unit_in_file=spec["unit_in_file"],
                unit=spec["unit"], window_minutes=spec.get("window_minutes"),
                wind_sensor=bool(spec.get("wind_sensor")),
                declination=table if spec.get("magnetic") else (),
            ))
    return raw["sources"], fields, raw["qc"]


def load_buoy_sites(path: Path = DEFAULT_SITES) -> list[BuoySite]:
    """Sites in config/sites.yaml that have a buoy (buoy_id or erddap_dataset)."""
    with open(path) as f:
        raw = yaml.safe_load(f)
    return [
        BuoySite(
            id=s["id"], lat=float(s["lat"]), lon=float(s["lon"]),
            buoy_id=s.get("buoy_id"), erddap_dataset=s.get("erddap_dataset"),
            primary_source=s.get("primary_source"), anemometer_height_m=s.get("anemometer_height_m"),
        )
        for s in raw["sites"]
        if s.get("buoy_id") or s.get("erddap_dataset")
    ]


def _obs(site: BuoySite, source: str, t: datetime, fm: FieldMap, value: float | None,
         flag: int | None, ref: str) -> Obs:
    """Build one Obs: convert the unit, attach the window and the sensor height."""
    window = timedelta(minutes=fm.window_minutes) if fm.window_minutes else None
    return Obs(
        site_id=site.id, source=source, obs_time=t, variable=fm.variable,
        value=None if value is None else fm.convert(value, t.year), unit=fm.unit,
        window_start=t - window if window else None, window_end=t if window else None,
        height_m=site.anemometer_height_m if fm.wind_sensor else None,
        source_flag=flag, source_ref=ref,
    )


# --- ECCC SWOB-ML -------------------------------------------------------------

def parse_swob(path: Path, sites_by_buoy: dict[str, BuoySite], fields: list[FieldMap]) -> list[Obs]:
    """Every field we want from one SWOB-ML file. [] if it's not one of our buoys.

    A field the file marks MSNG, or leaves out, becomes a row with no
    value: a recorded gap. A unit that differs from obs_map.yaml raises
    ObsError, because the numbers would be read wrong.
    """
    root = ET.parse(path).getroot()

    def ident(name: str) -> str:
        el = root.find(f".//d:identification-elements/d:element[@name='{name}']", _NS)
        return el.get("value") if el is not None else ""

    site = sites_by_buoy.get(ident("wmo_synop_id"))
    if site is None:
        return []
    # ISO 8601 with a Z: "2026-12-09T14:05:00.000Z" -> timezone-aware UTC.
    t = datetime.fromisoformat(ident("date_tm"))

    elements = {el.get("name"): el for el in root.findall(".//om:result/d:elements/d:element", _NS)}
    out = []
    for fm in fields:
        el = elements.get(fm.name)
        if el is None or el.get("value") == "MSNG":
            out.append(_obs(site, "eccc_swob", t, fm, None, -1 if el is not None else None, path.name))
            continue
        if el.get("uom") != fm.unit_in_file:
            raise ObsError(f"{path.name} {fm.name}: unit is {el.get('uom')!r}, obs_map.yaml says {fm.unit_in_file!r}")
        qa = el.find("d:qualifier[@name='qa_summary']", _NS)
        flag = int(qa.get("value")) if qa is not None else None
        out.append(_obs(site, "eccc_swob", t, fm, float(el.get("value")), flag, path.name))
    return out


def _swob_files(since: datetime | None) -> list[Path]:
    """SWOB files whose report time (from the name) is at or after `since`; all if None.

    Names look like 2026-12-09-1405-4400139-AUTO-swob.xml.
    """
    out = []
    for p in sorted(SWOB_FOLDER.glob("*-swob.xml")):
        try:
            t = datetime.strptime(p.name[:15], "%Y-%m-%d-%H%M").replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        if since is None or t >= since:
            out.append(p)
    return out


# --- SmartAtlantic ERDDAP -----------------------------------------------------

def parse_erddap_csv(text: str, site: BuoySite, fields: list[FieldMap], ref: str) -> list[Obs]:
    """ERDDAP .csv: a header row, a units row, then data. "NaN" or empty = missing."""
    rows = list(csv.reader(io.StringIO(text)))
    header, units = rows[0], rows[1]
    col = {name: i for i, name in enumerate(header)}
    for fm in fields:
        if fm.name not in col:
            raise ObsError(f"{ref}: no column {fm.name}")
        if units[col[fm.name]] != fm.unit_in_file:
            raise ObsError(f"{ref} {fm.name}: unit is {units[col[fm.name]]!r}, obs_map.yaml says {fm.unit_in_file!r}")
    out = []
    for r in rows[2:]:
        t = datetime.fromisoformat(r[col["time"]])  # "2026-12-09T14:00:01Z", seconds kept
        for fm in fields:
            raw = r[col[fm.name]]
            value = None if raw in ("", "NaN") else float(raw)
            out.append(_obs(site, "smartatlantic_erddap", t, fm, value, None, ref))
    return out


def fetch_erddap(server: str, site: BuoySite, fields: list[FieldMap], since: datetime) -> list[Obs]:
    """SmartAtlantic rows from `since` onward. [] if there are none yet."""
    columns = ",".join(["time"] + [fm.name for fm in fields])
    # ERDDAP's constraint is "&time>=...": the ">=" must be URL-encoded.
    query = f"{columns}&time{urllib.parse.quote('>=')}{since:%Y-%m-%dT%H:%M:%SZ}"
    url = f"{server}/tabledap/{site.erddap_dataset}.csv?{query}"
    try:
        text = _get(url)
    except urllib.error.HTTPError as e:
        # ERDDAP answers a query with no rows with a 404 ("Your query
        # produced no matching results"). That's "nothing new", not an error.
        if e.code == 404:
            return []
        raise
    return parse_erddap_csv(text, site, fields, f"{site.erddap_dataset} from {since:%Y-%m-%dT%H:%MZ}")


# --- NDBC realtime2 -----------------------------------------------------------

def parse_ndbc(text: str, site: BuoySite, fields: list[FieldMap], ref: str) -> list[Obs]:
    """NDBC's fixed-width text: '#YY MM DD hh mm WDIR ...', a units row, then data. "MM" = missing."""
    lines = text.splitlines()
    header = lines[0].lstrip("#").split()
    units = lines[1].lstrip("#").split()
    col = {name: i for i, name in enumerate(header)}
    for fm in fields:
        if units[col[fm.name]] != fm.unit_in_file:
            raise ObsError(f"{ref} {fm.name}: unit is {units[col[fm.name]]!r}, obs_map.yaml says {fm.unit_in_file!r}")
    out = []
    for line in lines[2:]:
        v = line.split()
        if not v:
            continue
        t = datetime(int(v[0]), int(v[1]), int(v[2]), int(v[3]), int(v[4]), tzinfo=timezone.utc)
        for fm in fields:
            raw = v[col[fm.name]]
            out.append(_obs(site, "ndbc_realtime2", t, fm, None if raw == "MM" else float(raw), None, ref))
    return out


def fetch_ndbc(url_template: str, site: BuoySite, fields: list[FieldMap]) -> list[Obs]:
    """All rows NDBC holds for the site's buoy. [] if the buoy is silent (404)."""
    url = url_template.format(buoy_id=site.buoy_id)
    try:
        text = _get(url)
    except urllib.error.HTTPError as e:
        if e.code == 404:  # 44251 and the other silent buoys
            return []
        raise
    return parse_ndbc(text, site, fields, f"{site.buoy_id}.txt fetched {datetime.now(timezone.utc):%Y-%m-%dT%H:%MZ}")


def _get(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        return r.read().decode()


# --- database -----------------------------------------------------------------

def save_observations(conn: psycopg.Connection, obs: list[Obs]) -> tuple[int, int]:
    """Store observations. Returns (new rows, rows the source changed).

    A report already stored with the same value and flag is left alone.
    If the value or flag changed (a source revised it), the row is
    updated, updated_at set, and its verdict reset for the QC pass.
    """
    new = changed = 0
    with conn.transaction():
        for o in obs:
            row = conn.execute(
                """
                INSERT INTO observations (site_id, source, obs_time, variable, value, unit,
                    window_start, window_end, height_m, source_flag, source_ref)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (site_id, source, obs_time, variable) DO UPDATE SET
                    value = EXCLUDED.value, unit = EXCLUDED.unit,
                    window_start = EXCLUDED.window_start, window_end = EXCLUDED.window_end,
                    height_m = EXCLUDED.height_m, source_flag = EXCLUDED.source_flag,
                    source_ref = EXCLUDED.source_ref, updated_at = now(),
                    qc_status = 'unchecked', qc_reason = NULL
                WHERE observations.value IS DISTINCT FROM EXCLUDED.value
                   OR observations.source_flag IS DISTINCT FROM EXCLUDED.source_flag
                -- xmax = 0 only for a freshly inserted row: Postgres's way
                -- of telling an insert from an update in one statement.
                RETURNING (xmax = 0)
                """,
                (o.site_id, o.source, o.obs_time, o.variable, o.value, o.unit,
                 o.window_start, o.window_end, o.height_m, o.source_flag, o.source_ref),
            ).fetchone()
            if row is not None:  # None: unchanged, nothing written
                new, changed = (new + 1, changed) if row[0] else (new, changed + 1)
    return new, changed


def newest_obs_time(conn: psycopg.Connection, source: str, site_id: str) -> datetime | None:
    return conn.execute(
        "SELECT max(obs_time) FROM observations WHERE source = %s AND site_id = %s", (source, site_id)
    ).fetchone()[0]


def run_qc(conn: psycopg.Connection, site: BuoySite, source: str, since: datetime | None, rules: dict) -> int:
    """Recompute verdicts for one site's rows from one source, from `since` (all if None).

    Returns how many verdicts changed.
    """
    start = since - QC_CONTEXT if since else datetime.min.replace(tzinfo=timezone.utc)
    rows = conn.execute(
        """SELECT obs_time, variable, value, source_flag, qc_status, qc_reason
           FROM observations WHERE site_id = %s AND source = %s AND obs_time >= %s""",
        (site.id, source, start),
    ).fetchall()
    verdicts = assess([Row(t, var, val, flag) for t, var, val, flag, _, _ in rows], site.lat, site.lon, rules, source)
    changed = 0
    with conn.transaction():
        for t, var, _, _, old_status, old_reason in rows:
            if since and t < since:
                continue  # context only: its verdict is left to its own pass
            status, reason = verdicts[(t, var)]
            if (status, reason) != (old_status, old_reason):
                conn.execute(
                    """UPDATE observations SET qc_status = %s, qc_reason = %s
                       WHERE site_id = %s AND source = %s AND obs_time = %s AND variable = %s""",
                    (status, reason, site.id, source, t, var),
                )
                changed += 1
    return changed


# --- one pass -----------------------------------------------------------------

def run_pass(conn: psycopg.Connection, sources: dict, fields: dict[str, list[FieldMap]],
             rules: dict, sites: list[BuoySite], refetch_from: datetime | None = None) -> None:
    """Collect from every source, save, then QC what came in.

    refetch_from: read SWOB files and SmartAtlantic rows from this time
    instead of the usual last day or two. Used once after obs_map.yaml
    changes how stored values are read (a new field, a conversion), so
    history is rewritten too; save_observations updates only rows whose
    value actually changed.
    """
    by_buoy = {s.buoy_id: s for s in sites if s.buoy_id}
    collected: dict[tuple[str, str], list[Obs]] = defaultdict(list)  # (site, source) -> observations

    # 1. SWOB, from files already on disk.
    newest = [newest_obs_time(conn, "eccc_swob", s.id) for s in by_buoy.values()]
    since = min((t for t in newest if t), default=None)
    since = since - REFETCH["eccc_swob"] if since and all(newest) else None
    if refetch_from:
        since = refetch_from
    for path in _swob_files(since):
        try:
            for o in parse_swob(path, by_buoy, fields["eccc_swob"]):
                collected[(o.site_id, o.source)].append(o)
        except (ObsError, ET.ParseError, ValueError) as e:
            log.warning("%s: skipped: %s", path.name, e)

    # 2. SmartAtlantic, and 3. NDBC, over the network. One failing source
    # mustn't stop the others; it's tried again next pass.
    for site in sites:
        try:
            if site.erddap_dataset:
                last = newest_obs_time(conn, "smartatlantic_erddap", site.id)
                start = last - REFETCH["smartatlantic_erddap"] if last else HISTORY_START
                start = refetch_from or start
                for o in fetch_erddap(sources["smartatlantic_erddap"]["server"], site,
                                      fields["smartatlantic_erddap"], start):
                    collected[(o.site_id, o.source)].append(o)
            if site.buoy_id:
                for o in fetch_ndbc(sources["ndbc_realtime2"]["url"], site, fields["ndbc_realtime2"]):
                    collected[(o.site_id, o.source)].append(o)
        except (ObsError, urllib.error.URLError, OSError, ValueError, IndexError) as e:
            log.warning("%s: fetch failed: %s", site.id, e)

    # 4. Save and QC, one (site, source) at a time.
    site_by_id = {s.id: s for s in sites}
    for (site_id, source), obs in sorted(collected.items()):
        new, changed = save_observations(conn, obs)
        if new or changed:
            first = min(o.obs_time for o in obs)
            verdicts = run_qc(conn, site_by_id[site_id], source, first, rules)
            log.info("%s %s: %d new, %d revised, %d verdicts set", site_id, source, new, changed, verdicts)


# --- cross-check ----------------------------------------------------------------

def crosscheck(conn: psycopg.Connection, site_id: str = "banquereau_bank") -> None:
    """Print NDBC's copy of each hour next to our SWOB parse of the same report.

    NDBC labels the hh:05 SWOB report as hh:00. If our parsing (units,
    fields) is right, they agree to NDBC's rounding.
    """
    rows = conn.execute(
        """
        SELECT n.obs_time, n.variable, n.value, s.value
        FROM observations n
        JOIN observations s ON s.site_id = n.site_id AND s.variable = n.variable
             AND s.source = 'eccc_swob' AND s.obs_time = n.obs_time + interval '5 minutes'
        WHERE n.source = 'ndbc_realtime2' AND n.site_id = %s
          AND n.value IS NOT NULL AND s.value IS NOT NULL
        ORDER BY n.variable, n.obs_time
        """,
        (site_id,),
    ).fetchall()
    gaps: dict[str, list[float]] = defaultdict(list)
    for _, variable, ndbc, swob in rows:
        d = abs(ndbc - swob)
        gaps[variable].append(min(d, 360 - d) if "direction" in variable else d)
    for variable, d in sorted(gaps.items()):
        print(f"{variable:28s} {len(d):3d} hours   largest difference {max(d):.2f}   mean {sum(d) / len(d):.2f}")
    if not gaps:
        print("no hours in common yet")


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect buoy observations and quality-check them.")
    parser.add_argument("--once", action="store_true", help="one pass, then exit")
    parser.add_argument("--qc-all", action="store_true", help="re-run QC over all history, then exit")
    parser.add_argument("--crosscheck", action="store_true", help="compare NDBC with our SWOB parse, then exit")
    parser.add_argument("--refetch-from", type=lambda s: datetime.fromisoformat(s).replace(tzinfo=timezone.utc),
                        help="one pass re-reading SWOB and SmartAtlantic from this UTC date "
                             "(e.g. 2026-10-28), after an obs_map.yaml change; then exit")
    args = parser.parse_args()

    logging.Formatter.converter = time.gmtime
    logging.basicConfig(level=logging.INFO, format="%(asctime)sZ %(levelname)s %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S")

    # Config is read once, here: a mistake in it stops the job at start-up.
    sources, fields, rules = load_obs_map()
    sites = load_buoy_sites()

    with connect() as conn:
        conn.autocommit = True  # each save and QC pass commits in its own transaction block
        if args.crosscheck:
            crosscheck(conn)
            return
        if args.qc_all:
            for site in sites:
                for source in fields:
                    n = run_qc(conn, site, source, None, rules)
                    if n:
                        log.info("%s %s: %d verdicts changed", site.id, source, n)
            return
        if args.refetch_from:
            run_pass(conn, sources, fields, rules, sites, refetch_from=args.refetch_from)
            return
        while True:
            run_pass(conn, sources, fields, rules, sites)
            if args.once:
                break
            time.sleep(PASS_SECONDS)


# Runs main() only when started as a program, not when imported.
if __name__ == "__main__":
    main()
