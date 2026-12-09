"""Fetch NOAA's GFS and GFS-Wave from AWS, a few fields at a time (Phase 2a, build step 1).

ECCC pushes us one small file per field (sr3). NOAA instead publishes one
big file per lead hour on AWS: GFS's is about 500 MB, holding 743 fields.
We want 2 or 3 of them. Every big file has a small text index (.idx)
next to it, one line per field, giving where that field starts:

    588:405962266:d=2026120812:UGRD:10 m above ground:6 hour fcst:
    589:406544479:d=2026120812:VGRD:10 m above ground:6 hour fcst:
    590:407112002:d=2026120812:...

So message 588 (u wind at 10 m) is bytes 405962266 up to 406544478,
where the next one starts. An HTTP "Range" request downloads just those
bytes: 1.2 MB instead of 500 MB. This is what was done by hand on Nov 10.

Each field is saved as its own file, named in the same shape as ECCC's
(see filenames.py), e.g. 20261208T12Z_NOAA_GFS_UGRD_AGL-10m_LatLon0.25_PT006H.grib2.
From then on the scan, the GRIB checks, run statuses, the store job and
cleanup treat NOAA's models exactly like ECCC's. What to fetch (URL,
fields, lead hours) is all in config/models.yaml.

Rules this follows, each for a reason found before writing it:
  - A field is found by its EXACT index text ("UGRD:10 m above ground"),
    never by message number: 10 m wind is message 585/586 at hour 0 but
    588/589 at hour 6. And never by a prefix: "UGRD:10 m" also starts
    "UGRD:10 mb", a pressure level high in the atmosphere. Exactly one
    line must match.
  - A range request must come back as a range (HTTP 206). A server that
    ignores the Range header sends the whole 500 MB file with a 200.
  - Every piece must be one whole GRIB message: starts with "GRIB", ends
    with "7777", and its length matches the length GRIB writes in its
    own first 16 bytes.
  - Fields next to each other (u and v: 588 and 589) come in ONE request
    and are split afterwards: half the requests.
  - Each saved file gets NOAA's upload time (Last-Modified) as its
    modification time, which the scan records as published_at. Without
    it, backfilled files would look as if NOAA published them today.

A run is moved into the model's folder only once it's WHOLE. Files are
downloaded into a hidden staging folder (<folder>/.staging/<run>/),
which the scan doesn't look in. This matters most for the backfill: an
old run counts as "incomplete" the moment its first file is recorded
(it's long past its deadline), so half a run in the folder could be
extracted, then deleted by cleanup before the rest arrived, and never be
extracted in full. (The store job also waits for an incomplete run to go
quiet for 30 minutes; see db.next_run_to_extract.)

What to fetch is decided from the database, not from the disk: a file
already recorded in run_files counts as done even after cleanup deleted
it. So re-running a backfill never downloads a run again.

A live run is only started once its LAST lead hour's index exists, so we
never chase a run NOAA is still writing (it takes about 35 minutes).

Run it:
    python -m ingest.s3fetch                                  # every 5 minutes, until Ctrl+C
    python -m ingest.s3fetch --once                           # one pass, then exit
    python -m ingest.s3fetch --backfill-from 2026-10-28T18    # one-off: older runs, oldest first
"""

import argparse
import logging
import os
import shutil
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import psycopg

from ingest.db import connect, old_runs_on_disk, recorded_names
from ingest.models import REPO_ROOT, ModelConfig, Variable, expected_files, file_name, load_models
from ingest.status import expected_run_times

log = logging.getLogger("ingest.s3fetch")

# Tells NOAA who is asking, which is polite for automated requests.
USER_AGENT = "grand-banks-windows s3fetch (point forecasts from NOAA open data)"
PASS_SECONDS = 300  # how often the live loop looks for new runs
WORKERS = 4         # lead hours downloaded at once; each is a few small requests
TIMEOUT = 60        # seconds per request

# Backfill pacing. Old runs are deleted by cleanup soon after they're
# extracted; if the backfill downloads faster than that, it waits.
MAX_OLD_RUNS_ON_DISK = 8  # per model: about 1.2 GB for GFS
MIN_FREE_GB = 5.0         # and never below this much free space
WAIT_SECONDS = 30
RETRIES = 3  # attempts per run in the backfill before skipping it


class FetchError(Exception):
    """A download can't be trusted (wrong index, wrong bytes). The message says why."""


@dataclass(frozen=True)
class IndexEntry:
    """One line of a NOAA .idx file: where one GRIB message sits in the big file."""

    number: int         # message number, e.g. 588
    start: int          # first byte
    end: int | None     # first byte of the NEXT message; None = to the end of the file
    field: str          # variable and level, e.g. "UGRD:10 m above ground"


def parse_index(text: str, run_time: datetime) -> list[IndexEntry]:
    """Read an .idx file. Raises FetchError if it's for a different run.

    A line is "number:start byte:d=YYYYMMDDHH:VARIABLE:LEVEL:forecast:".
    A message ends where the next one starts; the last runs to the end.
    """
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.split(":")
        number, start, date = int(parts[0]), int(parts[1]), parts[2]
        if date != f"d={run_time:%Y%m%d%H}":
            raise FetchError(f"index line {number} is for {date}, not run {run_time:%Y%m%d%H}")
        rows.append((number, start, f"{parts[3]}:{parts[4]}"))
    return [
        IndexEntry(number=n, start=s, end=rows[i + 1][1] if i + 1 < len(rows) else None, field=f)
        for i, (n, s, f) in enumerate(rows)
    ]


def find_field(entries: list[IndexEntry], text: str) -> IndexEntry:
    """The one message whose field is exactly `text`. Raises FetchError otherwise."""
    hits = [e for e in entries if e.field == text]
    if len(hits) != 1:
        raise FetchError(f"{len(hits)} index lines are exactly {text!r}, expected 1")
    return hits[0]


def group_adjacent(entries: list[IndexEntry]) -> list[list[IndexEntry]]:
    """Split messages into runs of consecutive numbers, one download each.

    [588, 589, 728] -> [[588, 589], [728]]: u and v together, LAND alone.
    """
    groups: list[list[IndexEntry]] = []
    for e in sorted(entries, key=lambda e: e.number):
        if groups and e.number == groups[-1][-1].number + 1:
            groups[-1].append(e)
        else:
            groups.append([e])
    return groups


def split_messages(body: bytes, group: list[IndexEntry]) -> list[bytes]:
    """Cut one downloaded byte range back into its GRIB messages, checking each."""
    first = group[0].start
    pieces = []
    for e in group:
        piece = body[e.start - first: None if e.end is None else e.end - first]
        check_message(piece, e)
        pieces.append(piece)
    return pieces


def check_message(piece: bytes, e: IndexEntry) -> None:
    """Raise FetchError unless `piece` is exactly one whole GRIB message.

    GRIB2's first 16 bytes ("section 0") are "GRIB", 4 other bytes, then
    the message's total length as an 8-byte number. If that agrees with
    the bytes we have, and they end in "7777", nothing was cut short or
    run together.
    """
    if piece[:4] != b"GRIB" or piece[-4:] != b"7777":
        raise FetchError(f"message {e.number} ({e.field}) isn't one whole GRIB message")
    if int.from_bytes(piece[8:16], "big") != len(piece):
        raise FetchError(f"message {e.number} ({e.field}) is {len(piece)} bytes, GRIB says "
                         f"{int.from_bytes(piece[8:16], 'big')}")


def http_get(url: str, byte_range: tuple[int, int | None] | None = None) -> tuple[bytes, datetime | None] | None:
    """Download a URL, or only bytes start..end-1 of it. None if it doesn't exist (404).

    Returns (bytes, NOAA's upload time). Raises FetchError if a range
    request didn't come back as that range.
    """
    headers = {"User-Agent": USER_AGENT}
    if byte_range:
        start, end = byte_range
        # HTTP ranges include their last byte; ours is exclusive, hence -1.
        # "bytes=N-" with no end means "from N to the end of the file".
        headers["Range"] = f"bytes={start}-{'' if end is None else end - 1}"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=TIMEOUT) as r:
            body = r.read()
            status = r.status
            modified = r.headers.get("Last-Modified")
    except urllib.error.HTTPError as e:
        if e.code in (403, 404):  # S3 answers 403 for a missing key in some setups
            return None
        raise
    if byte_range:
        if status != 206:
            raise FetchError(f"{url}: asked for a byte range, got HTTP {status} (the whole file?)")
        if end is not None and len(body) != end - start:
            raise FetchError(f"{url}: asked for {end - start} bytes, got {len(body)}")
    return body, (parsedate_to_datetime(modified) if modified else None)


def staging_dir(model: ModelConfig, run_time: datetime) -> Path:
    """Where a run's files wait until the run is whole. Hidden from the scan."""
    return model.folder / ".staging" / f"{run_time:%Y%m%dT%HZ}"


def fetch_lead(model: ModelConfig, run_time: datetime, lead: int, wanted: list[Variable]) -> int | None:
    """Download `wanted` fields of one lead hour into staging. Returns bytes saved, None if not published."""
    url = model.s3_url.format(run=run_time, lead=lead)
    got = http_get(url + ".idx")
    if got is None:
        return None
    entries = parse_index(got[0].decode(), run_time)
    by_entry = {find_field(entries, v.index): v for v in wanted}

    stage = staging_dir(model, run_time)
    saved = 0
    for group in group_adjacent(list(by_entry)):
        got = http_get(url, (group[0].start, group[-1].end))
        if got is None:
            return None  # the index exists but the file doesn't (yet): try again later
        body, modified = got
        for e, piece in zip(group, split_messages(body, group)):
            name = file_name(model, by_entry[e], run_time, lead)
            # Write under a temporary name, then rename: a crash mid-write
            # never leaves a half file under the real name.
            tmp = stage / (name + ".part")
            tmp.write_bytes(piece)
            if modified:
                t = modified.timestamp()
                os.utime(tmp, (t, t))  # keep NOAA's upload time; see the module docstring
            os.replace(tmp, stage / name)
            saved += len(piece)
    return saved


def fetch_run(model: ModelConfig, run_time: datetime, now: datetime, recorded: frozenset[str]) -> str:
    """Bring one run as far as possible. Returns what happened, for the log.

    recorded: every file name already in run_files for this model.
    """
    expected = expected_files(model, run_time)
    in_folder = {n for n in expected if (model.folder / n).exists()}
    stage = staging_dir(model, run_time)
    staged = {p.name for p in stage.glob("*.grib2")} if stage.exists() else set()
    missing = expected - recorded - in_folder - staged
    if not missing and not staged:
        return "done"

    if missing:
        # Don't start a run NOAA is still writing: wait for its last hour.
        last = model.s3_url.format(run=run_time, lead=model.lead_hours[-1]) + ".idx"
        if http_get(last) is None:
            return "not published yet"

        stage.mkdir(parents=True, exist_ok=True)
        by_lead: dict[int, list[Variable]] = {}
        for v in model.variables:
            for lead in model.lead_hours:
                if file_name(model, v, run_time, lead) in missing:
                    by_lead.setdefault(lead, []).append(v)

        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            results = dict(zip(by_lead, pool.map(
                lambda lead: fetch_lead(model, run_time, lead, by_lead[lead]), by_lead)))
        not_there = sorted(lead for lead, saved in results.items() if saved is None)
        mb = sum(s for s in results.values() if s) / 1e6
        log.info("%s %s: downloaded %d hours, %.0f MB in %.0f s%s", model.name,
                 f"{run_time:%Y-%m-%d %HZ}", len(results) - len(not_there), mb,
                 time.monotonic() - started, f"; not on AWS: {not_there}" if not_there else "")

        staged = {p.name for p in stage.glob("*.grib2")}
        missing = expected - recorded - in_folder - staged
        # Something NOAA never published: once the run is past its
        # give-up time, move in what there is, so it's scored with gaps
        # (the run shows as incomplete) instead of waiting forever.
        if missing and now - run_time < model.give_up_after:
            return f"waiting for {len(missing)} files"

    for name in staged:
        os.replace(stage / name, model.folder / name)
    shutil.rmtree(stage, ignore_errors=True)  # the empty run folder, and any stray .part
    if missing:
        log.warning("%s %s: moved in with %d files missing (not on AWS)", model.name,
                    f"{run_time:%Y-%m-%d %HZ}", len(missing))
    return f"moved in {len(staged)} files"


def live_pass(conn: psycopg.Connection, models: list[ModelConfig], now: datetime) -> None:
    """Every run within each model's backfill window, newest first."""
    for model in models:
        recorded = recorded_names(conn, model.name)
        for run_time in reversed(expected_run_times(model, now - model.backfill, now)):
            try:
                result = fetch_run(model, run_time, now, recorded)
            except (FetchError, urllib.error.URLError, OSError) as e:
                # One bad run mustn't stop the others; it's retried next pass.
                log.warning("%s %s: %s", model.name, f"{run_time:%Y-%m-%d %HZ}", e)
                continue
            if result not in ("done", "not published yet"):
                log.info("%s %s: %s", model.name, f"{run_time:%Y-%m-%d %HZ}", result)


def backfill(conn: psycopg.Connection, models: list[ModelConfig], start: datetime) -> None:
    """Fetch every run from `start` up to the live window, oldest first, at a pace cleanup can follow."""
    now = datetime.now(timezone.utc)
    for model in models:
        runs = expected_run_times(model, start, now - model.backfill)
        log.info("%s: backfilling %d runs, %s to %s", model.name, len(runs),
                 f"{runs[0]:%Y-%m-%d %HZ}", f"{runs[-1]:%Y-%m-%d %HZ}")
        for i, run_time in enumerate(runs, 1):
            _wait_for_room(conn, model)
            label = f"{model.name} {run_time:%Y-%m-%d %HZ} ({i}/{len(runs)})"
            # A network blip over hundreds of runs is to be expected (the
            # first backfill stopped at run 37 on "connection reset by
            # peer", Dec 9). Try a run a few times; if it still fails,
            # skip it and carry on. Re-running the backfill later fetches
            # only what's missing, and staged files are reused.
            for attempt in range(1, RETRIES + 1):
                try:
                    result = fetch_run(model, run_time, datetime.now(timezone.utc),
                                       recorded_names(conn, model.name))
                    log.info("%s: %s", label, result)
                    break
                except (FetchError, urllib.error.URLError, OSError) as e:
                    log.warning("%s: attempt %d of %d failed: %s", label, attempt, RETRIES, e)
                    if attempt < RETRIES:
                        time.sleep(WAIT_SECONDS)
            else:
                log.warning("%s: skipped; re-run the backfill later to fetch it", label)


def _wait_for_room(conn: psycopg.Connection, model: ModelConfig) -> None:
    """Pause while old runs are piling up on disk faster than cleanup removes them."""
    while True:
        older_than = datetime.now(timezone.utc) - model.keep_raw
        piled = old_runs_on_disk(conn, model.name, older_than)
        free_gb = shutil.disk_usage(REPO_ROOT / "data").free / 1e9
        if piled < MAX_OLD_RUNS_ON_DISK and free_gb >= MIN_FREE_GB:
            return
        log.info("%s: waiting (%d old runs on disk, %.1f GB free)", model.name, piled, free_gb)
        time.sleep(WAIT_SECONDS)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch NOAA models from AWS by byte range.")
    parser.add_argument("--once", action="store_true", help="one pass, then exit")
    parser.add_argument("--backfill-from", help="one-off: fetch older runs from this UTC time, e.g. 2026-10-28T18")
    parser.add_argument("--model", action="append", help="only this model (repeatable); default: all S3 models")
    args = parser.parse_args()

    # Same log format as the other jobs: UTC times with a Z.
    logging.Formatter.converter = time.gmtime
    logging.basicConfig(level=logging.INFO, format="%(asctime)sZ %(levelname)s %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S")

    models = [m for m in load_models().values() if m.s3_url and (not args.model or m.name in args.model)]
    for m in models:
        m.folder.mkdir(parents=True, exist_ok=True)

    # If Postgres restarts, this job stops with an error and Compose starts
    # it again (restart: unless-stopped); staged files survive, so
    # nothing is downloaded twice.
    with connect() as conn:
        # Autocommit: this job only reads the database, and a long-open
        # transaction would keep seeing the database as it was when it began.
        conn.autocommit = True
        if args.backfill_from:
            start = datetime.strptime(args.backfill_from, "%Y-%m-%dT%H").replace(tzinfo=timezone.utc)
            backfill(conn, models, start)
            return
        while True:
            live_pass(conn, models, datetime.now(timezone.utc))
            if args.once:
                break
            time.sleep(PASS_SECONDS)


# Runs main() only when started as a program, not when imported.
if __name__ == "__main__":
    main()
