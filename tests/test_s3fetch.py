"""Tests for ingest/s3fetch.py.

The index tests use real NOAA .idx files from the 2026-12-08 12Z run,
saved in tests/fixtures/ (small public text files, in git). The GRIB
splitting tests use the real GFS fields in data/explore/gfs/ (fetched
Dec 9; not in git, so they skip without them). No test downloads
anything.
"""

from datetime import datetime, timezone
from pathlib import Path

import pytest

from ingest.s3fetch import (
    FetchError,
    IndexEntry,
    check_message,
    find_field,
    group_adjacent,
    parse_index,
    split_messages,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
RUN = datetime(2026, 12, 8, 12, tzinfo=timezone.utc)
GFS_DIR = Path(__file__).resolve().parent.parent / "data" / "explore" / "gfs"
U, V = GFS_DIR / "gfs_UGRD_f006.grib2", GFS_DIR / "gfs_VGRD_f006.grib2"


def _index(name):
    return parse_index((FIXTURES / name).read_text(), RUN)


# --- reading the index -----------------------------------------------------

def test_index_has_every_message():
    entries = _index("gfs.t12z.pgrb2.0p25.f006.idx")
    assert len(entries) == 743
    assert entries[0].start == 0
    assert entries[-1].end is None  # the last message runs to the end of the file


def test_ten_metre_wind_moves_between_hours():
    # Why we never look fields up by number: 588/589 at hour 6,
    # 585/586 at hour 0.
    h6 = _index("gfs.t12z.pgrb2.0p25.f006.idx")
    h0 = _index("gfs.t12z.pgrb2.0p25.f000.idx")
    assert find_field(h6, "UGRD:10 m above ground").number == 588
    assert find_field(h0, "UGRD:10 m above ground").number == 585


def test_message_ends_where_the_next_starts():
    u = find_field(_index("gfs.t12z.pgrb2.0p25.f006.idx"), "UGRD:10 m above ground")
    assert (u.start, u.end) == (405962266, 406544479)  # 582,213 bytes: the file fetched Dec 9


def test_prefix_is_not_a_match():
    # "UGRD:10 m" is how both 10 m wind and the 10 mb pressure level
    # begin (message 151). Only the exact text may match.
    entries = _index("gfs.t12z.pgrb2.0p25.f006.idx")
    assert find_field(entries, "UGRD:10 mb").number == 151
    with pytest.raises(FetchError, match="0 index lines"):
        find_field(entries, "UGRD:10 m")


def test_wave_index_fields():
    entries = _index("gfswave.t12z.global.0p16.f006.grib2.idx")
    assert find_field(entries, "HTSGW:surface").number == 5
    assert find_field(entries, "PERPW:surface").number == 6


def test_index_for_another_run_is_refused():
    other = datetime(2026, 12, 8, 18, tzinfo=timezone.utc)
    with pytest.raises(FetchError, match="not run 2026120818"):
        parse_index((FIXTURES / "gfs.t12z.pgrb2.0p25.f006.idx").read_text(), other)


# --- grouping and splitting ------------------------------------------------

def test_neighbours_are_fetched_together():
    entries = _index("gfs.t12z.pgrb2.0p25.f006.idx")
    wanted = [find_field(entries, t) for t in ("LAND:surface", "VGRD:10 m above ground", "UGRD:10 m above ground")]
    groups = group_adjacent(wanted)
    assert [[e.number for e in g] for g in groups] == [[588, 589], [728]]


need_gfs_files = pytest.mark.skipif(not (U.exists() and V.exists()), reason="GFS samples not in data/explore/gfs/")


def _two_messages():
    """u and v as one download, with index entries pointing into it."""
    u, v = U.read_bytes(), V.read_bytes()
    base = 405962266  # where u starts in the real file
    group = [
        IndexEntry(588, base, base + len(u), "UGRD:10 m above ground"),
        IndexEntry(589, base + len(u), base + len(u) + len(v), "VGRD:10 m above ground"),
    ]
    return u, v, group


@need_gfs_files
def test_one_download_splits_back_into_both_fields():
    u, v, group = _two_messages()
    assert split_messages(u + v, group) == [u, v]


@need_gfs_files
def test_a_cut_short_download_is_refused():
    u, v, group = _two_messages()
    with pytest.raises(FetchError, match="message 589"):
        split_messages(u + v[:-100], group)


@need_gfs_files
def test_message_length_must_match_its_header():
    # Ends in 7777 and starts with GRIB, but two messages run together:
    # only the length in section 0 gives it away.
    u, v, _ = _two_messages()
    with pytest.raises(FetchError, match="GRIB says"):
        check_message(u + v, IndexEntry(588, 0, None, "UGRD:10 m above ground"))


def test_backfill_survives_a_network_blip(monkeypatch):
    # The Dec 9 failure: "connection reset by peer" mid-backfill stopped
    # everything. Now a failing run is retried, then skipped, and the
    # runs after it still happen.
    import urllib.error
    from types import SimpleNamespace
    from ingest import s3fetch

    calls = []

    def fake_fetch(model, run_time, now, recorded):
        calls.append(run_time)
        if run_time.hour == 0:
            raise urllib.error.URLError(ConnectionResetError(104, "Connection reset by peer"))
        return "moved in 363 files"

    monkeypatch.setattr(s3fetch, "fetch_run", fake_fetch)
    monkeypatch.setattr(s3fetch, "_wait_for_room", lambda conn, model: None)
    monkeypatch.setattr(s3fetch, "recorded_names", lambda conn, name: frozenset())
    monkeypatch.setattr(s3fetch, "WAIT_SECONDS", 0)
    model = SimpleNamespace(name="GFS", run_hours=(0, 6, 12, 18), backfill=s3fetch.timedelta(hours=20))
    monkeypatch.setattr(s3fetch, "expected_run_times",
                        lambda m, a, b: [datetime(2026, 11, 6, h, tzinfo=timezone.utc) for h in (0, 6)])
    s3fetch.backfill(None, [model], datetime(2026, 11, 6, tzinfo=timezone.utc))
    assert [c.hour for c in calls] == [0, 0, 0, 6]  # 3 tries at 00Z, then 06Z still fetched
