"""Quality checks on buoy observations (Phase 2a, build step 4).

Gives every observation one of five verdicts, with the reason in words:

    missing    the source reported no value
    rejected   impossible or flagged bad: the source's flag says Error,
               Doubtful or Suppressed; outside the physical range; or the
               buoy wasn't where it should be (off station)
    suspect    possibly real, possibly not: the source says Suspect or
               Inconsistent, or one of our own checks fired (a stuck
               sensor, a one-report spike, the two anemometers
               disagreeing, the two wave heights out of proportion)
    ok         the source checked it and passed it, and so did we
    unchecked  the source did no quality check (no flag at all, e.g. all
               of SmartAtlantic), but it passed ours

Suspect values are KEPT and scored separately rather than thrown away:
storm peaks are exactly what trips checks like these, and dropping them
would hide how models do in storms.

This module only decides. It doesn't touch the database or the network,
so every rule can be tested with a handful of made-up rows; the rules'
numbers come from config/obs_map.yaml (qc:). ingest/observations.py
loads the rows and writes the verdicts back.

Why a separate pass instead of deciding when a value arrives: a spike or
a stuck sensor can only be seen with the reports on either side, which
may arrive later, and thresholds change. Re-running the pass over a time
window recomputes every verdict from the raw values, which never change.
"""

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta

from ingest.sitegrid import haversine_km
from ingest.wind import angle_between

# A neighbour further away in time than this isn't a neighbour: a spike
# needs reports on both sides, close in time.
NEIGHBOUR_WITHIN = timedelta(hours=2)


@dataclass(frozen=True)
class Row:
    """One stored observation, as the QC pass sees it."""

    obs_time: datetime
    variable: str
    value: float | None
    source_flag: int | None


Key = tuple[datetime, str]          # (obs_time, variable): one row of one site and source
Verdict = tuple[str, str | None]    # (qc_status, qc_reason)


def assess(rows: list[Row], site_lat: float, site_lon: float, rules: dict, source: str) -> dict[Key, Verdict]:
    """A verdict for every row: all rows of ONE site from ONE source.

    rules: the qc section of config/obs_map.yaml.
    source: which source the rows are from; the stuck-sensor rule depends
      on how finely it rounds (see flatline_hours in the config).
    """
    by_time: dict[datetime, dict[str, Row]] = defaultdict(dict)
    for r in rows:
        by_time[r.obs_time][r.variable] = r

    rejected: dict[Key, list[str]] = defaultdict(list)
    suspect: dict[Key, list[str]] = defaultdict(list)

    flags = rules["source_flags"]
    for r in rows:
        key = (r.obs_time, r.variable)
        if r.value is None:
            continue
        if r.source_flag in flags["rejected"]:
            rejected[key].append(f"source flag {r.source_flag}: {flags['rejected'][r.source_flag]}")
        elif r.source_flag in flags["suspect"]:
            suspect[key].append(f"source flag {r.source_flag}: {flags['suspect'][r.source_flag]}")
        low_high = rules["ranges"].get(r.variable)
        if low_high and not (low_high[0] <= r.value <= low_high[1]):
            rejected[key].append(f"outside {low_high[0]} to {low_high[1]}")

    for t, report in by_time.items():
        _off_station(t, report, site_lat, site_lon, rules["off_station_km"], rejected)
        _anemometers(t, report, rules["anemometers"], suspect)
        _wave_ratio(t, report, rules["hm0_over_h13"], suspect)

    series = _series(rows)
    for variable, hours in rules["flatline_hours"].get(source, {}).items():
        partner = rules["flatline_partner"].get(variable)
        partner_series = {r.obs_time: r.value for r in series.get(partner["partner"], [])} if partner else {}
        _flatline(series.get(variable, []), variable, hours, suspect, partner_series,
                  partner["moved_more_than"] if partner else None)
    for variable, jump in rules["spike"].items():
        _spikes(series.get(variable, []), variable, jump, suspect)

    verdicts = {}
    for r in rows:
        key = (r.obs_time, r.variable)
        if r.value is None or r.source_flag in flags["missing"]:
            verdicts[key] = ("missing", None)
        elif rejected[key]:
            verdicts[key] = ("rejected", "; ".join(rejected[key]))
        elif suspect[key]:
            verdicts[key] = ("suspect", "; ".join(suspect[key]))
        elif r.source_flag in flags["ok"]:
            verdicts[key] = ("ok", None)
        else:
            verdicts[key] = ("unchecked", None)
    return verdicts


def _series(rows: list[Row]) -> dict[str, list[Row]]:
    """Each variable's present values, oldest first."""
    out: dict[str, list[Row]] = defaultdict(list)
    for r in sorted(rows, key=lambda r: r.obs_time):
        if r.value is not None:
            out[r.variable].append(r)
    return out


def _off_station(t, report, site_lat, site_lon, limit_km, rejected) -> None:
    """A buoy further than limit_km from its station: reject the whole report.

    A buoy that breaks its mooring keeps reporting, but from somewhere
    else, so none of that report's numbers belong to the site.
    """
    lat, lon = report.get("buoy_latitude"), report.get("buoy_longitude")
    if not lat or not lon or lat.value is None or lon.value is None:
        return
    km = float(haversine_km(site_lat, site_lon, lat.value, lon.value))
    if km > limit_km:
        for variable in report:
            rejected[(t, variable)].append(f"buoy {km:.1f} km from its station (limit {limit_km})")


def _anemometers(t, report, rule, suspect) -> None:
    """Sensor 1 is suspect if the second anemometer clearly disagrees.

    Both sensors sit on the same mast, so a big difference means one is
    faulty or sheltered by the mast (which depends on wind direction).
    """
    s1, s2 = report.get("wind_speed"), report.get("wind_speed_2")
    if not (s1 and s2) or s1.value is None or s2.value is None:
        return
    diff = abs(s1.value - s2.value)
    if diff > rule["speed_diff_ms"] and diff > rule["speed_diff_fraction"] * max(s1.value, s2.value):
        suspect[(t, "wind_speed")].append(f"anemometers disagree: {s1.value:.1f} vs {s2.value:.1f} m/s")

    d1, d2 = report.get("wind_direction"), report.get("wind_direction_2")
    if not (d1 and d2) or d1.value is None or d2.value is None:
        return
    if min(s1.value, s2.value) >= rule["direction_min_speed_ms"]:
        gap = angle_between(d1.value, d2.value)  # handles 359 vs 1
        if gap > rule["direction_diff_deg"]:
            suspect[(t, "wind_direction")].append(f"wind vanes disagree by {gap:.0f} degrees")


def _wave_ratio(t, report, bounds, suspect) -> None:
    """Spectral Hm0 and counted H1/3 measure nearly the same thing.

    Hm0 is usually a few percent higher. Far outside that, one of the two
    is wrong, so the spectral value (the one we score) is suspect.
    """
    hm0, h13 = report.get("wave_height"), report.get("wave_height_zero_crossing")
    if not (hm0 and h13) or hm0.value is None or h13.value is None or h13.value <= 0:
        return
    ratio = hm0.value / h13.value
    if not bounds[0] <= ratio <= bounds[1]:
        suspect[(t, "wave_height")].append(
            f"spectral/counted wave height ratio {ratio:.2f} (expected {bounds[0]} to {bounds[1]})")


def _flatline(series: list[Row], variable: str, hours: float, suspect,
              partner: dict[datetime, float], moved_more_than: float | None) -> None:
    """A run of identical values lasting `hours` or more: maybe a stuck sensor.

    Real wind wobbles at the resolution these buoys report (0.1 km/h,
    0.1 m/s), so hours of exactly the same number can point to a sensor
    problem. But a steady wind can hold a whole-degree direction for hours
    too, so where the buoy has a second sensor on the same mast (partner:
    its values by time), the run only counts as stuck if the partner
    clearly moved meanwhile. Waves at 0.1 m can hold still for a few hours
    in steady seas, so their limit is longer (config/obs_map.yaml,
    measured on real data).
    """
    start = 0
    for i in range(1, len(series) + 1):
        if i < len(series) and series[i].value == series[start].value:
            continue
        run = series[start:i]
        span = run[-1].obs_time - run[0].obs_time
        if len(run) > 1 and span >= timedelta(hours=hours) and _partner_moved(run, partner, moved_more_than, variable):
            for r in run:
                suspect[(r.obs_time, variable)].append(
                    f"unchanged at {r.value:g} for {span.total_seconds() / 3600:.0f} h"
                    + (" while the other sensor moved" if partner else ""))
        start = i


def _partner_moved(run: list[Row], partner: dict[datetime, float], limit: float | None, variable: str) -> bool:
    """Did the second sensor move by more than `limit` during this run?

    True if there's no second sensor to ask (then time alone decides).
    """
    values = [partner[r.obs_time] for r in run if r.obs_time in partner]
    if limit is None or len(values) < 2:
        return True
    if "direction" in variable:
        # Spread of directions measured as angles from the first, so 359
        # and 1 count as 2 degrees apart, not 358.
        return max(angle_between(values[0], v) for v in values) > limit
    return max(values) - min(values) > limit


def _spikes(series: list[Row], variable: str, jump: float, suspect) -> None:
    """A value far from BOTH neighbours, in the same direction: a one-report spike.

    Real changes stay changed (a front passes and the wind stays up);
    a spike goes straight back.
    """
    for prev, r, nxt in zip(series, series[1:], series[2:]):
        if r.obs_time - prev.obs_time > NEIGHBOUR_WITHIN or nxt.obs_time - r.obs_time > NEIGHBOUR_WITHIN:
            continue
        up, down = r.value - prev.value, r.value - nxt.value
        if min(abs(up), abs(down)) > jump and (up > 0) == (down > 0):
            suspect[(r.obs_time, variable)].append(
                f"spike: {r.value:g} between {prev.value:g} and {nxt.value:g}")
