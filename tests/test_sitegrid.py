"""Tests for ingest/sitegrid.py.

Two kinds:
  - Tiny hand-made grids (a few points with made-up positions) for the
    logic: nearest point, masked points, tilt. Every answer can be
    worked out by hand.
  - Real HRDPS and RDWPS files from data/raw/ (2026-10-28 12Z, hour 24),
    whose answers were first found by hand in
    notebooks/02-wind-rotation-check.ipynb. data/ isn't in git, so these
    skip on a machine without downloads.
  - Real GFS and GFS-Wave fields (2026-12-08 12Z, hour 6) in
    data/explore/gfs/, fetched by byte range on Dec 9. Their answers were
    first found with grib_ls -l and a separate numpy check (research
    notes, section 13).
"""

import math
from pathlib import Path

import numpy as np
import pytest

from ingest.sitegrid import (
    Site,
    SiteGridError,
    _read_grid,
    haversine_km,
    load_sites,
    locate_sites,
    nearest_cell,
    reach_km,
    read_sea_mask,
    row_tilt,
)

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
HRDPS = RAW / "hrdps" / "20261028T12Z_MSC_HRDPS_UGRD_AGL-10m_RLatLon0.0225_PT024H.grib2"
RDWPS = RAW / "rdwps" / "20261028T12Z_MSC_RDWPS_HTSGW_Sfc_RLatLon0.0225_PT024H.grib2"

NICKERSON = Site("nickerson_bank", "Nickerson Bank", 46.44, -53.39, "forecast")
WSP = Site("wsp_grand_banks", "WSP Grand Banks", 47.24, -50.95, "forecast")
# Not one of our sites: chosen because its nearest wave point is land.
ST_JOHNS = Site("st_johns_harbour", "St. John's harbour", 47.565, -52.705, "test")

need_real_files = pytest.mark.skipif(
    not (HRDPS.exists() and RDWPS.exists()), reason="real GRIB files not in data/raw/"
)

GFS_DIR = RAW.parent / "explore" / "gfs"
GFS_U = GFS_DIR / "gfs_UGRD_f006.grib2"
GFS_LAND = GFS_DIR / "gfs_LAND_f006.grib2"
GFSWAVE_HS = GFS_DIR / "gfswave_HTSGW_f006.grib2"
# The real verification site: SmartAtlantic's buoy outside the harbour.
ST_JOHNS_BUOY = Site("st_johns_smartatlantic", "St. John's buoy", 47.56716, -52.630578, "verification")
BANQUEREAU = Site("banquereau_bank", "Banquereau Bank", 44.24, -57.103333, "verification")

need_gfs_files = pytest.mark.skipif(
    not all(p.exists() for p in (GFS_U, GFS_LAND, GFSWAVE_HS)), reason="GFS samples not in data/explore/gfs/"
)


# --- haversine_km -------------------------------------------------------

def test_one_degree_of_latitude():
    # The Earth's circumference / 360 = 2 * pi * 6371 / 360 = 111.195 km.
    assert haversine_km(46, -53, 47, -53) == pytest.approx(111.195, abs=0.001)


def test_one_degree_of_longitude_is_shorter_at_nickerson():
    # Lines of longitude close in toward the pole: at 46.44N a degree of
    # longitude is about 111.195 * cos(46.44) = 76.6 km.
    expected = 111.195 * math.cos(math.radians(46.44))
    assert haversine_km(46.44, -54, 46.44, -53) == pytest.approx(expected, abs=0.1)


# --- nearest_cell, on a tiny ordinary grid ------------------------------

def _tiny_grid():
    """3 x 3 points, 0.0225 degrees apart, rows along lines of latitude.

    Flat lists in file order (row by row, from the bottom-left), like
    a real file. The middle point is number 4, at 46.0225N 53.9775W.
          6 7 8
          3 4 5
          0 1 2
    """
    step = 0.0225
    lats = np.array([46.0 + j * step for j in range(3) for i in range(3)])
    lons = np.array([-54.0 + i * step for j in range(3) for i in range(3)])
    return lats, lons


def test_nearest_is_the_middle_point():
    lats, lons = _tiny_grid()
    k, dist, moved = nearest_cell(lats, lons, 46.0225, -53.9725, 3)  # just east of point 4
    assert k == 4
    assert dist < 1  # 0.005 degrees of longitude, about 0.4 km
    assert not moved


def test_masked_nearest_moves_to_next_closest():
    lats, lons = _tiny_grid()
    has_data = np.ones(9, dtype=bool)
    has_data[4] = False  # pretend the middle point is land
    # The site is just east of point 4, so point 5 (east) is the next
    # closest, ahead of point 3 (west).
    k, dist, moved = nearest_cell(lats, lons, 46.0225, -53.9725, 3, has_data)
    assert k == 5
    assert moved


def test_site_off_the_grid_is_refused():
    lats, lons = _tiny_grid()
    with pytest.raises(SiteGridError, match="outside this grid"):
        nearest_cell(lats, lons, 50.0, -54.0, 3)  # 440 km north


def test_no_data_nearby_is_refused():
    lats, lons = _tiny_grid()
    with pytest.raises(SiteGridError, match="limit"):
        nearest_cell(lats, lons, 46.0225, -53.9775, 3, np.zeros(9, dtype=bool))


def test_reach_is_half_the_cell_diagonal_plus_margin():
    # Tiny grid cell: 0.0225 deg of latitude (2.50 km) by 0.0225 deg of
    # longitude at 46N (1.74 km). Half the diagonal is 1.52 km; with the
    # 10% margin, 1.68 km.
    lats, lons = _tiny_grid()
    assert reach_km(lats, lons, 3, 4) == pytest.approx(1.675, abs=0.005)
    # An edge point measures towards the neighbour it has: same answer.
    assert reach_km(lats, lons, 3, 8) == pytest.approx(1.675, abs=0.005)


def test_site_just_past_the_reach_is_refused():
    # 0.0225 deg of longitude (1.74 km) east of the right-hand column:
    # further than any site inside this grid could be.
    lats, lons = _tiny_grid()
    with pytest.raises(SiteGridError, match="limit is 1.7 km"):
        nearest_cell(lats, lons, 46.0225, -53.955 + 0.0225, 3)


def _coarse_grid():
    """3 x 3 points 0.25 degrees apart near St. John's: GFS's spacing.

    The cell is 27.8 km (latitude) by 18.8 km (longitude) here, so a
    site can be up to 18.5 km from its nearest point.
    """
    step = 0.25
    lats = np.array([47.25 + j * step for j in range(3) for i in range(3)])
    lons = np.array([-53.0 + i * step for j in range(3) for i in range(3)])
    return lats, lons


def test_move_limit_grows_with_a_coarse_grid():
    # Middle point (47.5N, 52.75W) is land; the site is 0.05 deg east of
    # it, so the next sea point (east) is 0.2 deg = 15 km away. The fixed
    # 10 km would refuse it, though 15 km is an ordinary distance on this
    # grid; the move limit is the grid's reach (18.5 km) instead.
    lats, lons = _coarse_grid()
    has_data = np.ones(9, dtype=bool)
    has_data[4] = False
    k, dist, moved = nearest_cell(lats, lons, 47.5, -52.70, 3, has_data)
    assert (k, moved) == (5, True)
    assert dist == pytest.approx(15.0, abs=0.1)


# --- row_tilt -------------------------------------------------------------

def test_ordinary_grid_has_no_tilt():
    lats, lons = _tiny_grid()
    assert row_tilt(lats, lons, 3, 4) == pytest.approx(0, abs=1e-9)


def test_row_running_south_east():
    # One row of 3 points, each a step south and an equal distance east.
    # The east step is 0.01 / cos(lat) degrees of longitude, so that in
    # km it matches the 0.01 degree south step. Exactly 45 degrees south
    # of east: -45.
    c = math.cos(math.radians(46.44))
    lats = np.array([46.45, 46.44, 46.43])
    lons = np.array([-53.40 - 0.01 / c, -53.40, -53.40 + 0.01 / c])
    assert row_tilt(lats, lons, 3, 1) == pytest.approx(-45, abs=1e-6)


def test_edge_point_is_refused():
    lats, lons = _tiny_grid()
    with pytest.raises(SiteGridError, match="edge"):
        row_tilt(lats, lons, 3, 3)  # point 3 starts a row: nothing to its left


# --- load_sites -----------------------------------------------------------

def test_load_sites_reads_our_two_forecast_sites():
    sites = {s.id: s for s in load_sites()}
    assert sites["nickerson_bank"].lat == 46.44
    assert sites["nickerson_bank"].lon == -53.39  # west is negative
    assert sites["wsp_grand_banks"].role == "forecast"


# --- real files -----------------------------------------------------------
# module scope: read each 3.3-million-point grid once, not once per test.

@pytest.fixture(scope="module")
def hrdps_cells():
    return locate_sites(HRDPS, [NICKERSON, WSP])


@pytest.fixture(scope="module")
def rdwps_cells():
    return locate_sites(RDWPS, [NICKERSON, WSP, ST_JOHNS])


@need_real_files
def test_nickerson_on_hrdps(hrdps_cells):
    c = hrdps_cells["nickerson_bank"]
    assert (c.row, c.col) == (955, 2337)
    assert c.distance_km == pytest.approx(1.14, abs=0.01)
    # The tilt that made the rotation match ECCC's WDIR in the notebook.
    assert c.tilt_deg == pytest.approx(-45.9, abs=0.1)
    assert not c.moved


@need_real_files
def test_wsp_on_hrdps(hrdps_cells):
    c = hrdps_cells["wsp_grand_banks"]
    assert (c.row, c.col) == (1033, 2362)
    assert c.distance_km == pytest.approx(0.41, abs=0.01)
    assert c.tilt_deg == pytest.approx(-47.6, abs=0.1)


@need_real_files
def test_waves_use_a_different_cell(hrdps_cells, rdwps_cells):
    # Same site, different grid, different cell: the wave grid is
    # 4 points smaller each way.
    c = rdwps_cells["nickerson_bank"]
    assert (c.row, c.col) == (953, 2335)
    assert (c.row, c.col) != (hrdps_cells["nickerson_bank"].row, hrdps_cells["nickerson_bank"].col)
    assert not c.moved  # far offshore: the nearest point is sea


@need_real_files
def test_reusing_the_hrdps_cell_for_waves_would_be_8_km_off():
    # The bug separate lookups prevent: HRDPS's (955, 2337) read from
    # the wave grid lands 8 km from Nickerson Bank, with no error.
    grid = _read_grid(RDWPS)
    k = 955 * grid.ni + 2337
    assert haversine_km(46.44, -53.39, grid.lats[k], grid.lons[k]) == pytest.approx(8.06, abs=0.05)


@need_real_files
def test_st_johns_harbour_moves_to_sea(rdwps_cells):
    c = rdwps_cells["st_johns_harbour"]
    assert c.moved
    assert (c.row, c.col) == (1004, 2313)
    assert c.distance_km == pytest.approx(4.57, abs=0.01)


@need_real_files
def test_mid_atlantic_is_refused():
    # 40N 30W is far east of HRDPS's area, which stops at about 41W.
    with pytest.raises(SiteGridError, match="mid_atlantic on HRDPS"):
        locate_sites(HRDPS, [Site("mid_atlantic", "Mid-Atlantic", 40.0, -30.0, "test")])


# --- real GFS and GFS-Wave fields (Dec 8 12Z, hour 6) ---------------------

@need_gfs_files
def test_gfs_rows_run_north_to_south():
    # GFS stores 90N first (jScansPositively 0). Row 174 is 90 - 174 x 0.25
    # = 46.5N: the point found by grib_ls -l on Nov 10, 10.75 km away.
    c = locate_sites(GFS_U, [NICKERSON])["nickerson_bank"]
    assert (c.row, c.col) == (174, 1226)
    assert (c.lat, c.lon) == pytest.approx((46.5, 306.5))  # GFS longitudes are 0-360
    assert c.distance_km == pytest.approx(10.75, abs=0.01)
    assert c.tilt_deg == pytest.approx(0.0, abs=1e-6)  # a plain lat-lon grid has no tilt


@need_gfs_files
def test_gfs_land_field():
    sea = read_sea_mask(GFS_LAND)
    assert sea.size == 1440 * 721
    assert 0.2 < sea.mean() < 0.8  # plenty of both, so it isn't all one value


@need_gfs_files
def test_st_johns_wind_moves_off_land_with_the_mask():
    # Without the mask the nearest GFS point (47.5N, 52.75W) is used even
    # though it's land; LAND says so, and the site moves to the nearest
    # sea point (47.5N, 52.5W), 12.32 km away.
    plain = locate_sites(GFS_U, [ST_JOHNS_BUOY])["st_johns_smartatlantic"]
    assert plain.distance_km == pytest.approx(11.67, abs=0.01)
    assert not plain.moved
    masked = locate_sites(GFS_U, [ST_JOHNS_BUOY], sea=read_sea_mask(GFS_LAND))["st_johns_smartatlantic"]
    assert masked.moved
    assert (masked.lat, masked.lon) == pytest.approx((47.5, 307.5))
    assert masked.distance_km == pytest.approx(12.32, abs=0.01)


@need_gfs_files
def test_gfswave_global_grid_places_the_offshore_sites():
    cells = locate_sites(GFSWAVE_HS, [NICKERSON, WSP, BANQUEREAU])
    got = {k: round(c.distance_km, 2) for k, c in cells.items()}
    assert got == {"nickerson_bank": 7.96, "wsp_grand_banks": 8.99, "banquereau_bank": 9.59}
    assert not any(c.moved for c in cells.values())
