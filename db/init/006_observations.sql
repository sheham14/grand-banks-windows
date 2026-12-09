-- Buoy observations, one row per number (Phase 2a, build step 4).
--
-- The same "long" shape as point_forecasts, with the same variable names
-- and units, so step 5 can line the two up:
--   banquereau_bank | eccc_swob | 2026-12-09 14:05Z | wind_speed  | 10.0 | m/s | ...
--   banquereau_bank | eccc_swob | 2026-12-09 14:05Z | wave_height |  3.8 | m   | ...
--
-- Two kinds of column, written by two different steps:
--   - What the source said: value, unit, window, height, source_flag.
--     Written by ingest/observations.py. If a source re-sends a value or
--     flag that changed, the row is updated and updated_at set.
--   - Our verdict: qc_status and qc_reason. Written by the QC pass
--     (ingest/obsqc.py), which can be re-run over any time window, e.g.
--     after a threshold changes or the neighbouring hours arrive.
--
-- Nothing is deleted for being bad: a rejected value keeps its row and
-- its reason. A value the source reported as missing gets a row too,
-- with value NULL, so we can count how often a buoy reports.
--
-- Idempotent, so it can be run BY HAND on the existing database:
--   docker compose exec -T db sh -c 'psql -U $POSTGRES_USER -d $POSTGRES_DB' < db/init/006_observations.sql

CREATE TABLE IF NOT EXISTS observations (
    site_id       text             NOT NULL,  -- from config/sites.yaml
    source        text             NOT NULL,  -- eccc_swob, smartatlantic_erddap, ndbc_realtime2
    obs_time      timestamptz      NOT NULL,  -- the report's time, exactly as the source gives it
    variable      text             NOT NULL,  -- our name, e.g. wind_speed (same as point_forecasts)
    value         double precision,           -- NULL = the source reported it missing
    unit          text             NOT NULL,  -- every stored value carries its unit
    -- The period the value is averaged over, when the source documents it
    -- (SWOB from a WM500 buoy: wind 10 min :55-:05, waves 20 min :45-:05).
    -- NULL = not documented. Step 5 matches forecasts on its centre.
    window_start  timestamptz,
    window_end    timestamptz,
    height_m      double precision,           -- sensor height above the sea (wind); NULL = unknown or not applicable
    source_flag   integer,                    -- the source's own quality flag (SWOB qa_summary); NULL = none given
    qc_status     text             NOT NULL DEFAULT 'unchecked'
                  CHECK (qc_status IN ('ok', 'suspect', 'rejected', 'unchecked', 'missing')),
    qc_reason     text,                       -- why suspect or rejected, in words
    source_ref    text             NOT NULL,  -- the file or query it came from, to trace any row back
    ingested_at   timestamptz      NOT NULL DEFAULT now(),
    updated_at    timestamptz,                -- set when the source later changed the value or flag
    UNIQUE (site_id, source, obs_time, variable)
);

-- Step 5 reads one site's rows over a time range.
CREATE INDEX IF NOT EXISTS observations_site_time ON observations (site_id, obs_time);
