-- Forecast verification (Phase 2a, build step 5): scoring forecasts
-- against buoy observations. ingest/verify.py writes these; the API reads them.
--
-- Idempotent, so it can be run BY HAND on the existing database:
--   docker compose exec -T db sh -c 'psql -U $POSTGRES_USER -d $POSTGRES_DB' < db/init/007_verification.sql


-- 1. Observations placed on the hour a forecast is valid for.
--
-- A forecast value is for an exact hour (14:00Z). A buoy value is an
-- average over a window, reported at the window's END: 44139's 14:05
-- report averages wind over 13:55-14:05 and waves over 13:45-14:05. The
-- fair hour to compare it with is the window's MIDDLE: 14:00 for the
-- wind, 13:55 for the waves. So:
--
--   centre      = middle of the window, or the report time if the source
--                 doesn't document a window (SmartAtlantic)
--   valid_time  = centre rounded to the NEAREST hour (not truncated:
--                 truncating would put 13:55 on 13:00, an hour off)
--   kept only if the centre is within 10 minutes of that hour
--
-- So 13:55 -> 14:00 (5 min off, kept), SmartAtlantic 14:00:01 -> 14:00
-- (kept), its 14:30:01 rows -> 30 min off, left out: no forecast is
-- valid at half past.
--
-- 'UTC' as date_trunc's third argument makes the rounding happen on UTC
-- hours whatever the session's time zone. Newfoundland is UTC-3:30, so
-- in a session set to local time a plain date_trunc('hour') would land
-- every "hour" on :30 UTC.
--
-- If a source ever had two reports near the same hour, DISTINCT ON keeps
-- the one closest to it, so an hour never has two observations.
CREATE OR REPLACE VIEW obs_on_the_hour AS
SELECT DISTINCT ON (o.site_id, o.source, o.variable, h.valid_time)
    o.site_id,
    o.source,
    o.variable,
    h.valid_time,
    o.value,
    o.unit,
    o.qc_status,
    o.obs_time,
    c.centre
FROM observations o
CROSS JOIN LATERAL (
    SELECT CASE WHEN o.window_start IS NULL THEN o.obs_time
                ELSE o.window_start + (o.window_end - o.window_start) / 2 END AS centre
) c
CROSS JOIN LATERAL (
    SELECT date_trunc('hour', c.centre + interval '30 minutes', 'UTC') AS valid_time
) h
WHERE abs(extract(epoch FROM c.centre - h.valid_time)) <= 600
ORDER BY o.site_id, o.source, o.variable, h.valid_time, abs(extract(epoch FROM c.centre - h.valid_time));


-- 2. One row per nightly verification run.
--
-- Every night recomputes all scores from all history, so each snapshot
-- stands alone and old ones show how the scores settled as data built up.
CREATE TABLE IF NOT EXISTS verification_snapshots (
    id           bigserial   PRIMARY KEY,
    computed_at  timestamptz NOT NULL DEFAULT now(),
    -- Only forecasts valid BEFORE this were scored. It sits 48 h before
    -- computed_at: buoy values can still be revised (re-fetched, QC re-run)
    -- for about that long, and a score shouldn't move after it's stored.
    cutoff       timestamptz NOT NULL,
    -- A fingerprint of the config files the scores came from
    -- (verification.yaml, obs_map.yaml, sites.yaml): if two snapshots
    -- differ in it, a rule changed between them, not just the data.
    config_hash  text        NOT NULL,
    qc_counted   text[]      NOT NULL,  -- which QC verdicts counted, e.g. {ok,unchecked}
    -- Site/model pairs deliberately not scored, each with its reason.
    not_scored   jsonb       NOT NULL,
    -- The limits every reader of these scores must see.
    caveats      jsonb       NOT NULL
);


-- 3. The scores: one row per
--    period x sample x site x model x variable x adjustment x subset x lead bucket.
--
-- errors are forecast MINUS observation, in the stored unit:
--   bias       mean error: + means the model forecasts too high
--   mae        mean absolute error: the typical miss
--   rmse       root mean square error: like mae, but big misses count more
--   median_ae  median absolute error: the middle miss, unmoved by a few big ones
-- Directions use the shortest way round (355 vs 5 is 10 degrees off).
--
-- Every row says how much data is behind it (n_*, first/last valid),
-- because six weeks of hourly pairs is far fewer independent weather
-- events than n_pairs suggests: errors last for hours, and each hour is
-- forecast by several runs.
CREATE TABLE IF NOT EXISTS verification_scores (
    snapshot_id    bigint      NOT NULL REFERENCES verification_snapshots (id) ON DELETE CASCADE,
    period         text        NOT NULL,  -- since_start, or e.g. last_14_days
    sample         text        NOT NULL CHECK (sample IN ('all', 'common')),
    -- 'all': every pair this model has. 'common': only the (run time,
    -- lead) pairs that BOTH compared models have, so their scores are
    -- comparable. compared_with names the other model.
    compared_with  text,
    site_id        text        NOT NULL,
    model          text        NOT NULL,
    variable       text        NOT NULL,  -- the forecast variable
    obs_variable   text        NOT NULL,  -- what it was scored against
    -- 'raw': the buoy value as measured. 'neutral_10m': buoy wind scaled
    -- from the anemometer height to the models' 10 m (an estimate).
    adjustment     text        NOT NULL,
    -- 'all', or one slice of the pairs, e.g. 'stability:unstable', 'obs_speed:5-10'
    subset         text        NOT NULL,
    lead_bucket    text        NOT NULL,  -- 'analysis' (lead 0) or e.g. '1-24'
    unit           text        NOT NULL,
    n_pairs        integer     NOT NULL,
    n_hours        integer     NOT NULL,  -- distinct valid hours
    n_runs         integer     NOT NULL,
    n_days         integer     NOT NULL,  -- distinct UTC days of valid times
    first_valid    timestamptz,
    last_valid     timestamptz,
    -- Pairs where the buoy had a report but QC didn't count it
    -- (suspect, rejected or missing).
    n_excluded_qc  integer     NOT NULL,
    bias           double precision,
    mae            double precision,
    rmse           double precision,
    median_ae      double precision,
    -- Peak period only: the share of pairs within 15% of the buoy, and
    -- how many missed by more than 4 s (usually the model picking the
    -- other wave system: swell vs wind sea).
    within_fraction  double precision,
    n_flips          integer,
    -- Persistence: the "no-skill" forecast that conditions stay as the
    -- buoy measured them at the run's start time. Scored on the same
    -- pairs where that start value exists (n_persistence of them).
    persistence_mae   double precision,
    persistence_rmse  double precision,
    n_persistence     integer
);

CREATE INDEX IF NOT EXISTS verification_scores_snapshot ON verification_scores (snapshot_id);
