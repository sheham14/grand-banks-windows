-- When each file was recorded by OUR scan (Phase 2a, GFS backfill).
--
-- run_files.published_at is when the producer published the file, which
-- for a GFS run fetched weeks later is weeks ago. To know whether a run
-- is still receiving files right now, we need our own clock: the store
-- job waits until an incomplete run has been quiet for 30 minutes before
-- extracting it (see db.next_run_to_extract). Without that, a run whose
-- files were recorded over two scan passes could be extracted half-done,
-- then have its raw files deleted by cleanup before the rest arrived,
-- and never be extracted in full.
--
-- Rows recorded before this column existed get the time it was added:
-- far enough in the past by the time anything reads it.
--
-- Idempotent, so it can be run BY HAND on the existing database:
--   docker compose exec -T db sh -c 'psql -U $POSTGRES_USER -d $POSTGRES_DB' < db/init/005_recorded_at.sql

ALTER TABLE run_files
    ADD COLUMN IF NOT EXISTS recorded_at timestamptz NOT NULL DEFAULT now();
