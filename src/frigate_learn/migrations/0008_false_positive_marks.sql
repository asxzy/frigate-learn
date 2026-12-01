-- 0008_false_positive_marks.sql
-- Operator false-positive verdicts recorded locally.
--
-- Frigate's own endpoint (`PUT /api/events/{id}/false_positive`) is a Frigate+
-- feature: on 2026-11-30 it answered `{"success": false, "message":
-- "PLUS_API_KEY environment variable is not set"}` for every body shape, so on
-- the free build there is no way to tell the collector an event was wrong.
--
-- That is not a cosmetic gap. The worst failure of that night was `cat: 0.988`
-- on camera2's empty food bowl, a stationary detection that ran 130s at a time,
-- and the crop that produced it is exactly the image the next run must see
-- labelled empty. With the Frigate+ endpoint closed the only other negative
-- sources were also closed: event frames never show an empty bowl (the camera's
-- detections fill the frame), and the live miner asks the reader whether *any*
-- object is present, which a bowl always satisfies.
--
-- Marking here is local and never calls Frigate. `collect` consults this table
-- and stores a marked event with `source="frigate_fp"`, which the dataset
-- builder emits as a train-only empty-label image. The verdict is kept with the
-- event's label so the gallery can still show what the detector called it.
CREATE TABLE IF NOT EXISTS false_positive_marks (
    event_id TEXT PRIMARY KEY,
    camera TEXT,
    label TEXT,
    notes TEXT,
    created_at TEXT NOT NULL
);
