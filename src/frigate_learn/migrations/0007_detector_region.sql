-- 0007_detector_region.sql
-- Record the coordinate space of every stored sample.
--
-- Until now the DB did not say how a stored image was cut, so downstream
-- consumers had to be told out of band (audit's `assume_crop`, the dataset
-- builder's mode). Training and inference therefore drifted apart silently: the
-- collector stored the snapshot crop (`calculate_region(300, 1.1)` + a clip),
-- while the detector is fed a square region of side `max(box_w, box_h) *
-- multiplier` (1.35 tracked / 2.0 motion, floor 320) whose out-of-frame
-- remainder Frigate fills BLACK. For a full-width box on a 640x360 camera that
-- is an 860x860 canvas that is 68.8% black -- an input the snapshot crop never
-- contained, which is how the deployed model learned to call black "cat".
--
-- `region_*` is the region the detector actually ran on, normalized xyxy against
-- the detect frame, taken verbatim from `data.region`. It is authoritative: the
-- region is sized from the tracker's velocity-extrapolated estimate box unioned
-- across its cluster, so it cannot be reconstructed from the detection box.
--
-- Existing rows keep NULL. That is deliberate: their images are snapshot-crop or
-- full-frame, and NULL is what keeps them out of a detector-domain build.

ALTER TABLE samples ADD COLUMN region_x1 FLOAT;
ALTER TABLE samples ADD COLUMN region_y1 FLOAT;
ALTER TABLE samples ADD COLUMN region_x2 FLOAT;
ALTER TABLE samples ADD COLUMN region_y2 FLOAT;
ALTER TABLE samples ADD COLUMN frame_width INTEGER;
ALTER TABLE samples ADD COLUMN frame_height INTEGER;
ALTER TABLE samples ADD COLUMN image_domain TEXT;
ALTER TABLE samples ADD COLUMN region_source TEXT;

CREATE INDEX IF NOT EXISTS ix_samples_image_domain ON samples (image_domain);
