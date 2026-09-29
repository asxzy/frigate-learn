-- 0006_drop_quality.sql
-- Human quality triage removed (the SAM + VLM audit is the sole curation
-- gate). The samples.quality verdict column (useful|bad|duplicate|ignore)
-- and every stored verdict value are dropped with it.

ALTER TABLE samples DROP COLUMN quality;