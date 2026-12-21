-- Experiment readout inputs: one row per arm.
SELECT
    treatment,
    COUNT(*)              AS users,
    SUM(visit)            AS visits,
    SUM(conversion)       AS conversions,
    SUM(exposure)         AS exposed
FROM {source}
GROUP BY treatment
ORDER BY treatment;
