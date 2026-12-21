-- Daily pickups by group. CRZ = zones where >50% of 2025 pickups paid the CBD fee.
WITH crz AS (
    SELECT PULocationID AS zone
    FROM read_parquet('{trips}', union_by_name = true)
    WHERE tpep_pickup_datetime >= TIMESTAMP '2025-01-05' AND tpep_pickup_datetime < TIMESTAMP '2025-07-01'
    GROUP BY 1
    HAVING COUNT(*) >= 1000 AND AVG(CASE WHEN COALESCE(cbd_congestion_fee, 0) > 0 THEN 1 ELSE 0 END) > 0.5
),
trips AS (
    SELECT CAST(tpep_pickup_datetime AS DATE) AS day, PULocationID AS zone
    FROM read_parquet('{trips}', union_by_name = true)
    WHERE tpep_pickup_datetime >= TIMESTAMP '2023-01-01'
      AND tpep_pickup_datetime <  current_date        -- drop rows with impossible future timestamps
)
SELECT
    t.day,
    CASE WHEN t.zone IN (SELECT zone FROM crz) THEN 'crz'
         WHEN z.Borough = 'Manhattan'          THEN 'manhattan_other'
         ELSE 'outer' END                     AS grp,
    COUNT(*)                                   AS trips
FROM trips t LEFT JOIN read_csv_auto('{zones}') z ON t.zone = z.LocationID
GROUP BY ALL
ORDER BY t.day, grp;
