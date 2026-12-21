-- Pickup zones whose 2025 trips mostly carry the congestion relief zone (CBD) fee.
WITH trips AS (
    SELECT PULocationID AS zone, COALESCE(cbd_congestion_fee, 0) AS fee
    FROM read_parquet('{trips}', union_by_name = true)
    WHERE tpep_pickup_datetime >= TIMESTAMP '2025-01-05'
      AND tpep_pickup_datetime <  TIMESTAMP '2025-07-01'
)
SELECT t.zone, z.Borough AS borough, z.Zone AS zone_name,
       COUNT(*) AS trips, AVG(CASE WHEN fee > 0 THEN 1 ELSE 0 END) AS share_with_fee
FROM trips t JOIN read_csv_auto('{zones}') z ON t.zone = z.LocationID
GROUP BY ALL
HAVING COUNT(*) >= 1000
ORDER BY share_with_fee DESC;
