
-- Q1: Revenue by plan
SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue,
    AVG(r.amount_inr) AS avg_recharge_amount,
    COUNT(DISTINCT r.subscriber_id) AS unique_subscribers
FROM recharges r
INNER JOIN subscribers s
    ON r.subscriber_id = s.subscriber_id
INNER JOIN plans p
    ON s.plan_id = p.plan_id
WHERE LOWER(TRIM(r.status)) = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue DESC;

-- Q2: Subscribers who never successfully recharged
SELECT
    s.subscriber_id,
    s.tenure_months
FROM subscribers s
LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
    AND LOWER(TRIM(r.status)) = 'success'
WHERE r.recharge_id IS NULL;


-- Q3: Ranking subscribers within each city
WITH subscriber_totals AS (
    SELECT
        s.city,
        s.subscriber_id,
        SUM(r.amount_inr) AS total
    FROM subscribers s
    INNER JOIN recharges r
        ON s.subscriber_id = r.subscriber_id
    WHERE LOWER(TRIM(r.status)) = 'success'
    GROUP BY s.city, s.subscriber_id
)
SELECT
    city,
    subscriber_id,
    total,
    RANK() OVER (
        PARTITION BY city
        ORDER BY total DESC
    ) AS rnk,
    DENSE_RANK() OVER (
        PARTITION BY city
        ORDER BY total DESC
    ) AS dense_rnk,
    ROW_NUMBER() OVER (
        PARTITION BY city
        ORDER BY total DESC, subscriber_id
    ) AS row_num
FROM subscriber_totals
ORDER BY city, total DESC, subscriber_id;

-- Q4: Running total for subscriber TP00010
SELECT
    subscriber_id,
    recharge_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (
        ORDER BY recharge_date, recharge_id
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010'
    AND LOWER(TRIM(status)) = 'success'
ORDER BY recharge_date, recharge_id;

