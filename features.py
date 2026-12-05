"""Shared subscriber feature engineering for Part B and the Retention Copilot.

The feature definitions and SQL calculations in this module must be used by
both the churn model training/scoring code and copilot.py.
"""

from __future__ import annotations

import sqlite3
from typing import Optional

import numpy as np
import pandas as pd

AS_OF_DATE = "2026-03-31"
WINDOW_START = "2025-10-01"

NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_feature_table(
    connection: sqlite3.Connection,
    subscriber_id: Optional[str] = None,
    include_target: bool = True,
) -> pd.DataFrame:
    """Build the same 16 model features for all subscribers or one subscriber.

    Recharge-derived features are calculated in SQL as of 2026-03-31:
      * n_success_6m: successful recharges from 2025-10-01 through 2026-03-31
      * n_failed_6m: failed recharges in the same six-month window
      * recency_days: days since the latest successful recharge on/before cutoff

    When include_target=True, also return the Part B churn target. This target
    uses next_cycle_recharge_inr only to construct y; it is never in FEATURES.
    """

    target_select = """
        , CASE
            WHEN s.next_cycle_recharge_inr IS NULL
              OR TRIM(CAST(s.next_cycle_recharge_inr AS TEXT)) = ''
            THEN 1
            ELSE 0
          END AS churned
    """ if include_target else ""

    where_clause = ""
    params: list[object] = [WINDOW_START, WINDOW_START, AS_OF_DATE, AS_OF_DATE]
    if subscriber_id is not None:
        where_clause = "WHERE s.subscriber_id = ?"
        params.append(str(subscriber_id))

    query = f"""
        WITH recharge_features AS (
            SELECT
                subscriber_id,
                COALESCE(
                    SUM(
                        CASE
                            WHEN LOWER(TRIM(status)) = 'success'
                             AND DATE(recharge_date) >= DATE(?)
                            THEN 1 ELSE 0
                        END
                    ),
                    0
                ) AS n_success_6m,
                COALESCE(
                    SUM(
                        CASE
                            WHEN LOWER(TRIM(status)) = 'failed'
                             AND DATE(recharge_date) >= DATE(?)
                            THEN 1 ELSE 0
                        END
                    ),
                    0
                ) AS n_failed_6m,
                MAX(
                    CASE
                        WHEN LOWER(TRIM(status)) = 'success'
                        THEN DATE(recharge_date)
                        ELSE NULL
                    END
                ) AS last_success_date
            FROM recharges
            WHERE DATE(recharge_date) <= DATE(?)
            GROUP BY subscriber_id
        )
        SELECT
            s.subscriber_id,
            s.tenure_months,
            s.age,
            s.add_on_count,
            s.monthly_recharge_inr,
            s.hours_watched_per_week,
            s.hd_hours_per_week,
            s.sports_hours_per_week,
            s.channels_watched,
            s.support_calls_90d,
            COALESCE(rf.n_success_6m, 0) AS n_success_6m,
            COALESCE(rf.n_failed_6m, 0) AS n_failed_6m,
            CASE
                WHEN rf.last_success_date IS NULL THEN NULL
                ELSE CAST(
                    JULIANDAY(?) - JULIANDAY(rf.last_success_date)
                    AS INTEGER
                )
            END AS recency_days,
            s.city,
            s.plan_id,
            s.payment_mode,
            s.auto_renew
            {target_select}
        FROM subscribers AS s
        LEFT JOIN recharge_features AS rf
            ON rf.subscriber_id = s.subscriber_id
        {where_clause}
        ORDER BY s.subscriber_id
    """

    frame = pd.read_sql_query(query, connection, params=params)

    if subscriber_id is not None and frame.empty:
        raise KeyError(f"Subscriber {subscriber_id!r} was not found in SQLite table 'subscribers'.")

    if frame.empty:
        raise ValueError("The SQLite subscribers table returned no rows.")

    # SQLite NULLs can arrive as Python None in object columns. Convert them
    # to np.nan before passing this frame to the fitted sklearn pipeline.
    frame = frame.replace({None: np.nan})

    frame["subscriber_id"] = frame["subscriber_id"].astype(str)

    for column in NUMERIC_FEATURES:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    for column in CATEGORICAL_FEATURES:
        frame[column] = frame[column].map(
            lambda value: np.nan if pd.isna(value) else str(value)
        )

    if include_target:
        frame["churned"] = pd.to_numeric(
            frame["churned"], errors="raise"
        ).astype(int)

    # Return a stable, explicit column order. This must match Part B exactly.
    columns = ["subscriber_id"] + FEATURE_COLUMNS
    if include_target:
        columns.append("churned")

    return frame[columns].copy()


def build_feature_row(
    connection: sqlite3.Connection,
    subscriber_id: str,
) -> pd.DataFrame:
    """Return one subscriber's ID and 16 model features, with no target."""

    return build_feature_table(
        connection,
        subscriber_id=str(subscriber_id),
        include_target=False,
    )


def read_subscriber_recharge_facts(
    connection: sqlite3.Connection,
    subscriber_id: str,
) -> dict[str, int]:
    """Read tenure and six-month failed-recharge count directly with SQL.

    The aggregate uses COALESCE(SUM(...), 0), so subscribers with no matching
    failed recharge rows receive an integer count of zero rather than NULL.
    """

    query = """
        SELECT
            s.tenure_months,
            COALESCE(
                SUM(
                    CASE
                        WHEN LOWER(TRIM(r.status)) = 'failed'
                         AND DATE(r.recharge_date) >= DATE(?)
                         AND DATE(r.recharge_date) <= DATE(?)
                        THEN 1 ELSE 0
                    END
                ),
                0
            ) AS n_failed_6m
        FROM subscribers AS s
        LEFT JOIN recharges AS r
            ON r.subscriber_id = s.subscriber_id
           AND DATE(r.recharge_date) <= DATE(?)
        WHERE s.subscriber_id = ?
        GROUP BY s.subscriber_id, s.tenure_months
    """

    row = pd.read_sql_query(
        query,
        connection,
        params=(WINDOW_START, AS_OF_DATE, AS_OF_DATE, str(subscriber_id)),
    )

    if row.empty:
        raise KeyError(f"Subscriber {subscriber_id!r} was not found in SQLite table 'subscribers'.")

    tenure_value = row.loc[0, "tenure_months"]
    failed_value = row.loc[0, "n_failed_6m"]

    if pd.isna(tenure_value):
        raise ValueError(f"tenure_months is missing for subscriber {subscriber_id!r}.")

    tenure_months = int(tenure_value)
    n_failed_6m = int(failed_value) if pd.notna(failed_value) else 0

    return {
        "tenure_months": tenure_months,
        "n_failed_6m": n_failed_6m,
    }
