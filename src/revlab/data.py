"""
Data loading and the weekly panel used throughout the lab.

The unit of the panel is hotel x reserved room type x market segment x arrival week
(weeks start on Monday). Prices are average daily rates (ADR) of the bookings in a cell.

Two leave-one-out price instruments are attached to every cell:

- ``z_seg``  mean log ADR of bookings for the same hotel x room type x week made in
             *other* market segments;
- ``z_chan`` mean log ADR of bookings for the same hotel x room type x week made through
             *other* distribution channels (computed per booking, then averaged in the cell).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "hotel_bookings.csv"

HOTEL_LABELS = {"City Hotel": "Lisbon (City Hotel)", "Resort Hotel": "Algarve (Resort Hotel)"}
TAX_START = pd.Timestamp("2016-01-01")

MONTHS = {
    m: i + 1
    for i, m in enumerate(
        [
            "January", "February", "March", "April", "May", "June", "July",
            "August", "September", "October", "November", "December",
        ]
    )
}


def load_bookings(path: str | os.PathLike | None = None) -> pd.DataFrame:
    """Load the raw bookings CSV and add the derived columns used by the lab."""
    df = pd.read_csv(path or RAW_PATH)
    return prepare_bookings(df)


def load_from_snowflake(table: str | None = None) -> pd.DataFrame:
    """Load bookings from Snowflake when credentials are configured.

    Reads ``SNOWFLAKE_ACCOUNT``, ``SNOWFLAKE_USER``, ``SNOWFLAKE_PASSWORD``,
    ``SNOWFLAKE_WAREHOUSE``, ``SNOWFLAKE_DATABASE``, ``SNOWFLAKE_SCHEMA`` and
    ``SNOWFLAKE_TABLE`` from the environment. Never required: raises ``RuntimeError`` when
    the connector or the credentials are missing so callers can fall back to the CSV.
    """
    required = ["SNOWFLAKE_ACCOUNT", "SNOWFLAKE_USER", "SNOWFLAKE_PASSWORD"]
    missing = [k for k in required if not os.environ.get(k)]
    if missing:
        raise RuntimeError(f"Snowflake not configured (missing {', '.join(missing)})")
    try:
        import snowflake.connector  # type: ignore
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("snowflake-connector-python is not installed") from exc

    table = table or os.environ.get("SNOWFLAKE_TABLE", "HOTEL_BOOKINGS")
    conn = snowflake.connector.connect(
        account=os.environ["SNOWFLAKE_ACCOUNT"],
        user=os.environ["SNOWFLAKE_USER"],
        password=os.environ["SNOWFLAKE_PASSWORD"],
        warehouse=os.environ.get("SNOWFLAKE_WAREHOUSE"),
        database=os.environ.get("SNOWFLAKE_DATABASE"),
        schema=os.environ.get("SNOWFLAKE_SCHEMA"),
    )
    try:  # pragma: no cover - needs a live account
        cur = conn.cursor()
        cur.execute(f"SELECT * FROM {table}")
        df = cur.fetch_pandas_all()
    finally:  # pragma: no cover
        conn.close()
    df.columns = [c.lower() for c in df.columns]
    return prepare_bookings(df)


def load_data(prefer_snowflake: bool = False) -> pd.DataFrame:
    """Load from Snowflake if asked and configured, otherwise from the local CSV."""
    if prefer_snowflake or os.environ.get("REVLAB_USE_SNOWFLAKE") == "1":
        try:
            return load_from_snowflake()
        except RuntimeError as exc:
            print(f"[revlab] Snowflake unavailable ({exc}); using local CSV")
    return load_bookings()


def prepare_bookings(df: pd.DataFrame) -> pd.DataFrame:
    """Add arrival date, week, nights, booking date and clean obvious data errors."""
    df = df.copy()
    df["children"] = df["children"].fillna(0)
    df["country"] = df["country"].fillna("Unknown")
    month = df["arrival_date_month"].map(MONTHS)
    df["arrival_date"] = pd.to_datetime(
        dict(year=df["arrival_date_year"], month=month, day=df["arrival_date_day_of_month"])
    )
    df["arrival_month"] = month
    df["week_start"] = df["arrival_date"] - pd.to_timedelta(df["arrival_date"].dt.weekday, unit="D")
    df["nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    df["weekend_share"] = np.where(
        df["nights"] > 0, df["stays_in_weekend_nights"] / df["nights"].clip(lower=1), 0.0
    )
    df["booking_date"] = df["arrival_date"] - pd.to_timedelta(df["lead_time"], unit="D")
    df["guests"] = df["adults"] + df["children"] + df["babies"]
    df["has_agent"] = df["agent"].notna() & (df["agent"].astype(str) != "NULL")
    df["has_company"] = df["company"].notna() & (df["company"].astype(str) != "NULL")
    return df


def priced_stays(df: pd.DataFrame, adr_cap: float = 1000.0) -> pd.DataFrame:
    """Bookings with a positive price, at least one night and at least one guest."""
    mask = (df["adr"] > 0) & (df["adr"] < adr_cap) & (df["nights"] > 0) & (df["guests"] > 0)
    mask &= df["market_segment"] != "Undefined"
    out = df.loc[mask].copy()
    out["log_adr"] = np.log(out["adr"])
    return out


def _loo_mean(df: pd.DataFrame, group: list[str], exclude: str, value: str) -> pd.Series:
    """Per-row mean of ``value`` over rows in ``group`` that differ on ``exclude``."""
    g_sum = df.groupby(group)[value].transform("sum")
    g_cnt = df.groupby(group)[value].transform("count")
    e_sum = df.groupby(group + [exclude])[value].transform("sum")
    e_cnt = df.groupby(group + [exclude])[value].transform("count")
    denom = g_cnt - e_cnt
    return ((g_sum - e_sum) / denom.where(denom > 0)).astype(float)


def build_weekly_panel(
    df: pd.DataFrame,
    min_weeks: int = 30,
    keys: tuple[str, ...] = ("hotel", "reserved_room_type", "market_segment"),
) -> pd.DataFrame:
    """Aggregate bookings to entity (hotel x room x segment) x arrival week.

    Outcomes: ``bookings`` (count, all bookings incl. cancelled), ``room_nights``
    (booked), ``realized_room_nights`` (not cancelled). Regressors: ``log_price`` (mean
    log ADR), ``lead_time`` (mean), ``weekend_share`` (mean), ``cancel_rate``.
    Entities observed in fewer than ``min_weeks`` weeks are dropped.
    """
    s = priced_stays(df)
    cell = ["hotel", "reserved_room_type", "week_start"]
    s["z_seg_b"] = _loo_mean(s, cell, "market_segment", "log_adr")
    s["z_chan_b"] = _loo_mean(s, cell, "distribution_channel", "log_adr")
    s["realized_nights"] = s["nights"] * (1 - s["is_canceled"])

    keys = list(keys)
    agg = (
        s.groupby(keys + ["week_start"])
        .agg(
            bookings=("is_canceled", "size"),
            room_nights=("nights", "sum"),
            realized_room_nights=("realized_nights", "sum"),
            log_price=("log_adr", "mean"),
            adr=("adr", "mean"),
            lead_time=("lead_time", "mean"),
            weekend_share=("weekend_share", "mean"),
            cancel_rate=("is_canceled", "mean"),
            z_seg=("z_seg_b", "mean"),
            z_chan=("z_chan_b", "mean"),
        )
        .reset_index()
    )
    agg["entity"] = agg[keys].astype(str).agg("|".join, axis=1)
    n_weeks = agg.groupby("entity")["week_start"].transform("nunique")
    agg = agg.loc[n_weeks >= min_weeks].copy()

    weeks = np.sort(agg["week_start"].unique())
    agg["week"] = np.searchsorted(weeks, agg["week_start"].values)
    woy = agg["week_start"].dt.isocalendar().week.astype(int)
    agg["week_of_year"] = woy
    for k in (1, 2):
        agg[f"sin{k}"] = np.sin(2 * np.pi * k * woy / 52.18)
        agg[f"cos{k}"] = np.cos(2 * np.pi * k * woy / 52.18)
    agg["log_room_nights"] = np.log(agg["room_nights"])
    agg["log_bookings"] = np.log(agg["bookings"])
    agg["trend"] = agg["week"] / 52.0
    return agg.sort_values(["entity", "week_start"]).reset_index(drop=True)


def hotel_week_panel(df: pd.DataFrame) -> pd.DataFrame:
    """Hotel x arrival week panel for the difference-in-differences analysis."""
    d = df.loc[df["nights"] > 0].copy()
    d["log_adr"] = np.log(d["adr"].where(d["adr"] > 0))
    out = (
        d.groupby(["hotel", "week_start"])
        .agg(
            bookings=("is_canceled", "size"),
            adr=("adr", lambda x: x[x > 0].mean()),
            cancel_rate=("is_canceled", "mean"),
            lead_time=("lead_time", "mean"),
        )
        .reset_index()
    )
    out["log_bookings"] = np.log(out["bookings"])
    out["log_adr"] = np.log(out["adr"])
    out["treated"] = (out["hotel"] == "City Hotel").astype(int)
    # a week counts as post-tax when most of its days fall on/after the start date
    out["post"] = (out["week_start"] + pd.Timedelta(days=3) >= TAX_START).astype(int)
    return out


def full_weeks(df: pd.DataFrame) -> pd.Series:
    """Weeks fully covered by the data (drops partial first/last weeks)."""
    days = df.groupby("week_start")["arrival_date"].nunique()
    return days.index[days == 7]
