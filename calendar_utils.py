"""
NYSE trading calendar.

v1 used `while weekday >= 5`, which treats market holidays (Thanksgiving,
Christmas, July 4th, Good Friday ...) as trading days. On those days the
"next trading day" target was wrong. This module fixes that.

Uses `pandas_market_calendars` when installed; otherwise a built-in NYSE
holiday calendar (good for 2018 onward).
"""

from __future__ import annotations

import datetime as dt
from functools import lru_cache

import pandas as pd
from pandas.tseries.holiday import (
    AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay,
    USMartinLutherKingJr, USMemorialDay, USPresidentsDay, USThanksgivingDay,
    nearest_workday, sunday_to_monday,
)
from pandas.tseries.offsets import CustomBusinessDay

# One-off NYSE closures (national days of mourning, etc.)
SPECIAL_CLOSURES = ["2018-12-05", "2025-01-09"]


class NYSEHolidayCalendar(AbstractHolidayCalendar):
    rules = [
        Holiday("NewYearsDay", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
        Holiday("IndependenceDay", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


@lru_cache(maxsize=1)
def _holidays() -> tuple:
    try:
        import pandas_market_calendars as mcal  # optional, most accurate
        nyse = mcal.get_calendar("NYSE")
        sched = nyse.schedule(start_date="2015-01-01", end_date="2030-12-31")
        all_bdays = pd.bdate_range("2015-01-01", "2030-12-31")
        hol = all_bdays.difference(sched.index.normalize())
        return tuple(hol)
    except Exception:
        hol = NYSEHolidayCalendar().holidays(start="2015-01-01", end="2030-12-31")
        return tuple(hol.append(pd.DatetimeIndex(SPECIAL_CLOSURES)))


def _bday() -> CustomBusinessDay:
    return CustomBusinessDay(holidays=list(_holidays()))


def is_trading_day(d) -> bool:
    ts = pd.Timestamp(d).normalize()
    return ts.weekday() < 5 and ts not in set(_holidays())


def next_trading_day(d) -> pd.Timestamp:
    """First NYSE session strictly after d."""
    return (pd.Timestamp(d).normalize() + _bday())


def prev_trading_day(d) -> pd.Timestamp:
    """Last NYSE session strictly before d."""
    return (pd.Timestamp(d).normalize() - _bday())


def close_timestamp_utc(d, hour_et: int = 16) -> pd.Timestamp:
    """Timestamp of the 4pm ET close on date d, in UTC (handles daylight saving)."""
    ts = pd.Timestamp(dt.datetime.combine(pd.Timestamp(d).date(), dt.time(hour_et)),
                      tz="America/New_York")
    return ts.tz_convert("UTC")
