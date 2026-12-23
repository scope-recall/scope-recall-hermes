"""Calendar dates a source writes out, each read whole; no clocks, SQL or models.

A date is compared as one year, month and day and never searched for as a fragment, so "11月2日" does not hold
"1月2日", a record number ending in "12-05" is no date, and a date that names its own year stands for no other year.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from datetime import date, timedelta

from .language_resources import language_rules

_RULES = language_rules("query_time")
_MONTH_NAME = _RULES["_EN_MONTH"]
_MONTH_KEYS = _RULES["_EN_MONTHS"]

_WRITTEN = (
    # "2026-03-05", "2026/3/5", also inside a timestamp or a file name
    re.compile(r"(?<!\d)(?P<year>\d{4})(?P<sep>[-/])(?P<month>\d{1,2})(?P=sep)(?P<day>\d{1,2})(?!\d)"),
    # "2026年3月5日", "26年3月5号", "3月5日"
    re.compile(r"(?<!\d)(?:(?P<year>\d{4}|\d{2})\s*年\s*)?(?P<month>\d{1,2})\s*月\s*(?P<day>\d{1,2})\s*[日号號]"),
    # "March 5", "Mar. 5th, 2026"
    re.compile(
        rf"(?<![a-z]){_MONTH_NAME}\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?(?![\d:])(?:,?\s+(?P<year>\d{{4}})(?!\d))?", re.I
    ),
    # "5 March", "5th of March 2026"
    re.compile(
        rf"(?<![\d.])(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTH_NAME}(?![a-z])"
        r"(?:,?\s+(?P<year>\d{4})(?!\d))?",
        re.I,
    ),
    # "03-05", "03/05": two digits each and standing alone, unlike a version, a path or part of a longer number
    re.compile(r"(?<![0-9A-Za-z_.\-/])(?P<month>\d{2})[-/](?P<day>\d{2})(?![0-9A-Za-z_]|[-/.]\d)"),
)
#: What narrows a year to a part of it, so that the year is not the date itself: a month, a season, a quarter, a half,
#: its middle or its end.
_PART_OF_YEAR = (
    r"(?:的\s*)?(?:[\d一二三四五六七八九十]{1,3}\s*月|[上下]半年|第?[一二三四1-4]\s*季|q[1-4]|"
    r"[春夏秋冬底末尾终]|中(?!国))"
)

#: How far a date without a year may lie from the day it was said to be the nearest one of its month and day.
_NEARER_YEAR = timedelta(days=183)


def _dates(text: str) -> Iterator[tuple[int | None, int, int]]:
    """Every date written in ``text`` as its year, when it names one, its month and its day."""
    for pattern in _WRITTEN:
        for match in pattern.finditer(text):
            named = match.groupdict()
            month, year = named["month"], named.get("year")
            yield (
                None if year is None else int(year) + (2000 if len(year) == 2 else 0),
                int(month) if month.isdigit() else _MONTH_KEYS.index(month[:3].casefold()) + 1,
                int(named["day"]),
            )


def names_day(text: str, day: date, *, said_on: date | None) -> bool:
    """Whether ``text`` writes ``day``. A date without a year is taken in the year it was said in, at the turn of the
    year in the nearer one ("1月2日" said in December is the next January), or in one the text names elsewhere."""
    years = {year for year, month, number in _dates(text) if (month, number) == (day.month, day.day)}
    if day.year in years:
        return True
    if None not in years:
        return False
    if said_on is not None and (day.year == said_on.year or abs(day - said_on) <= _NEARER_YEAR):
        return True
    return re.search(rf"(?<!\d){day.year:04d}(?!\d)", text) is not None


def names_year(text: str, year: int) -> bool:
    """Whether ``text`` gives ``year`` itself, or its January, as a time and no later part of it: "2026年起", "since
    2026", but neither "2026年3月" nor "since 2026-03"."""
    return (
        re.search(
            rf"(?<!\d){year:04d}\s*年(?:\s*(?:0?1|一|元)\s*月(?!\s*\d)|(?!\s*{_PART_OF_YEAR}))"
            rf"|\b(?:in|since|from|during|before|after|until|by|year)\s+{year:04d}(?![\d\-/]|\s*q[1-4])",
            text,
            re.I,
        )
        is not None
    )
