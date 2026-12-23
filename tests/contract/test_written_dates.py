"""A claim's dates must be written in its source as whole calendar dates, not as pieces of other text."""

from datetime import date

import pytest
from scope_recall.core.written_dates import names_day, names_year
from test_claims import accept, app, capture, draft

SAID = date(2026, 6, 1)


@pytest.mark.parametrize(
    "text",
    [
        "2026-03-05 上线。",
        "上线时间 2026/3/5。",
        "见 release_2026-03-05.txt。",
        "Deployed at 2026-03-05T08:00:00Z.",
        "2026年3月5日上线。",
        "2026 年 3 月 5 号上线。",
        "26年3月5日上线。",
        "3月5日上线。",
        "上线日 03-05，之前先冻结。",
        "It goes live on March 5.",
        "It goes live on Mar. 5th, 2026.",
        "It goes live on the 5th of March.",
        "Live from 5 March 2026.",
    ],
)
def test_a_written_day_is_read_in_its_usual_forms(text):
    assert names_day(text, date(2026, 3, 5), said_on=SAID)


@pytest.mark.parametrize(
    "text",
    [
        # another year, named by the date itself
        "2025-03-05 上线。",
        "上线时间 2025/03/05。",
        "2025年3月5日上线。",
        "2025 年 3 月 5 日上线。",
        "25年3月5日上线。",
        "It went live on March 5, 2025.",
        "Live since 5 March 2025.",
        # another day that holds these digits
        "3月15日上线。",
        "It goes live on March 15.",
        # digits that are no date
        "工单 8803-05 已关闭。",
        "升级到 3.03-05 版。",
        "路径 a/03/05/b。",
    ],
)
def test_a_piece_of_other_text_is_no_date(text):
    assert not names_day(text, date(2026, 3, 5), said_on=SAID)


def test_a_number_of_years_is_no_year():
    assert not names_year("质保1年。", 1)
    assert not names_day("保修 1 年，3月5日起算。", date(1, 3, 5), said_on=SAID)


@pytest.mark.parametrize(
    ("said", "text", "day", "written"),
    [
        (date(2026, 12, 23), "仓库从1月2日开始停用。", date(2027, 1, 2), True),
        (date(2026, 12, 23), "Closed from Feb 3.", date(2027, 2, 3), True),
        (date(2027, 1, 4), "展板是12月30日印的。", date(2026, 12, 30), True),
        (date(2026, 12, 23), "3月5日签的合同。", date(2026, 3, 5), True),
        (date(2026, 12, 23), "仓库从1月2日开始停用。", date(2028, 1, 2), False),
        (date(2026, 3, 1), "3月5日上线。", date(2027, 3, 5), False),
        (date(2026, 12, 23), "2026年1月2日开始停用。", date(2027, 1, 2), False),
    ],
)
def test_a_day_without_a_year_may_lie_just_across_the_new_year(said, text, day, written):
    assert names_day(text, day, said_on=said) is written


def test_a_day_without_a_year_needs_a_year_from_its_source():
    assert not names_day("11月2日上线。", date(2026, 1, 2), said_on=SAID)
    assert names_day("3月5日上线。", date(2027, 3, 5), said_on=date(2027, 6, 1))
    assert not names_day("3月5日上线。", date(2027, 3, 5), said_on=SAID)
    assert names_day("2027 年的安排：3月5日上线。", date(2027, 3, 5), said_on=SAID)
    assert not names_day("3月5日上线。", date(2026, 3, 5), said_on=None)


@pytest.mark.parametrize(
    ("text", "named"),
    [
        ("2026年起用新报价单。", True),
        ("2026年1月起用新报价单。", True),
        ("2026年中国区改用新报价单。", True),
        ("We switched in 2026.", True),
        ("2026年3月5日起用新报价单。", False),
        ("2026年 11月起用新报价单。", False),
        ("2026年1月5日起用新报价单。", False),
        ("2026年下半年换报价单。", False),
        ("2026年底换报价单。", False),
        ("Live since 2026-03-05.", False),
        ("We switched in 2026 Q3.", False),
        ("编号 12026年", False),
    ],
)
def test_a_year_stands_for_its_first_day_only_when_no_part_of_it_is_named(text, named):
    assert names_year(text, 2026) is named


@pytest.mark.parametrize(
    ("text", "start", "state"),
    [
        ("TEST-柜台 营业时间 九点，2025年3月5日起执行。", "2025-03-05T00:00:00Z", "active"),
        ("TEST-柜台 营业时间 九点，2025年3月5日起执行。", "2026-03-05T00:00:00Z", "proposed"),
        ("TEST-柜台 营业时间 九点，2026年3月5日起执行。", "2026-01-01T00:00:00Z", "proposed"),
        ("TEST-柜台 营业时间 九点，11月2日起执行。", "2026-01-02T00:00:00Z", "proposed"),
        ("TEST-柜台 营业时间 九点，1月2日起执行。", "2027-01-02T00:00:00Z", "active"),
        ("TEST-柜台 营业时间 九点，1月2日起执行。", "2028-01-02T00:00:00Z", "proposed"),
    ],
)
def test_a_claim_with_a_start_its_source_does_not_write_stays_a_candidate(app, text, start, state):
    core, ctx = app
    source = capture(core, ctx, text)
    proposal = draft(source, "九点", subject="TEST-柜台", predicate="营业时间", valid_from=start)
    saved = accept(core, ctx, proposal).items[0]
    reason = core.claim_history(ctx, saved.ref)[-1].reason
    assert saved.state == state, reason
    if state == "proposed":
        assert reason == "time_not_grounded"


@pytest.mark.parametrize("field,stamp", [("valid_to", "9999-12-31T23:59:59Z"), ("valid_from", "0001-01-01T08:00:00Z")])
def test_the_ends_of_the_calendar_are_dates_like_any_other(app, field, stamp):
    core, ctx = app
    source = capture(core, ctx, "TEST-柜台 营业时间 九点。")
    proposal = draft(source, "九点", subject="TEST-柜台", predicate="营业时间", **{field: stamp})
    saved = accept(core, ctx, proposal).items[0]
    assert (saved.state, core.claim_history(ctx, saved.ref)[-1].reason) == ("proposed", "time_not_grounded")
