"""What the worker does with a model answer whose reference or subject names nothing."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import replace

import pytest
from scope_recall.contracts import TrustedSourcePrincipal
from scope_recall.core.evidence_quote import QuoteAnchors
from scope_recall.core.worker_consolidation import _MiscopiedReferences, _refused_subject, build_consolidation_model
from v11_support import stance_reply

from tests.contract.test_claims import app as app
from tests.contract.test_claims import capture
from tests.contract.test_worker import _mark_embed_done, work_rows, worker_app

__all__ = ["worker_app"]


def _owner(ctx):
    return replace(
        ctx, source_principal=TrustedSourcePrincipal("human", "verified", principal_ref="principal:TEST-owner")
    )


def _claim(span_ref, quote, **changes):
    claim = dict(
        kind="fact",
        subject="",
        predicate="",
        value_text="",
        conditions=[],
        statement_kind="assertion",
        valid_from=None,
        valid_to=None,
        evidence_spans=[dict(source_ref=span_ref, source_revision=1, quote=quote)],
    )
    claim.update(changes)
    return claim


class Port:
    """A scripted model: ``extract(given, attempt)`` answers extraction, and every judgement supports the claim."""

    def __init__(self, extract, **verdict):
        self.extract, self.verdict = extract, verdict
        self.requests, self.judged = [], []

    def propose(self, messages, *, remaining_seconds=30.0):
        if (stance := stance_reply(messages, None)) is not None:
            return stance
        body = json.loads(messages[-1]["content"])
        if "proposal" in body:
            self.judged.append(body["proposal"])
            return json.dumps(
                dict(
                    dict(
                        support="supported",
                        action="new",
                        target_ref=None,
                        target_revision=None,
                        attribution="author",
                        polarity="affirmative",
                        scope="durable",
                        act="assertion",
                        timing="now",
                        conditions=[],
                    ),
                    **self.verdict,
                )
            )
        self.requests.append(messages[0]["content"])
        return json.dumps(self.extract(body["sources"], len(self.requests)), ensure_ascii=False)


def _drain(core, ctx, clock, port, passes=1, hour=12):
    _mark_embed_done(core)
    for minute in range(1, passes + 1):
        clock.advance(seconds=120.0, iso=f"2026-09-06T{hour}:{minute * 3:02d}:30Z")
        core.drain_worker(ctx, consolidation=build_consolidation_model(port), max_items=8, remaining_seconds=30.0)


def _stored(core):
    with sqlite3.connect(core.storage.path) as db:
        rows = db.execute("SELECT payload_json,state FROM claim_versions ORDER BY rowid").fetchall()
    return [(json.loads(payload), state) for payload, state in rows]


def _spliced(one: str, other: str) -> str:
    """The head of one identifier run on into the tail of another, as a model copies two similar ones."""
    return one[: len(one) // 2] + other[len(other) // 2 :]


FACTS = (
    ("展厅地毯每平方米 80 元。", "展厅地毯", "单价", "每平方米 80 元"),
    ("The booth opens at 9:30.", "The booth", "opens", "at 9:30"),
    ("受付カウンターは白木で作る。", "受付カウンター", "素材", "白木"),
)


@pytest.mark.parametrize("facts", [FACTS[:2], FACTS[1:], (FACTS[2], FACTS[0])])
@pytest.mark.parametrize("slip", ["spliced", "cut", "lengthened", "swapped", "with_revision", "unlabelled"])
def test_a_miscopied_identifier_does_not_lose_what_was_quoted_with_it(worker_app, facts, slip):
    core, ctx, clock = worker_app
    ctx = _owner(ctx)
    saved = {
        text: capture(core, ctx, text, key=f"TEST-slip/{n}", when=f"2026-09-01T12:0{n}:00Z")
        for n, (text, *_rest) in enumerate(facts)
    }

    def extract(given, _attempt):
        refs = [source["source_ref"] for source in given]
        claims = []
        for source in given:
            ref = source["source_ref"]
            other = next((r for r in refs if r != ref), ref[::-1])
            wrong = {
                "spliced": _spliced(ref, other),
                "cut": ref[:-3],
                "lengthened": ref + "0f",
                "swapped": ref[:20] + ref[21] + ref[20] + ref[22:] if ref[20] != ref[21] else ref[:-1] + "zz",
                "with_revision": _spliced(ref, other) + "@1",
                "unlabelled": _spliced(ref, other).rpartition("-")[2],
            }[slip]
            _text, subject, predicate, value = next(fact for fact in facts if fact[0] == source["content"])
            claims.append(_claim(wrong, source["content"], subject=subject, predicate=predicate, value_text=value))
        return dict(claim_proposals=claims)

    port = Port(extract)
    _drain(core, ctx, clock, port)
    stored = {payload["subject"]: (payload, state) for payload, state in _stored(core)}
    assert set(stored) == {subject for _text, subject, *_rest in facts}
    for text, subject, *_rest in facts:
        payload, state = stored[subject]
        assert state == "active"
        # Each fact cites the message that says it, never the neighbour whose identifier was mixed in.
        assert [span["source_ref"] for span in payload["evidence_spans"]] == [saved[text].ref]


def test_a_reference_to_a_stored_source_the_model_was_not_given_is_still_refused(worker_app):
    """The same words stand in a given message, so only the identifier tells that something else was cited."""
    core, ctx, clock = worker_app
    ctx = _owner(ctx)
    text = "展厅地毯每平方米 80 元。"
    capture(core, ctx, text, key="TEST-slip/given")
    elsewhere = capture(core, ctx, text, key="TEST-slip/elsewhere", origin="assistant_visible")

    def extract(_given, _attempt):
        return dict(
            claim_proposals=[
                _claim(elsewhere.ref, text, subject="展厅地毯", predicate="单价", value_text="每平方米 80 元")
            ]
        )

    port = Port(extract)
    _drain(core, ctx, clock, port, passes=3)
    assert _stored(core) == []
    assert not port.judged


def test_words_no_given_message_holds_get_one_fresh_answer_and_then_a_visible_failure(worker_app):
    core, ctx, clock = worker_app
    ctx = _owner(ctx)
    source = capture(core, ctx, "展厅地毯每平方米 80 元。", key="TEST-slip/lost")

    def extract(given, _attempt):
        wrong = given[0]["source_ref"][:-4] + "beef"
        return dict(
            claim_proposals=[
                _claim(wrong, "展厅窗帘每米 60 元。", subject="展厅窗帘", predicate="单价", value_text="60 元")
            ]
        )

    port = Port(extract)
    _drain(core, ctx, clock, port, passes=4)
    assert _stored(core) == []
    assert len(port.requests) == 2
    assert "claim_proposals[0].evidence_spans[0].source_ref" in port.requests[1]
    row = next(row for row in work_rows(core) if row[1] == source.ref and row[0] == "consolidate")
    assert row[3] == "failed"


def test_the_same_words_in_two_messages_are_asked_again_instead_of_guessed(worker_app):
    core, ctx, clock = worker_app
    ctx = _owner(ctx)
    text = "展厅地毯每平方米 80 元。"
    for n in range(2):
        capture(core, ctx, text, key=f"TEST-slip/twice-{n}", when=f"2026-09-01T12:0{n}:00Z")

    def extract(given, attempt):
        ref = given[0]["source_ref"]
        if len(given) > 1 and attempt == 1:
            ref = _spliced(ref, given[1]["source_ref"])
        return dict(
            claim_proposals=[_claim(ref, text, subject="展厅地毯", predicate="单价", value_text="每平方米 80 元")]
        )

    port = Port(extract)
    _drain(core, ctx, clock, port, passes=2)
    assert "source_ref" in port.requests[1]
    assert {state for _payload, state in _stored(core)} == {"active"}


def test_a_made_up_identifier_is_never_read_as_a_slip(worker_app):
    """Words that match a given message do not turn an identifier copied from nothing into evidence."""
    core, ctx, clock = worker_app
    ctx = _owner(ctx)
    text = "展厅地毯每平方米 80 元。"
    capture(core, ctx, text, key="TEST-slip/made-up")

    def extract(given, attempt):
        ref = "source-1" if attempt == 1 else given[0]["source_ref"]
        return dict(
            claim_proposals=[_claim(ref, text, subject="展厅地毯", predicate="单价", value_text="每平方米 80 元")]
        )

    port = Port(extract)
    _drain(core, ctx, clock, port)
    assert _stored(core) == [] and not port.judged
    _drain(core, ctx, clock, port, passes=2)
    assert len(port.requests) == 2
    assert [state for _payload, state in _stored(core)] == ["active"]


#: Identifiers as long and as unalike as stored ones, and one spliced from the first two.
_IDS = tuple("event-" + hashlib.sha256(str(n).encode()).hexdigest() for n in range(3))
_SLIP = _IDS[0][:38] + _IDS[1][38:]
_ELSEWHERE = _IDS[2]


@pytest.mark.parametrize("made_up", [False, True])
def test_a_slip_beside_a_kept_item_is_asked_again_once(worker_app, made_up):
    core, ctx, clock = worker_app
    ctx = _owner(ctx)
    for n, text in enumerate(("展厅地毯每平方米 80 元。", "展厅地毯每平方米 80 元。展厅主色是蓝色。")):
        capture(core, ctx, text, key=f"TEST-slip/beside-{n}", when=f"2026-09-01T12:0{n}:00Z")

    def extract(given, attempt):
        ref = given[0]["source_ref"]
        if attempt == 1:
            ref = "source-1" if made_up else ref[:-6]
        rug = _claim(ref, "展厅地毯每平方米 80 元。", subject="展厅地毯", predicate="单价", value_text="每平方米 80 元")
        colours = [
            _claim(source["source_ref"], "展厅主色是蓝色。", subject="展厅主色", predicate="颜色", value_text="蓝色")
            for source in given
            if "蓝色" in source["content"]
        ]
        return dict(claim_proposals=[*colours, rug])

    port = Port(extract)
    _drain(core, ctx, clock, port, passes=4)
    expected = {"展厅主色"} if made_up else {"展厅主色", "展厅地毯"}
    assert {payload["subject"] for payload, state in _stored(core) if state == "active"} == expected
    repairs = [request for request in port.requests if "validation_error" in request]
    assert len(repairs) == (0 if made_up else 1)
    assert {row[3] for row in work_rows(core) if row[0] == "consolidate"} == {"done"}


class _Given:
    def __init__(self, ref, content, revision=1):
        self.ref, self.revision, self.event = ref, revision, {"content": content, "origin": "human_direct"}


def _restored(value, *contents, stored=()):
    sources = [_Given(_IDS[n], content) for n, content in enumerate(contents)]
    slips = _MiscopiedReferences(sources, lambda ref: ref in stored)
    slips.restore(value)
    return value, slips.unresolved


def test_every_kind_of_reference_is_read_by_the_words_beside_it():
    value, unresolved = _restored(
        dict(
            claim_proposals=[
                dict(
                    evidence_spans=[dict(source_ref=_SLIP, source_revision=1, quote="下周升级数据库")],
                    intention=dict(state_evidence_refs=[f"{_SLIP}@1"]),
                )
            ],
            resume_proposals=[
                dict(
                    goal=dict(text="整理报价单", evidence_refs=[f"{_SLIP}@1", f"{_IDS[1]}@1"]),
                    open_items=[dict(text="下周升级数据库", evidence_refs=[f"{_SLIP}@1"]), "loose text"],
                )
            ],
            reference_proposals=[dict(mention="那台机器", evidence_refs=[f"{_SLIP}@1"])],
        ),
        "下周升级数据库。",
        "整理报价单，先看那台机器。",
    )
    assert not unresolved
    claim, resume = value["claim_proposals"][0], value["resume_proposals"][0]
    assert claim["evidence_spans"][0]["source_ref"] == _IDS[0]
    assert claim["intention"]["state_evidence_refs"] == [f"{_IDS[0]}@1"]
    assert resume["goal"]["evidence_refs"] == [f"{_IDS[1]}@1"]
    assert resume["open_items"][0]["evidence_refs"] == [f"{_IDS[0]}@1"]
    assert value["reference_proposals"][0]["evidence_refs"] == [f"{_IDS[1]}@1"]


@pytest.mark.parametrize(
    ("quote", "contents"),
    [
        ("80 元", ("地毯 80 元。", "窗帘 80 元。")),
        ("８０ 元", ("地毯 80 元，窗帘 80 元。", "灯具 ８０ 元。")),
        ("。", ("地毯 80 元。", "窗帘")),
        ("", ("地毯", "窗帘")),
        ("灯具", ("地毯", "窗帘")),
    ],
)
def test_words_that_do_not_single_out_a_message_settle_nothing(quote, contents):
    span = dict(source_ref=_SLIP, source_revision=1, quote=quote)
    _value, unresolved = _restored(dict(claim_proposals=[dict(evidence_spans=[span])]), *contents)
    assert unresolved and span["source_ref"] == _SLIP


@pytest.mark.parametrize("ref", [_ELSEWHERE, f"{_ELSEWHERE}@1", _IDS[0], f"{_IDS[0]}@1", f"{_IDS[0]}@7"])
def test_a_reference_that_names_a_source_is_left_as_written(ref):
    span = dict(source_ref=ref, source_revision=1, quote="地毯")
    _value, unresolved = _restored(
        dict(claim_proposals=[dict(evidence_spans=[span])]), "窗帘", "地毯", stored={_ELSEWHERE}
    )
    assert not unresolved and span["source_ref"] == ref


@pytest.mark.parametrize(
    "value",
    [
        {},
        dict(claim_proposals=None, resume_proposals="x", reference_proposals=[None, 3]),
        dict(claim_proposals=[dict(evidence_spans=[None, dict(source_ref=7, quote=None)], intention=[])]),
        dict(claim_proposals=[dict(evidence_spans=5, procedure=dict(counterexample_refs="x"))]),
        dict(resume_proposals=[dict(goal=None, decisions=[None, dict(text=4, evidence_refs="x")])]),
    ],
)
def test_malformed_answers_are_left_for_validation(value):
    before = json.dumps(value)
    assert _restored(value, "地毯") == (json.loads(before), False)


@pytest.mark.parametrize(
    ("content", "quote", "held"),
    [
        ("a “b” c, a “b” c", 'a "b" c', True),
        ("**地毯** 80 元，**地毯** 80 元", "地毯 80 元", True),
        ('say "hi"', 'say \\"hi\\"', True),
        ("地毯", "窗帘", False),
        ("地毯", "x" * 5000, False),
    ],
)
def test_holding_a_text_does_not_ask_that_it_stand_there_once(content, quote, held):
    assert QuoteAnchors(content).holds(quote) is held


BARE_VALUES = (
    ("key我填好了，https://api.example.com/v1，gpt-quartz，就按这个填", "使用的模型", "gpt-quartz"),
    ("Always run the tests before committing.", "rule before committing", "Always run the tests before committing"),
    ("提出前に必ずテストを実行する。", "提出前の手順", "必ずテストを実行する"),
)


@pytest.mark.parametrize(("text", "predicate", "value"), BARE_VALUES)
@pytest.mark.parametrize("respelled", [False, True])
def test_a_value_the_message_never_names_belongs_to_its_author(worker_app, text, predicate, value, respelled):
    core, ctx, clock = worker_app
    ctx = _owner(ctx)
    capture(core, ctx, text, key="TEST-bare/1")
    subject = f"{value.upper()}。" if respelled else value

    port = Port(
        lambda given, _attempt: dict(
            claim_proposals=[
                _claim(given[0]["source_ref"], text, subject=subject, predicate=predicate, value_text=value)
            ]
        )
    )
    _drain(core, ctx, clock, port, passes=4)
    assert len(port.requests) == 2
    assert "claim_proposals[0].subject" in port.requests[1]
    # The judge reads the claim under the subject it will be stored with.
    assert [shown["subject"] for shown in port.judged] == ["current_user"]
    assert [(payload["subject"], state) for payload, state in _stored(core)] == [("principal:TEST-owner", "active")]


@pytest.mark.parametrize(
    ("text", "name", "predicate", "value"),
    [
        ("打印机在三楼，记一下。", "打印机", "位置", "三楼"),
        ("The spare key hangs behind the fuse box.", "The spare key", "hangs", "behind the fuse box"),
        ("予備の鍵は配電盤の裏にある。", "予備の鍵", "場所", "配電盤の裏"),
    ],
)
def test_a_value_written_over_a_name_the_message_gives_gets_one_fresh_answer(worker_app, text, name, predicate, value):
    core, ctx, clock = worker_app
    ctx = _owner(ctx)
    capture(core, ctx, text, key="TEST-bare/over-name")
    port = Port(
        lambda given, attempt: dict(
            claim_proposals=[
                _claim(
                    given[0]["source_ref"],
                    text,
                    subject=value if attempt == 1 else name,
                    predicate=predicate,
                    value_text=value,
                )
            ]
        )
    )
    _drain(core, ctx, clock, port, passes=4)
    assert len(port.requests) == 2
    assert [shown["subject"] for shown in port.judged] == [name]
    assert [(payload["subject"], state) for payload, state in _stored(core)] == [(name, "active")]
    assert {row[3] for row in work_rows(core) if row[0] == "consolidate"} == {"done"}


@pytest.mark.parametrize(("kind", "refused"), [("fact", 0), ("decision", 0), ("alias", None)])
def test_only_an_alias_may_carry_one_name_as_subject_and_value(kind, refused):
    assert _refused_subject([dict(kind=kind, subject="Atlas", value_text="atlas")]) == refused


def test_the_next_value_of_the_same_thing_replaces_the_one_before(worker_app):
    core, ctx, clock = worker_app
    ctx = _owner(ctx)
    texts = ("模型用 gpt-quartz，你填吧", "模型用 gpt-topaz，你填吧")
    offered = []

    class Updating(Port):
        def propose(self, messages, *, remaining_seconds=30.0):
            body = json.loads(messages[-1]["content"])
            if "proposal" in body and body.get("candidates"):
                offered.append(body["candidates"][0]["payload"]["value_text"])
                target = body["candidates"][0]
                self.verdict = dict(action="update", target_ref=target["ref"], target_revision=target["revision"])
            return super().propose(messages, remaining_seconds=remaining_seconds)

    def extract(given, _attempt):
        claims = []
        for source in given:
            value = source["content"].split()[1].split("，")[0]
            claims.append(
                _claim(source["source_ref"], source["content"], subject=value, predicate="使用的模型", value_text=value)
            )
        return dict(claim_proposals=claims[-1:])

    port = Updating(extract)
    for n, text in enumerate(texts):
        capture(core, ctx, text, key=f"TEST-bare/next-{n}", when=f"2026-09-0{n + 1}T12:00:00Z")
        _drain(core, ctx, clock, port, passes=4, hour=12 + n)
    assert offered == ["gpt-quartz"]
    with sqlite3.connect(core.storage.path) as db:
        heads = db.execute(
            "SELECT v.payload_json FROM claim_versions v WHERE v.state='active' AND v.recorded_to IS NULL"
        ).fetchall()
    assert [json.loads(row[0])["value_text"] for row in heads] == ["gpt-topaz"]


def test_a_bare_value_stays_as_extracted_without_a_verified_author(worker_app):
    core, ctx, clock = worker_app
    text = "模型用 gpt-quartz，你填吧"
    capture(core, ctx, text, key="TEST-bare/unverified")
    port = Port(
        lambda given, _attempt: dict(
            claim_proposals=[
                _claim(
                    given[0]["source_ref"], text, subject="gpt-quartz", predicate="使用的模型", value_text="gpt-quartz"
                )
            ]
        )
    )
    _drain(core, ctx, clock, port, passes=4)
    assert [(payload["subject"], state) for payload, state in _stored(core)] == [("gpt-quartz", "active")]


def test_a_named_thing_keeps_its_name(worker_app):
    core, ctx, clock = worker_app
    ctx = _owner(ctx)
    text = "展厅主色是蓝色。"
    capture(core, ctx, text, key="TEST-bare/named")
    port = Port(
        lambda given, _attempt: dict(
            claim_proposals=[
                _claim(given[0]["source_ref"], text, subject="展厅主色", predicate="颜色", value_text="蓝色")
            ]
        )
    )
    _drain(core, ctx, clock, port)
    assert [(payload["subject"], state) for payload, state in _stored(core)] == [("展厅主色", "active")]


@pytest.mark.parametrize("named_later", [True, False])
@pytest.mark.parametrize(
    ("text", "pointer", "name", "predicate", "value"),
    [
        ("Mercury is our staging box. it runs Postgres 16.", "it", "Mercury", "runs", "Postgres 16"),
        ("星澜服务昨天迁移完了，它用的是 Postgres 16。", "它", "星澜服务", "用的是", "Postgres 16"),
    ],
)
def test_a_subject_that_only_points_gets_one_fresh_answer(
    worker_app, text, pointer, name, predicate, value, named_later
):
    core, ctx, clock = worker_app
    ctx = _owner(ctx)
    capture(core, ctx, text, key="TEST-pointer/1")

    def extract(given, attempt):
        subject = name if named_later and attempt > 1 else pointer
        return dict(
            claim_proposals=[
                _claim(given[0]["source_ref"], text, subject=subject, predicate=predicate, value_text=value)
            ]
        )

    port = Port(extract)
    _drain(core, ctx, clock, port, passes=4)
    assert len(port.requests) == 2
    assert "claim_proposals[0].subject" in port.requests[1]
    # A second answer is taken as it stands, so asking again never costs the memory.
    assert [(p["subject"], state) for p, state in _stored(core)] == [(name if named_later else pointer, "active")]
    assert {row[3] for row in work_rows(core) if row[0] == "consolidate"} == {"done"}


def test_a_label_for_the_current_speaker_is_not_asked_again(worker_app):
    core, ctx, clock = worker_app
    ctx = _owner(ctx)
    text = "我习惯先看结论。"
    capture(core, ctx, text, key="TEST-pointer/self")
    port = Port(
        lambda given, _attempt: dict(
            claim_proposals=[
                _claim(
                    given[0]["source_ref"],
                    text,
                    kind="preference",
                    subject="我",
                    predicate="习惯",
                    value_text="先看结论",
                )
            ]
        ),
        act="preference",
    )
    _drain(core, ctx, clock, port, passes=2)
    assert len(port.requests) == 1
    assert [(p["subject"], state) for p, state in _stored(core)] == [("principal:TEST-owner", "active")]
