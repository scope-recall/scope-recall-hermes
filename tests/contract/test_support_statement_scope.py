"""Synthetic contracts for complete proposition support in ordinary consolidation."""

import contextlib
import json

import pytest
from scope_recall.contracts import ContractError
from scope_recall.core.claims import qualify
from scope_recall.core.consolidate import using_memory_instruction
from scope_recall.core.evidence_support import using_support
from scope_recall.core.semantic_proposals import prepare_support, support_messages
from v11_support import stance_reply

from tests.contract.test_claims import accept, capture, draft
from tests.contract.test_claims import app as app
from tests.contract.test_normalized_evidence import envelope
from tests.contract.test_worker import (
    FakeConsolidation,
    _mark_embed_done,
    consolidation_payload,
    worker_app,
)


def _positioned(source, definition, **changes):
    value = changes.pop("value", "蓝色")
    proposal = draft(source, value, quote_override=definition, **changes)
    start = source.event["content"].index(definition)
    proposal["evidence_spans"][0].update(start=start, end=start + len(definition))
    return proposal


def _verdict(messages, *, support="supported", extra=None):
    return json.dumps(
        dict(
            support=support,
            action="new",
            target_ref=None,
            target_revision=None,
            **(extra or {}),
        )
    )


def test_literal_full_statement_needs_no_judge_and_is_still_admitted(app):
    core, ctx = app
    source = capture(core, ctx, "TEST-project 配色 蓝色。")
    proposal = _positioned(source, source.event["content"], predicate="配色", value="蓝色")

    verdicts = prepare_support(envelope(proposal), (source,), None)
    assert [verdict.state for verdict in verdicts] == ["supported"]
    with using_support(verdicts):
        saved = accept(core, ctx, proposal).items[0]
    assert saved.state == "active"


def test_nonliteral_relation_requires_a_judge_and_unavailable_keeps_a_candidate(app):
    core, ctx = app
    source = capture(core, ctx, "TEST-project 配色 蓝色。")
    proposal = _positioned(source, source.event["content"], predicate="颜色", value="蓝色")

    calls = []

    def judge(messages, **kwargs):
        calls.append(messages)
        return _verdict(messages, support="unsupported")

    verdicts = prepare_support(envelope(proposal), (source,), judge)
    assert len(calls) == 1
    assert [verdict.state for verdict in verdicts] == ["unsupported"]
    with using_support(verdicts):
        assert accept(core, ctx, proposal).items[0].state == "proposed"

    missing = prepare_support(envelope(proposal), (source,), None)
    assert [verdict.state for verdict in missing] == ["unavailable"]
    with using_support(missing):
        received = accept(core, ctx, proposal).items[0]
    assert received.state == "proposed"


def test_judge_failure_and_invalid_json_do_not_fall_back_to_the_literal_path(app):
    core, ctx = app
    source = capture(core, ctx, "TEST-project 配色 蓝色。")
    proposal = _positioned(source, source.event["content"], predicate="颜色", value="蓝色")

    def failed(messages, **kwargs):
        raise RuntimeError("synthetic support failure")

    for judge in (failed, lambda *messages, **kwargs: "{not-json"):
        verdicts = prepare_support(envelope(proposal), (source,), judge)
        assert [verdict.state.startswith("unavailable") for verdict in verdicts] == [True]
        with using_support(verdicts):
            assert accept(core, ctx, proposal).items[0].state == "proposed"


@pytest.mark.parametrize(
    "text,extra",
    [
        # A verdict without act and timing is incomplete: the literal rules decide in its place.
        ("TEST-project 配色蓝色吗？", dict(scope="durable")),
        ("TEST-project 配色不是蓝色。", dict(scope="durable")),
        # A complete one is trusted on who states what, never against a denial the text spells out.
        ("TEST-project 配色蓝色吗？", dict(scope="unasserted", act="unasserted", timing="unknown", conditions=[])),
        ("TEST-project 配色不是蓝色。", dict(scope="durable", act="assertion", timing="now", conditions=[])),
    ],
)
def test_an_asked_or_denied_value_stays_out_under_partial_and_complete_verdicts(app, text, extra):
    core, ctx = app
    source = capture(core, ctx, text, key="TEST-support-scope/asked-or-denied")
    proposal = _positioned(source, text, value="蓝色")
    verdicts = prepare_support(
        envelope(proposal),
        (source,),
        lambda message, **kwargs: _verdict(message, extra=dict(attribution="author", polarity="affirmative", **extra)),
    )
    with using_support(verdicts):
        assert accept(core, ctx, proposal).items[0].state == "proposed"


def test_worker_rejects_a_semantic_unsupported_item_without_retrying_the_batch(worker_app):
    core, ctx, clock = worker_app
    source = capture(core, ctx, "TEST-project 配色蓝色。")
    _mark_embed_done(core)
    claims = [
        _positioned(source, source.event["content"], predicate="颜色", value="红色"),
        _positioned(source, source.event["content"], predicate="配色", value="蓝色"),
    ]

    class Port(FakeConsolidation):
        def judge(self, messages, *, remaining_seconds=1.0):
            body = json.loads(messages[-1]["content"])
            support = "unsupported" if body["proposal"]["value_text"] == "红色" else "supported"
            return _verdict(messages, support=support)

    model = Port(lambda sources, **_kw: consolidation_payload(sources[0], claims=claims))
    receipt = core.drain_worker(ctx, consolidation=model, max_items=1, remaining_seconds=10)
    assert (receipt.completed, receipt.retried, receipt.failed) == (1, 0, 0)
    assert {row["value_text"] for row in _claims(core, ctx)} == {"蓝色"}


def test_worker_only_semantic_unsupported_batch_does_not_retry(worker_app):
    core, ctx, clock = worker_app
    source = capture(core, ctx, "TEST-project 配色蓝色。")
    _mark_embed_done(core)
    claim = _positioned(source, source.event["content"], predicate="颜色", value="红色")

    class Port(FakeConsolidation):
        def judge(self, messages, *, remaining_seconds=1.0):
            return _verdict(messages, support="unsupported")

    model = Port(lambda sources, **_kw: consolidation_payload(sources[0], claims=[claim]))
    receipt = core.drain_worker(ctx, consolidation=model, max_items=1, remaining_seconds=10)
    assert (receipt.completed, receipt.retried, receipt.failed) == (1, 0, 0)
    assert _claims(core, ctx) == []


def _claims(core, ctx):
    with core.storage.read(ctx) as tx:
        rows = tx._check().execute("SELECT payload_json FROM claim_versions").fetchall()
    return [json.loads(row[0]) for row in rows]


def test_owner_instruction_reaches_support_but_not_adoption(app):
    core, ctx = app
    source = capture(core, ctx, "TEST-project 配色 blue。")
    proposal = _positioned(source, source.event["content"], value="blue")

    with using_memory_instruction("只记决定"):
        messages = support_messages(proposal, (source,))
    assert [message["role"] for message in messages] == ["system", "user", "user"]
    assert "只记决定" in messages[1]["content"]
    assert "只记决定" not in messages[0]["content"]

    with using_memory_instruction("只记决定"):
        adoption = support_messages(proposal, (source,), adoption=True)
    assert [message["role"] for message in adoption] == ["system", "user"]
    assert "只记决定" not in json.dumps(adoption, ensure_ascii=False)


def test_structured_verdict_keeps_the_value_clause_and_rewritten_condition(app):
    core, ctx = app
    text = "如果启用夜间模式，TEST-project 配色蓝色。"
    source = capture(core, ctx, text)
    proposal = _positioned(source, text, predicate="颜色", value="蓝色", conditions=["启用夜间模式时"])
    verdicts = prepare_support(
        envelope(proposal),
        (source,),
        lambda message, **kwargs: _verdict(
            message,
            extra=dict(attribution="author", polarity="affirmative", scope="conditional"),
        ),
    )
    with using_support(verdicts):
        assert accept(core, ctx, proposal).items[0].state == "active"

    unrelated = capture(core, ctx, "TEST-project 日志没有异常；配色 蓝色。", key="TEST-support/other-clause")
    proposal = _positioned(unrelated, unrelated.event["content"], predicate="颜色", value="蓝色")
    verdicts = prepare_support(
        envelope(proposal),
        (unrelated,),
        lambda message, **kwargs: _verdict(
            message,
            extra=dict(attribution="author", polarity="affirmative", scope="durable"),
        ),
    )
    with using_support(verdicts):
        assert accept(core, ctx, proposal).items[0].state == "active"


def test_literal_slot_fallback_requires_the_previous_relation_in_the_same(app):
    core, ctx = app
    prior = capture(core, ctx, "TEST-project 早期缓存采用 Memcached。", when="2026-09-01T12:00:00Z")
    accept(core, ctx, draft(prior, subject="TEST-project", predicate="cache", value="Memcached"))
    unrelated = capture(core, ctx, "TEST-project 的配置采用 Redis。", when="2026-09-02T12:00:00Z")
    proposal = _positioned(
        unrelated, unrelated.event["content"], subject="TEST-project", predicate="cache", value="Redis"
    )
    verdicts = prepare_support(envelope(proposal), (unrelated,), None)
    with using_support(verdicts):
        assert accept(core, ctx, proposal).items[0].state == "proposed"


def test_positioned_candidate_echo_does_not_promote_without_a_complete_relation_proof(worker_app):
    core, ctx, clock = worker_app
    source = capture(core, ctx, "TEST-project 配色 蓝色。")
    _mark_embed_done(core)
    proposal = _positioned(source, source.event["content"], predicate="颜色", value="蓝色")

    class Port(FakeConsolidation):
        def judge(self, messages, *, remaining_seconds=1.0):
            return _verdict(
                messages,
                support="uncertain",
                extra=dict(attribution="author", polarity="affirmative", scope="durable"),
            )

        def evaluate_candidate(self, candidate, sources, *, remaining_seconds=1.0):
            return json.dumps(consolidation_payload(*sources, claims=[proposal]))

    model = Port(lambda sources, **_kw: consolidation_payload(sources[0], claims=[proposal]))
    first = core.drain_worker(ctx, consolidation=model, max_items=1, remaining_seconds=10)
    assert (first.completed, first.retried, first.failed) == (1, 0, 0)
    second = core.drain_worker(ctx, consolidation=model, max_items=4, remaining_seconds=10)
    assert second.processed >= 1
    with core.storage.read(ctx) as tx:
        states = [row[0] for row in tx._check().execute("SELECT state FROM claim_versions").fetchall()]
    assert states == ["proposed"]


def test_positioned_candidate_self_report_requires_direct_verified_evidence(worker_app):
    from dataclasses import replace

    from scope_recall.contracts import TrustedSourcePrincipal
    from scope_recall.core.claims import Qualification

    from tests.contract.test_candidate_lifecycle import Evaluator, _finish_source_work

    core, ctx, _clock = worker_app
    principal = "principal:TEST-owner"
    owner = replace(ctx, source_principal=TrustedSourcePrincipal("human", "verified", principal_ref=principal))
    value = "深色主题，字号调大一点"
    for index, (text, allowed) in enumerate(
        (
            ("习惯用深色主题，字号调大一点", True),
            ("客户说：习惯用深色主题，字号调大一点", False),
        )
    ):
        source = capture(core, owner, text, key=f"TEST-support-self-report/{index}")
        proposal = {
            **draft(source, value, kind="preference", subject=principal, predicate=f"显示偏好_{index}"),
            "evidence_spans": [
                {
                    "source_ref": source.ref,
                    "source_revision": source.revision,
                    "quote": text,
                    "start": 0,
                    "end": len(text),
                }
            ],
        }
        with core.storage.write(owner) as tx:
            saved = tx.claims.append(
                "TEST-scope",
                proposal,
                Qualification("proposed", "inferred_suggestion", "evidence_support_unavailable"),
                recorded_at=core.clock.utc_now(),
            )
            tx.candidates.register(saved.ref, saved.revision, observed_at=core.clock.utc_now())
        _finish_source_work(core)
        evaluator = Evaluator({**proposal, "subject": "current_user"})
        receipt = core.drain_worker(owner, max_items=8, remaining_seconds=10, consolidation=evaluator)
        assert receipt.failed == 0 and receipt.retried == 0
        current = core.current_claim(owner, saved.ref)
        assert (current is not None and current.state == "active") is allowed


def test_stated_literal_kinds_and_facts_all_use_reviewer_when_configured(app):
    core, ctx = app
    source = capture(core, ctx, "TEST-project 配色 蓝色。")
    for kind in ("fact", "preference", "constraint", "decision"):
        proposal = _positioned(source, source.event["content"], predicate="配色", value="蓝色", kind=kind)
        calls = []

        def judge(messages, *, calls=calls, **kwargs):
            calls.append(messages)
            return _verdict(messages, support="unsupported")

        verdicts = prepare_support(envelope(proposal), (source,), judge)
        assert [verdict.state for verdict in verdicts] == ["unsupported"]
        assert len(calls) == 1
        with using_support(verdicts):
            assert accept(core, ctx, proposal).items[0].state == "proposed"


def test_configured_judge_blocks_fact_bypass_and_fails_closed_on_malformed_verdicts(app):
    from scope_recall.core.semantic_proposals import prepare_publication

    core, ctx = app
    # Undecided, option, and provisional fact proposals MUST invoke the configured judge
    # and fail closed on malformed JSON, runtime error, or explicit rejection.
    bypass_cases = (
        ("棕榈厅 墙面材料 竹木，只是备选。", "棕榈厅", "墙面材料", "竹木"),
        ("棕榈厅 墙面材料 竹木，尚未敲定。", "棕榈厅", "墙面材料", "竹木"),
        ("TEST-台 紙厚 3mm、ただし仮案です。", "TEST-台", "紙厚", "3mm"),
    )
    for index, (text, subject, predicate, value) in enumerate(bypass_cases):
        src = capture(core, ctx, text, key=f"TEST-bypass/{index}")
        prop = _positioned(src, text, kind="fact", subject=subject, predicate=predicate, value=value, valid_from=None)
        for mode_idx, bad_judge in enumerate(
            (
                lambda m, **kw: "{malformed-json",
                lambda m, **kw: '{"support":"invalid","action":"new","target_ref":null,"target_revision":null}',
                lambda m, **kw: (_ for _ in ()).throw(RuntimeError("judge down")),
                lambda m, **kw: _verdict(
                    m,
                    support="unsupported",
                    extra=dict(
                        attribution="author", polarity="affirmative", scope="unasserted", act="unasserted", timing="now"
                    ),
                ),
            )
        ):
            calls = []

            def spy(messages, *, fn=bad_judge, calls=calls, **kw):
                calls.append(messages)
                return fn(messages, **kw)

            verdicts = prepare_support(envelope(prop), (src,), spy)
            assert len(calls) == 1, (text, mode_idx)
            assert verdicts[0].judge_attempted is True
            with using_support(verdicts):
                saved = accept(core, ctx, prop).items[0]
            assert saved.state == "proposed", (text, mode_idx)

    # Even with a prior active slot matching the literal frame, a malformed judge verdict MUST stay fail-closed
    # and MUST NOT overwrite the active slot.
    prior = capture(core, ctx, "棕榈厅 墙面材料 橡木。", key="TEST-bypass/prior", when="2026-09-01T12:00:00Z")
    prior_prop = _positioned(
        prior,
        prior.event["content"],
        kind="fact",
        subject="棕榈厅",
        predicate="墙面材料",
        value="橡木",
        valid_from=None,
    )
    with using_support(prepare_support(envelope(prior_prop), (prior,), None)):
        prior_saved = accept(core, ctx, prior_prop).items[0]
    assert prior_saved.state == "active"

    cand_src = capture(
        core, ctx, "棕榈厅 墙面材料 竹木，只是备选。", key="TEST-bypass/cand", when="2026-09-02T12:00:00Z"
    )
    cand_prop = _positioned(
        cand_src,
        cand_src.event["content"],
        kind="fact",
        subject="棕榈厅",
        predicate="墙面材料",
        value="竹木",
        valid_from=None,
    )
    verdicts = prepare_publication(core.storage, ctx, envelope(cand_prop), (cand_src,), lambda m, **kw: "{broken")
    assert verdicts[0].state == "unavailable" and verdicts[0].judge_attempted is True
    with using_support(verdicts):
        cand_saved = accept(core, ctx, cand_prop).items[0]
    assert cand_saved.state == "proposed"
    assert core.current_claim(ctx, prior_saved.ref).payload["value_text"] == "橡木"


def test_literal_declaration_review_failure_and_dissent_never_promote(app):
    core, ctx = app

    def failed(messages, **kwargs):
        raise RuntimeError("synthetic review failure")

    for index, model in enumerate(
        (
            failed,
            lambda messages, **kwargs: _verdict(messages, support="unsupported"),
            lambda messages, **kwargs: _verdict(messages, support="uncertain"),
        )
    ):
        source = capture(core, ctx, "TEST-project 配色 蓝色。", key=f"TEST-semantic-review/{index}")
        proposal = _positioned(source, source.event["content"], predicate="配色", value="蓝色", kind="decision")
        verdicts = prepare_support(envelope(proposal), (source,), model)
        with using_support(verdicts):
            assert accept(core, ctx, proposal).items[0].state == "proposed"


def test_unreviewed_candidate_is_reviewed_once_without_evaluate(worker_app):
    from scope_recall.core.claims import Qualification

    from tests.contract.test_candidate_lifecycle import Evaluator, _finish_source_work

    core, ctx, _clock = worker_app
    source = capture(core, ctx, "TEST-project 配色 蓝色。")
    proposal = _positioned(source, source.event["content"], predicate="配色", value="蓝色")
    with core.storage.write(ctx) as tx:
        saved = tx.claims.append(
            "TEST-scope",
            proposal,
            Qualification("proposed", "inferred_suggestion", "evidence_support_unavailable"),
            recorded_at=core.clock.utc_now(),
        )
        tx.candidates.register(saved.ref, saved.revision, observed_at=core.clock.utc_now())
    _finish_source_work(core)

    class Reviewer(Evaluator):
        def __init__(self):
            super().__init__(proposal)
            self.evaluated = 0
            self.judged = 0

        def evaluate_candidate(self, candidate, sources, *, remaining_seconds, **kwargs):
            self.evaluated += 1
            raise AssertionError("the unreviewed candidate should be judged directly")

        def judge(self, messages, *, remaining_seconds=1.0):
            self.judged += 1
            return _verdict(messages, support="supported")

    model = Reviewer()
    receipt = core.drain_worker(ctx, consolidation=model, max_items=8, remaining_seconds=10)
    assert (model.evaluated, model.judged, receipt.completed, receipt.failed, receipt.retried) == (0, 1, 2, 0, 0)
    assert [(it.work_type, it.state, it.error_code) for it in receipt.items] == [
        ("evaluate_candidate", "done", None),
        ("rebuild_projection", "done", None),
    ]
    current = core.current_claim(ctx, saved.ref)
    assert current is not None and current.state == "active"


def _batch_envelope(*proposals):
    return dict(
        protocol_version="1.1",
        source_refs=[f"{s['source_ref']}@{s['source_revision']}" for s in proposals[0]["evidence_spans"]],
        claim_proposals=list(proposals),
        resume_proposals=[],
        reference_proposals=[],
    )


def test_batch_support_shares_one_source_and_replies_by_code_id(app):
    core, ctx = app
    text = "TEST-project 配色 蓝色，辅助色 灰色。"
    source = capture(core, ctx, text)
    proposals = [
        _positioned(source, text, predicate="颜色", value="蓝色"),
        _positioned(source, text, predicate="颜色", value="灰色"),
    ]
    calls = []

    def single(**kwargs):
        raise AssertionError("single judge was called for a two-item batch")

    def batch(messages, *, remaining_seconds):
        calls.append(messages)
        body = json.loads(messages[-1]["content"])
        assert len(body["sources"]) == 1
        ids = [item["id"] for item in body["items"]]
        return json.dumps(
            {
                "results": [
                    {
                        "id": ids[1],
                        "support": "supported",
                        "action": "new",
                        "target_ref": None,
                        "target_revision": None,
                    },
                    {
                        "id": ids[0],
                        "support": "unsupported",
                        "action": "new",
                        "target_ref": None,
                        "target_revision": None,
                    },
                ]
            }
        )

    verdicts = prepare_support(_batch_envelope(*proposals), (source,), single, batch_judge=batch)
    assert [verdict.state for verdict in verdicts] == ["unsupported", "supported"]
    assert len(calls) == 1


def test_batch_support_isolates_duplicate_missing_and_unknown_ids(app):
    core, ctx = app
    text = "TEST-project 配色 蓝色，辅助色 灰色，边框色 黑色，警告色 白色。"
    source = capture(core, ctx, text)
    proposals = [_positioned(source, text, predicate="颜色", value=value) for value in ("蓝色", "灰色", "黑色", "白色")]

    def batch(messages, *, remaining_seconds):
        body = json.loads(messages[-1]["content"])
        ids = [item["id"] for item in body["items"]]
        return json.dumps(
            {
                "results": [
                    {
                        "id": ids[2],
                        "support": "supported",
                        "action": "new",
                        "target_ref": None,
                        "target_revision": None,
                    },
                    {
                        "id": ids[1],
                        "support": "supported",
                        "action": "new",
                        "target_ref": None,
                        "target_revision": None,
                    },
                    {
                        "id": ids[1],
                        "support": "unsupported",
                        "action": "new",
                        "target_ref": None,
                        "target_revision": None,
                    },
                    {
                        "id": ids[0],
                        "support": "supported",
                        "action": "new",
                        "target_ref": None,
                        "target_revision": None,
                    },
                    {
                        "id": "unknown",
                        "support": "supported",
                        "action": "new",
                        "target_ref": None,
                        "target_revision": None,
                    },
                ]
            }
        )

    verdicts = prepare_support(_batch_envelope(*proposals), (source,), batch, batch_judge=batch)
    assert [verdict.state for verdict in verdicts] == ["supported", "unavailable", "supported", "unavailable"]


def test_nine_key_verdict_validation_accepts_full_set_and_rejects_partial_or_invalid():
    import pytest
    from scope_recall.core.semantic_proposals import validate_judgement

    base = {
        "support": "supported",
        "action": "new",
        "target_ref": None,
        "target_revision": None,
        "attribution": "author",
        "polarity": "affirmative",
        "scope": "durable",
    }
    nine = {**base, "act": "decision", "timing": "now"}
    assert validate_judgement(nine, ()) == nine

    with pytest.raises(Exception, match="support_verdict"):
        validate_judgement({**base, "act": "decision"}, ())
    with pytest.raises(Exception, match="act"):
        validate_judgement({**nine, "act": "command"}, ())
    with pytest.raises(Exception, match="timing"):
        validate_judgement({**nine, "timing": "always"}, ())


def test_nine_key_verdict_distinguishes_durable_speech_time_decision_from_request_and_hard_limit(app):
    core, ctx = app
    durable_src = capture(core, ctx, "这次我决定把TEST-量产版本的材质定为胡桃木。", key="TEST-nine/decision")
    durable_prop = _positioned(
        durable_src,
        durable_src.event["content"],
        kind="decision",
        subject="TEST-量产版本",
        predicate="材质",
        value="胡桃木",
        valid_from=None,
    )
    verdicts = prepare_support(
        envelope(durable_prop),
        (durable_src,),
        lambda m, **kw: _verdict(
            m,
            extra=dict(attribution="author", polarity="affirmative", scope="durable", act="decision", timing="now"),
        ),
    )
    with using_support(verdicts):
        assert accept(core, ctx, durable_prop).items[0].state == "active"

    request_src = capture(core, ctx, "这次先把TEST-量产版本的胡桃木样品拿过来看一下。", key="TEST-nine/request")
    request_prop = _positioned(
        request_src,
        request_src.event["content"],
        kind="decision",
        subject="TEST-量产版本",
        predicate="材质",
        value="胡桃木",
        valid_from=None,
    )
    req_verdicts = prepare_support(
        envelope(request_prop),
        (request_src,),
        lambda m, **kw: _verdict(
            m,
            extra=dict(
                attribution="author",
                polarity="affirmative",
                scope="durable",
                act="request",
                timing="now",
            ),
        ),
    )
    with using_support(req_verdicts):
        req_saved = accept(core, ctx, request_prop).items[0]
    assert req_saved.state == "proposed"

    hard_limit_src = capture(core, ctx, "今天破例把TEST-量产版本用黑底，只限今天。", key="TEST-nine/hard-limit")
    hard_limit_prop = _positioned(
        hard_limit_src,
        hard_limit_src.event["content"],
        kind="decision",
        subject="TEST-量产版本",
        predicate="配色",
        value="黑底",
        valid_from=None,
    )
    # 9-key temporary/ephemeral verdict blocks promotion structurally without CN keyword regexes;
    # offline judge-free path still blocks it via legacy limitation guard.
    hard_verdicts = prepare_support(
        envelope(hard_limit_prop),
        (hard_limit_src,),
        lambda m, **kw: _verdict(
            m,
            extra=dict(
                attribution="author",
                polarity="affirmative",
                scope="ephemeral_turn",
                act="decision",
                timing="temporary",
            ),
        ),
    )
    with using_support(hard_verdicts):
        assert accept(core, ctx, hard_limit_prop).items[0].state == "proposed"
    with using_support(prepare_support(envelope(hard_limit_prop), (hard_limit_src,), None)):
        assert accept(core, ctx, hard_limit_prop).items[0].state == "proposed"


def test_nine_key_verdict_supports_standing_procedure_and_from_now_on_preference(app):
    from dataclasses import replace

    from scope_recall.contracts import TrustedSourcePrincipal

    core, raw_ctx = app
    ctx = replace(raw_ctx, source_principal=TrustedSourcePrincipal("human", "verified", "principal:TEST-owner"))

    proc_text = "TEST-验样工位所有批次的第一步就这样定下来了：先查底纸厚度，再做抽检。"
    proc_src = capture(core, ctx, proc_text, key="TEST-nine/proc")
    proc_prop = _positioned(
        proc_src,
        proc_text,
        kind="procedure",
        subject="TEST-验样工位",
        predicate="第一步流程",
        value="先查底纸厚度，再做抽检",
        valid_from=None,
        procedure=dict(
            conditions=[],
            non_applicable=[],
            method=["先查底纸厚度", "再做抽检"],
            verification_basis="user_accepted",
            counterexample_refs=[],
        ),
    )
    proc_verdicts = prepare_support(
        envelope(proc_prop),
        (proc_src,),
        lambda m, **kw: _verdict(
            m,
            extra=dict(attribution="author", polarity="affirmative", scope="durable", act="procedure", timing="now"),
        ),
    )
    with using_support(proc_verdicts):
        assert accept(core, ctx, proc_prop).items[0].state == "active"

    pref_text = "以后给我发TEST-周报，我偏好把结论放在第一页。"
    pref_src = capture(core, ctx, pref_text, key="TEST-nine/pref-from-now")
    pref_prop = _positioned(
        pref_src,
        pref_text,
        kind="preference",
        subject="current_user",
        predicate="TEST-周报排版",
        value="把结论放在第一页",
        valid_from=None,
    )
    pref_verdicts = prepare_support(
        envelope(pref_prop),
        (pref_src,),
        lambda m, **kw: _verdict(
            m,
            extra=dict(attribution="author", polarity="affirmative", scope="durable", act="preference", timing="now"),
        ),
    )
    with using_support(pref_verdicts):
        assert accept(core, ctx, pref_prop).items[0].state == "active"

    deferred_text = "下个月开始，以后TEST-周报改用英文。"
    deferred_src = capture(core, ctx, deferred_text, key="TEST-nine/deferred")
    deferred_prop = _positioned(
        deferred_src,
        deferred_text,
        kind="decision",
        subject="TEST-周报",
        predicate="语言",
        value="英文",
        valid_from=None,
    )
    deferred_verdicts = prepare_support(
        envelope(deferred_prop),
        (deferred_src,),
        lambda m, **kw: _verdict(
            m,
            extra=dict(attribution="author", polarity="affirmative", scope="durable", act="decision", timing="future"),
        ),
    )
    with using_support(deferred_verdicts):
        assert accept(core, ctx, deferred_prop).items[0].state == "proposed"


def test_faithful_undecided_status_fact_promotes_while_fabricated_value_and_role_echo_stay_proposed(app):
    core, ctx = app
    src = capture(core, ctx, "TEST-印样台的底纸厚度尚未确定。目前还在评估三毫米方案。", key="TEST-nine/undecided")
    faithful = _positioned(
        src,
        "TEST-印样台的底纸厚度尚未确定。",
        kind="fact",
        subject="TEST-印样台",
        predicate="底纸厚度",
        value="尚未确定",
        valid_from=None,
    )
    faithful_verdicts = prepare_support(
        envelope(faithful),
        (src,),
        lambda m, **kw: _verdict(
            m,
            extra=dict(attribution="author", polarity="affirmative", scope="durable", act="assertion", timing="now"),
        ),
    )
    with using_support(faithful_verdicts):
        assert accept(core, ctx, faithful).items[0].state == "active"

    fab_src = capture(core, ctx, "TEST-印样台的底纸厚度尚未确定，先不要按三毫米定。", key="TEST-nine/fabricated")
    fabricated = _positioned(
        fab_src,
        fab_src.event["content"],
        kind="decision",
        subject="TEST-印样台",
        predicate="底纸厚度",
        value="三毫米",
        valid_from=None,
    )
    # 9-key unasserted/unsupported verdicts block tentative options structurally; offline fallback also blocks them.
    fabricated_verdicts = prepare_support(
        envelope(fabricated),
        (fab_src,),
        lambda m, **kw: _verdict(
            m,
            support="unsupported",
            extra=dict(
                attribution="author", polarity="affirmative", scope="unasserted", act="unasserted", timing="now"
            ),
        ),
    )
    with using_support(fabricated_verdicts):
        assert accept(core, ctx, fabricated).items[0].state == "proposed"
    with using_support(prepare_support(envelope(fabricated), (fab_src,), None)):
        assert accept(core, ctx, fabricated).items[0].state == "proposed"

    # Candidate options judged unasserted/unsupported stay blocked; offline fallback also blocks them.
    for index, (text, subject, predicate, value, kind, verdict_state, verdict_extra) in enumerate(
        (
            (
                "TEST-印样台的底纸厚度尚未确定，三毫米还在评估中。",
                "TEST-印样台",
                "底纸厚度",
                "三毫米",
                "decision",
                "supported",
                dict(attribution="author", polarity="affirmative", scope="unasserted", act="unasserted", timing="now"),
            ),
            (
                "TEST-印样台的底纸厚度尚未确定，三毫米还在评估中。",
                "TEST-印样台",
                "底纸厚度",
                "三毫米",
                "fact",
                "unsupported",
                dict(attribution="author", polarity="affirmative", scope="unasserted", act="unasserted", timing="now"),
            ),
            (
                "TEST-杉丘展馆的背板材质尚未确定，白橡木只是备选之一。",
                "TEST-杉丘展馆",
                "背板材质",
                "白橡木",
                "fact",
                "unsupported",
                dict(attribution="author", polarity="affirmative", scope="unasserted", act="unasserted", timing="now"),
            ),
            (
                "TEST-展架材质尚未确定，不锈钢还在评估中。",
                "TEST-展架",
                "材质",
                "不锈钢",
                "fact",
                "supported",
                dict(attribution="author", polarity="affirmative", scope="unasserted", act="assertion", timing="now"),
            ),
        )
    ):
        cand_src = capture(core, ctx, text, key=f"TEST-nine/candidate-opt-{index}")
        cand_prop = _positioned(
            cand_src, text, kind=kind, subject=subject, predicate=predicate, value=value, valid_from=None
        )
        cand_verdicts = prepare_support(
            envelope(cand_prop),
            (cand_src,),
            lambda m, st=verdict_state, ex=verdict_extra, **kw: _verdict(m, support=st, extra=ex),
        )
        with using_support(cand_verdicts):
            assert accept(core, ctx, cand_prop).items[0].state == "proposed", (kind, value)
        with using_support(prepare_support(envelope(cand_prop), (cand_src,), None)):
            assert accept(core, ctx, cand_prop).items[0].state == "proposed", ("offline", kind, value)

    echo_src = capture(core, ctx, "user: TEST-印样台配色蓝色。", key="TEST-nine/echo")
    echo_prop = _positioned(
        echo_src,
        echo_src.event["content"],
        kind="fact",
        subject="TEST-印样台",
        predicate="配色",
        value="user: TEST-印样台配色蓝色",
        valid_from=None,
    )
    echo_verdicts = prepare_support(
        envelope(echo_prop),
        (echo_src,),
        lambda m, **kw: _verdict(
            m,
            extra=dict(attribution="author", polarity="affirmative", scope="durable", act="assertion", timing="now"),
        ),
    )
    with using_support(echo_verdicts):
        assert accept(core, ctx, echo_prop).items[0].state == "proposed"


def test_support_window_includes_short_preceding_sentence_and_bounds_long_prefixes(app):
    core, ctx = app
    framed = capture(core, ctx, "这是帮客户转发的需求。TEST-项目配色用深灰。后面的补充无关。", key="TEST-win/short")
    prop = _positioned(
        framed, "TEST-项目配色用深灰。", kind="decision", subject="TEST-项目", predicate="配色", value="深灰"
    )
    body = json.loads(support_messages(prop, (framed,))[-1]["content"])
    assert body["sources"][0]["content"] == "这是帮客户转发的需求。TEST-项目配色用深灰。"

    long_prefix = "背景日志" * 150 + "。"
    long_src = capture(core, ctx, long_prefix + "TEST-项目配色用深灰。", key="TEST-win/long")
    long_prop = _positioned(
        long_src, "TEST-项目配色用深灰。", kind="decision", subject="TEST-项目", predicate="配色", value="深灰"
    )
    long_body = json.loads(support_messages(long_prop, (long_src,))[-1]["content"])
    assert long_body["sources"][0]["content"] == "TEST-项目配色用深灰。"

    multiline = capture(core, ctx, "这是帮客户转发的需求。\nTEST-项目配色用深灰。", key="TEST-win/newline")
    multi_prop = _positioned(
        multiline, "TEST-项目配色用深灰。", kind="decision", subject="TEST-项目", predicate="配色", value="深灰"
    )
    assert (
        json.loads(support_messages(multi_prop, (multiline,))[-1]["content"])["sources"][0]["content"]
        == "这是帮客户转发的需求。\nTEST-项目配色用深灰。"
    )

    colon_hdr = capture(core, ctx, "客户说：\n\nTEST-项目配色用深灰。下一句无关。", key="TEST-win/colon")
    colon_prop = _positioned(
        colon_hdr, "TEST-项目配色用深灰。", kind="decision", subject="TEST-项目", predicate="配色", value="深灰"
    )
    assert (
        json.loads(support_messages(colon_prop, (colon_hdr,))[-1]["content"])["sources"][0]["content"]
        == "客户说：\n\nTEST-项目配色用深灰。"
    )

    repeated = capture(core, ctx, "第一句。配色用深灰。客户不同意配色用深灰。", key="TEST-win/repeat")
    rep_prop = _positioned(
        repeated, "配色用深灰。", kind="decision", subject="TEST-项目", predicate="配色", value="深灰"
    )
    assert (
        json.loads(support_messages(rep_prop, (repeated,))[-1]["content"])["sources"][0]["content"]
        == "第一句。配色用深灰。"
    )


def test_nine_key_governance_and_structural_boundaries_without_false_positives(app):
    from dataclasses import replace

    from scope_recall.contracts import TrustedSourcePrincipal

    core, raw_ctx = app
    ctx = replace(raw_ctx, source_principal=TrustedSourcePrincipal("human", "verified", "principal:TEST-owner"))
    decision_verdict = dict(attribution="author", polarity="affirmative", scope="durable", act="decision", timing="now")

    # 9-key timing/scope/act verdicts gate temporary, past, future, unknown, and one-off requests structurally
    # without language-specific prose regexes.
    for index, (text, verdict_extra, expected_reason) in enumerate(
        (
            (
                "以后短期内，TEST-周报改用英文。",
                dict(attribution="author", polarity="affirmative", scope="durable", act="decision", timing="temporary"),
                "temporary_scope_unknown",
            ),
            (
                "去年就定了以后TEST-周报用英文。",
                dict(attribution="author", polarity="affirmative", scope="durable", act="decision", timing="past"),
                "historical_start_unknown",
            ),
            (
                "下个月开始，以后TEST-周报改用英文。",
                dict(attribution="author", polarity="affirmative", scope="durable", act="decision", timing="future"),
                "future_start_unknown",
            ),
            (
                "验收通过之后，TEST-周报改用英文。",
                dict(attribution="author", polarity="affirmative", scope="durable", act="decision", timing="future"),
                "future_start_unknown",
            ),
            (
                "TEST-周报时间不明确时用英文。",
                dict(attribution="author", polarity="affirmative", scope="durable", act="decision", timing="unknown"),
                "temporal_scope_unknown",
            ),
            (
                "TEST-印样台的底纸厚度先不要定。",
                dict(
                    attribution="author",
                    polarity="negative",
                    scope="ephemeral_turn",
                    act="request",
                    timing="temporary",
                ),
                "relative_scope_not_preserved",
            ),
            (
                "仅限于这次把TEST-周报定为英文。",
                dict(
                    attribution="author",
                    polarity="affirmative",
                    scope="ephemeral_turn",
                    act="decision",
                    timing="temporary",
                ),
                "relative_scope_not_preserved",
            ),
        )
    ):
        src = capture(core, ctx, text, key=f"TEST-hard/time-{index}")
        prop = _positioned(
            src,
            text,
            kind="decision",
            subject="TEST-周报" if "周报" in text else "TEST-印样台",
            predicate="语言" if "周报" in text else "底纸厚度",
            value="英文" if "周报" in text else "先不要定",
            valid_from=None,
        )
        verdicts = prepare_support(
            envelope(prop),
            (src,),
            lambda m, ex=verdict_extra, **kw: stance_reply(m, "不要") or _verdict(m, extra=ex),
        )
        with using_support(verdicts):
            saved = accept(core, ctx, prop).items[0]
            with core.storage.read(ctx) as tx:
                claim = tx.claims.versions(saved.ref)[-1]
                cand = (
                    tx._check()
                    .execute(
                        "SELECT processing_state FROM candidate_lifecycle "
                        "WHERE candidate_ref=? AND candidate_revision=?",
                        (saved.ref, saved.revision),
                    )
                    .fetchone()
                )
            assert (claim.state, claim.reason) == ("proposed", expected_reason), text
            if expected_reason == "temporal_scope_unknown":
                # Deferred unknown-timing claims stay retained for later evidence confirmation.
                assert cand is not None and cand[0] != "archived"

    # Offline judge-free fallback still preserves legacy CN temporal/limitation guards.
    for index, text in enumerate(
        (
            "下个月开始，TEST-周报改用英文。",
            "验收通过以后，TEST-周报改用英文。",
            "仅限于这次把TEST-周报定为英文。",
        )
    ):
        src = capture(core, ctx, text, key=f"TEST-hard/offline-time-{index}")
        prop = _positioned(
            src, text, kind="decision", subject="TEST-周报", predicate="语言", value="英文", valid_from=None
        )
        with using_support(prepare_support(envelope(prop), (src,), None)):
            assert accept(core, ctx, prop).items[0].state == "proposed", text

    # Conditional 9-key verdict blocks omitted conditions structurally across any phrasing;
    # offline judge-free path still catches legacy CN conditional markers.
    for index, text in enumerate(
        (
            "下次要是值班表调整，TEST-告警频道定为 #ops-backup。",
            "机主要是不在线，TEST-告警频道定为 #ops-backup。",
        )
    ):
        src = capture(core, ctx, text, key=f"TEST-hard/cond-{index}")
        prop = _positioned(
            src, text, kind="decision", subject="TEST-告警频道", predicate="频道", value="#ops-backup", valid_from=None
        )
        verdicts = prepare_support(
            envelope(prop),
            (src,),
            lambda m, **kw: _verdict(m, extra={**decision_verdict, "scope": "conditional"}),
        )
        with using_support(verdicts):
            assert accept(core, ctx, prop).items[0].state == "proposed", text
        with using_support(prepare_support(envelope(prop), (src,), None)):
            assert accept(core, ctx, prop).items[0].state == "proposed", ("offline", text)

    # Negation mismatch is rejected by the 9-key judge (support=unsupported) and by offline judge-free fallback.
    for index, text in enumerate(
        (
            "TEST-project 配色不是蓝色。",
            "TEST-project 配色不要蓝色。",
            "TEST-project 配色不能用蓝色。",
        )
    ):
        src = capture(core, ctx, text, key=f"TEST-hard/neg-{index}")
        prop = _positioned(
            src, text, kind="fact", subject="TEST-project", predicate="配色", value="蓝色", valid_from=None
        )
        verdicts = prepare_support(
            envelope(prop),
            (src,),
            lambda m, **kw: _verdict(
                m,
                support="unsupported",
                extra=dict(attribution="author", polarity="negative", scope="durable", act="assertion", timing="now"),
            ),
        )
        with using_support(verdicts):
            assert accept(core, ctx, prop).items[0].state == "proposed", text
        with using_support(prepare_support(envelope(prop), (src,), None)):
            assert accept(core, ctx, prop).items[0].state == "proposed", ("offline", text)

    # Ordinary headings, verbs in titles, normalized undecided facts, mixed-intent clauses,
    # comma-joined settled clauses, dateless facts, and "not only ... but also ..." stay active.
    normal_cases = (
        ("周刊：TEST-青苔展厅的入口朝向是北。", "TEST-青苔展厅", "入口朝向", "北", "fact", "assertion", None),
        ("周报：TEST-青苔展厅的入口朝向是北。", "TEST-青苔展厅", "入口朝向", "北", "fact", "assertion", None),
        ("TEST-青杉专栏的标题是《看一下》。", "TEST-青杉专栏", "标题", "《看一下》", "decision", "decision", None),
        ("TEST-北岭工坊的展厅入口朝向是正南。", "TEST-北岭工坊", "入口朝向", "正南", "fact", "assertion", None),
        ("TEST-屋面材料尚未确定。", "TEST-屋面", "材料", "未确定", "fact", "assertion", None),
        ("TEST-屋面材料尚未确定。", "TEST-屋面", "材料", "尚未确定", "fact", "assertion", None),
        (
            "TEST-南坡戏院的舞台宽度尚未确定，TEST-南坡戏院的台口高度为六米。",
            "TEST-南坡戏院",
            "台口高度",
            "六米",
            "fact",
            "assertion",
            "TEST-南坡戏院的台口高度为六米。",
        ),
        (
            "TEST-Harbor gateway supports not only HTTP/2, but also gRPC.",
            "TEST-Harbor gateway",
            "protocols",
            "HTTP/2 and gRPC",
            "fact",
            "assertion",
            None,
        ),
        (
            "TEST-印样台的底纸厚度尚未确定。我什么时候选过三毫米的？把两张卡纸叠到一块给我看看。",
            "TEST-印样台",
            "底纸厚度",
            "未确定",
            "fact",
            "assertion",
            "TEST-印样台的底纸厚度尚未确定。",
        ),
    )
    for index, (text, subject, predicate, value, kind, act, quote) in enumerate(normal_cases):
        src = capture(core, ctx, text, key=f"TEST-hard/normal-{index}")
        prop = _positioned(
            src,
            quote or text,
            kind=kind,
            subject=subject,
            predicate=predicate,
            value=value,
            valid_from=None,
        )
        verdicts = prepare_support(
            envelope(prop),
            (src,),
            lambda m, act_name=act, **kw: _verdict(
                m,
                extra=dict(attribution="author", polarity="affirmative", scope="durable", act=act_name, timing="now"),
            ),
        )
        with using_support(verdicts):
            assert accept(core, ctx, prop).items[0].state == "active", (text, value)

    # Invented calendar timestamps not grounded in the source stay blocked even under a supported 9-key verdict.
    inv_src = capture(core, ctx, "下周一开始，以后TEST-茶室预约名额改为每场 8 人。", key="TEST-hard/invented-date")
    inv_prop = _positioned(
        inv_src,
        inv_src.event["content"],
        kind="decision",
        subject="TEST-茶室",
        predicate="预约名额",
        value="每场 8 人",
        conditions=["下周一开始"],
        valid_from="2025-12-22T00:00:00Z",
    )
    inv_verdicts = prepare_support(envelope(inv_prop), (inv_src,), lambda m, **kw: _verdict(m, extra=decision_verdict))
    with using_support(inv_verdicts):
        saved = accept(core, ctx, inv_prop).items[0]
        with core.storage.read(ctx) as tx:
            claim = tx.claims.versions(saved.ref)[-1]
        assert (claim.state, claim.reason) == ("proposed", "time_not_grounded")

    # Technical colon-prefixed identifiers (RBAC group, OAuth scope) are not role echoes.
    for index, (text, subject, predicate, value) in enumerate(
        (
            ("TEST-cluster 权限组 system:masters。", "TEST-cluster", "权限组", "system:masters"),
            ("TEST-app scope user:read。", "TEST-app", "scope", "user:read"),
        )
    ):
        src = capture(core, ctx, text, key=f"TEST-hard/colon-{index}")
        prop = _positioned(src, text, kind="fact", subject=subject, predicate=predicate, value=value, valid_from=None)
        verdicts = prepare_support(envelope(prop), (src,), None)
        with using_support(verdicts):
            assert accept(core, ctx, prop).items[0].state == "active", value


def test_normalized_conditional_claim_accepts_verbatim_condition_and_rejects_cross_sentence(app):
    from dataclasses import replace

    from scope_recall.contracts import TrustedSourcePrincipal

    core, raw_ctx = app
    owner = replace(raw_ctx, source_principal=TrustedSourcePrincipal("human", "verified", "principal:TEST-owner"))

    # Paraphrased Chinese value with verbatim same-sentence condition promotes under a supported verdict.
    zh_text = "如果遇到大促峰值，TEST-网关的限流阈值调整为 5000 QPS。"
    zh_src = capture(core, owner, zh_text, key="TEST-cond/zh-norm")
    zh_prop = _positioned(
        zh_src,
        zh_text,
        kind="constraint",
        subject="TEST-网关",
        predicate="限流阈值",
        value="在大促峰值时调整为 5000 QPS",
        conditions=["如果遇到大促峰值"],
        valid_from=None,
    )
    zh_verdict = prepare_support(
        envelope(zh_prop),
        (zh_src,),
        lambda m, **kw: _verdict(
            m,
            extra=dict(attribution="author", polarity="affirmative", scope="conditional", act="decision", timing="now"),
        ),
    )
    with using_support(zh_verdict):
        assert accept(core, owner, zh_prop).items[0].state == "active"

    # Cross-lingual normalized value with verbatim English condition promotes under a supported verdict.
    en_text = "From now on, whenever you send me release notes for TEST-db, put breaking changes at the top."
    en_src = capture(core, owner, en_text, key="TEST-cond/en-norm")
    en_prop = _positioned(
        en_src,
        en_text,
        kind="preference",
        subject="current_user",
        predicate="偏好 TEST-db 发布说明排版",
        value="发送 TEST-db 发布说明时，将破坏性变更放在最前面",
        conditions=["whenever you send me release notes for TEST-db"],
        valid_from=None,
    )
    en_verdict = prepare_support(
        envelope(en_prop),
        (en_src,),
        lambda m, **kw: _verdict(
            m,
            extra=dict(attribution="author", polarity="affirmative", scope="durable", act="preference", timing="now"),
        ),
    )
    with using_support(en_verdict):
        assert accept(core, owner, en_prop).items[0].state == "active"

    # A fabricated condition is still rejected even when the value is normalized and judged supported.
    fab_prop = _positioned(
        zh_src,
        zh_text,
        kind="constraint",
        subject="TEST-网关",
        predicate="限流阈值",
        value="在大促峰值时调整为 5000 QPS",
        conditions=["平峰时段"],
        valid_from=None,
    )
    fab_verdict = prepare_support(
        envelope(fab_prop),
        (zh_src,),
        lambda m, **kw: _verdict(
            m,
            extra=dict(attribution="author", polarity="affirmative", scope="conditional", act="decision", timing="now"),
        ),
    )

    def _latest(ref: str):
        with core.storage.read(owner) as tx:
            return tx.claims.versions(ref)[-1]

    with using_support(fab_verdict):
        saved = accept(core, owner, fab_prop).items[0]
        claim = _latest(saved.ref)
        assert (claim.state, claim.reason) == ("proposed", "condition_not_supported")

    # Cross-sentence conditions stay rejected for both literal values and sentence-scoped normalized values.
    two_sent = "如果遇到大促峰值，打开降级开关。TEST-网关限流阈值固定为 5000 QPS。"
    two_src = capture(core, owner, two_sent, key="TEST-cond/cross-sent")
    lit_cross = _positioned(
        two_src,
        two_sent,
        kind="constraint",
        subject="TEST-网关",
        predicate="限流阈值",
        value="5000 QPS",
        conditions=["如果遇到大促峰值"],
        valid_from=None,
    )
    lit_verdict = prepare_support(
        envelope(lit_cross),
        (two_src,),
        lambda m, **kw: _verdict(
            m,
            extra=dict(attribution="author", polarity="affirmative", scope="conditional", act="decision", timing="now"),
        ),
    )
    with using_support(lit_verdict):
        saved = accept(core, owner, lit_cross).items[0]
        claim = _latest(saved.ref)
        assert (claim.state, claim.reason) == ("proposed", "condition_not_supported")

    norm_cross = _positioned(
        two_src,
        "TEST-网关限流阈值固定为 5000 QPS。",
        kind="constraint",
        subject="TEST-网关",
        predicate="限流阈值",
        value="固定设为 5000 QPS",
        conditions=["如果遇到大促峰值"],
        valid_from=None,
    )
    norm_verdict = prepare_support(
        envelope(norm_cross),
        (two_src,),
        lambda m, **kw: _verdict(
            m,
            extra=dict(attribution="author", polarity="affirmative", scope="conditional", act="decision", timing="now"),
        ),
    )
    with using_support(norm_verdict):
        saved = accept(core, owner, norm_cross).items[0]
        claim = _latest(saved.ref)
        assert (claim.state, claim.reason) == ("proposed", "condition_not_supported")

    # Multi-sentence span, two spans from one source, or two spans across sources cannot splice a condition.
    multi_sent_norm = _positioned(
        two_src,
        two_sent,
        kind="constraint",
        subject="TEST-网关",
        predicate="限流阈值",
        value="固定设为 5000 QPS",
        conditions=["如果遇到大促峰值"],
        valid_from=None,
    )
    multi_verdict = prepare_support(
        envelope(multi_sent_norm),
        (two_src,),
        lambda m, **kw: _verdict(
            m,
            extra=dict(attribution="author", polarity="affirmative", scope="conditional", act="decision", timing="now"),
        ),
    )
    with using_support(multi_verdict):
        saved = accept(core, owner, multi_sent_norm).items[0]
        claim = _latest(saved.ref)
        assert (claim.state, claim.reason) == ("proposed", "condition_not_supported")

    s1 = "如果遇到大促峰值，打开降级开关。"
    s2 = "TEST-网关限流阈值固定为 5000 QPS。"
    two_span_prop = {
        **norm_cross,
        "evidence_spans": [
            {"source_ref": two_src.ref, "source_revision": two_src.revision, "quote": s1, "start": 0, "end": len(s1)},
            {
                "source_ref": two_src.ref,
                "source_revision": two_src.revision,
                "quote": s2,
                "start": two_sent.index(s2),
                "end": two_sent.index(s2) + len(s2),
            },
        ],
    }
    two_span_verdict = prepare_support(
        envelope(two_span_prop),
        (two_src,),
        lambda m, **kw: _verdict(
            m,
            extra=dict(attribution="author", polarity="affirmative", scope="conditional", act="decision", timing="now"),
        ),
    )
    with using_support(two_span_verdict):
        saved = accept(core, owner, two_span_prop).items[0]
        claim = _latest(saved.ref)
        assert (claim.state, claim.reason) == ("proposed", "condition_not_supported")

    src_a = capture(core, owner, s1, key="TEST-cond/cross-src-a")
    src_b = capture(core, owner, s2, key="TEST-cond/cross-src-b")
    cross_src_prop = {
        **_positioned(
            src_b,
            s2,
            kind="constraint",
            subject="TEST-网关",
            predicate="限流阈值",
            value="固定设为 5000 QPS",
            conditions=["如果遇到大促峰值"],
            valid_from=None,
        ),
        "evidence_spans": [
            {"source_ref": src_a.ref, "source_revision": src_a.revision, "quote": s1, "start": 0, "end": len(s1)},
            {"source_ref": src_b.ref, "source_revision": src_b.revision, "quote": s2, "start": 0, "end": len(s2)},
        ],
    }
    cross_src_verdict = prepare_support(
        envelope(cross_src_prop),
        (src_a, src_b),
        lambda m, **kw: _verdict(
            m,
            extra=dict(attribution="author", polarity="affirmative", scope="conditional", act="decision", timing="now"),
        ),
    )
    with using_support(cross_src_verdict):
        saved = accept(core, owner, cross_src_prop).items[0]
        claim = _latest(saved.ref)
        assert (claim.state, claim.reason) == ("proposed", "condition_not_supported")


def test_english_and_semicolon_sentence_boundaries_align_for_conditions(app):
    from dataclasses import replace

    from scope_recall.contracts import TrustedSourcePrincipal

    core, raw_ctx = app
    owner = replace(raw_ctx, source_principal=TrustedSourcePrincipal("human", "verified", "principal:TEST-owner"))

    def _latest(ref: str):
        with core.storage.read(owner) as tx:
            return tx.claims.versions(ref)[-1]

    # English multi-sentence normalized conditional claim promotes when condition sits in the cited sentence,
    # while cross-sentence English literal/normalized and semicolon-separated conditions stay rejected.
    en_multi = "We reviewed the metrics. If traffic spikes, TEST-gateway rate limit changes to 5000 QPS."
    en_multi_src = capture(core, owner, en_multi, key="TEST-cond/en-multi-ok")
    en_multi_prop = _positioned(
        en_multi_src,
        "If traffic spikes, TEST-gateway rate limit changes to 5000 QPS.",
        kind="constraint",
        subject="TEST-gateway",
        predicate="rate limit",
        value="cap at 5000 QPS during spikes",
        conditions=["If traffic spikes"],
        valid_from=None,
    )
    en_multi_verdict = prepare_support(
        envelope(en_multi_prop),
        (en_multi_src,),
        lambda m, **kw: _verdict(
            m,
            extra=dict(attribution="author", polarity="affirmative", scope="conditional", act="decision", timing="now"),
        ),
    )
    with using_support(en_multi_verdict):
        assert accept(core, owner, en_multi_prop).items[0].state == "active"

    en_cross = "If traffic spikes, enable shedding. TEST-gateway rate limit is always 5000 QPS."
    en_cross_src = capture(core, owner, en_cross, key="TEST-cond/en-cross")
    en_cross_prop = _positioned(
        en_cross_src,
        en_cross,
        kind="constraint",
        subject="TEST-gateway",
        predicate="rate limit",
        value="5000 QPS",
        conditions=["If traffic spikes"],
        valid_from=None,
    )
    en_cross_verdict = prepare_support(
        envelope(en_cross_prop),
        (en_cross_src,),
        lambda m, **kw: _verdict(
            m,
            extra=dict(attribution="author", polarity="affirmative", scope="conditional", act="decision", timing="now"),
        ),
    )
    with using_support(en_cross_verdict):
        saved = accept(core, owner, en_cross_prop).items[0]
        claim = _latest(saved.ref)
        assert (claim.state, claim.reason) == ("proposed", "condition_not_supported")

    semi_text = "如果遇到大促峰值，打开降级开关；TEST-网关限流阈值固定为 5000 QPS。"
    semi_src = capture(core, owner, semi_text, key="TEST-cond/semi-cross")
    semi_prop = _positioned(
        semi_src,
        semi_text,
        kind="constraint",
        subject="TEST-网关",
        predicate="限流阈值",
        value="固定设为 5000 QPS",
        conditions=["如果遇到大促峰值"],
        valid_from=None,
    )
    semi_verdict = prepare_support(
        envelope(semi_prop),
        (semi_src,),
        lambda m, **kw: _verdict(
            m,
            extra=dict(attribution="author", polarity="affirmative", scope="conditional", act="decision", timing="now"),
        ),
    )
    with using_support(semi_verdict):
        saved = accept(core, owner, semi_prop).items[0]
        claim = _latest(saved.ref)
        assert (claim.state, claim.reason) == ("proposed", "condition_not_supported")


def test_negative_constraint_predicates_preserve_negation_without_false_positives(app):
    core, ctx = app

    allowed_cases = (
        (
            "TEST-项目界面主色不要用荧光绿，也别用纯黑。",
            "TEST-项目",
            "不使用",
            "荧光绿，也不用纯黑",
            "constraint",
            "不使用",
        ),
        (
            "TEST-交付件一律不能带内部代号和本机路径。",
            "TEST-交付件",
            "不得包含",
            "内部代号和本机路径",
            "constraint",
            "不得",
        ),
        (
            "TEST-交付件一律不能带内部代号和本机路径。",
            "TEST-交付件",
            "内容限制",
            "一律不能带内部代号和本机路径",
            "constraint",
            "不能",
        ),
        ("TEST-交付件一律不能带内部代号。", "TEST-交付件", "不能带", "内部代号", "constraint", "不能带内部代号"),
        (
            "TEST-API never includes debug headers.",
            "TEST-API",
            "must not include",
            "debug headers",
            "constraint",
            "must not include debug headers",
        ),
        (
            "TEST-API must not expose internal paths.",
            "TEST-API",
            "output rule",
            "must not expose internal paths",
            "constraint",
            "must not",
        ),
        ("TEST-API disallows debug mode.", "TEST-API", "disallows", "debug mode", "constraint", "disallows"),
        ("TEST-印样台的底纸厚度尚未确定。", "TEST-印样台", "底纸厚度", "底纸厚度尚未确定", "fact", "尚未"),
        ("TEST-印样台的底纸厚度待定。", "TEST-印样台", "底纸厚度", "待定", "fact", "待定"),
    )
    for index, (text, subject, predicate, value, kind, kept) in enumerate(allowed_cases):
        src = capture(core, ctx, text, key=f"TEST-neg-pred/ok-{index}")
        prop = _positioned(src, text, kind=kind, subject=subject, predicate=predicate, value=value, valid_from=None)
        verdicts = prepare_support(
            envelope(prop),
            (src,),
            lambda m, act="assertion" if kind == "fact" else "constraint", kept=kept, **kw: (
                stance_reply(m, kept)
                or _verdict(
                    m,
                    extra=dict(
                        attribution="author",
                        polarity="negative",
                        scope="durable",
                        act=act,
                        timing="now",
                    ),
                )
            ),
        )
        with using_support(verdicts):
            assert accept(core, ctx, prop).items[0].state == "active", predicate

    # Affirmative sibling clause after a negated one still promotes when value sits in the affirmative clause.
    for index, (text, predicate, value) in enumerate(
        (
            ("TEST-project 不用旧方案，统一改用 PostgreSQL。", "方案", "PostgreSQL"),
            ("TEST-project 日志没用自定义格式；配色 蓝色。", "配色", "蓝色"),
        )
    ):
        src = capture(core, ctx, text, key=f"TEST-neg-pred/sibling-ok-{index}")
        prop = _positioned(
            src, text, kind="decision", subject="TEST-project", predicate=predicate, value=value, valid_from=None
        )
        verdicts = prepare_support(
            envelope(prop),
            (src,),
            lambda m, **kw: _verdict(
                m,
                extra=dict(attribution="author", polarity="affirmative", scope="durable", act="decision", timing="now"),
            ),
        )
        with using_support(verdicts):
            assert accept(core, ctx, prop).items[0].state == "active", text

    # A dropped negation is refused when the judge calls it unsupported, when the claim read alone denies nothing, when
    # that reading names words the claim does not hold, and by the offline fallback.
    blocked_cases = (
        ("TEST-项目不同环境配色不要用蓝色。", "TEST-项目", "不同环境配色", "蓝色"),
        ("TEST-交付件一律不能带内部代号和本机路径。", "TEST-交付件", "内容限制", "内部代号和本机路径"),
        ("TEST-展架材质不要用不锈钢。", "TEST-展架", "材质", "不锈钢"),
        ("TEST-API non-prod theme must not use blue.", "TEST-API", "non-prod theme", "blue"),
        ("TEST-endpoint is not forbidden.", "TEST-endpoint", "status", "forbidden"),
    )
    for index, (text, subject, predicate, value) in enumerate(blocked_cases):
        src = capture(core, ctx, text, key=f"TEST-neg-pred/bad-{index}")
        prop = _positioned(
            src, text, kind="constraint", subject=subject, predicate=predicate, value=value, valid_from=None
        )
        traits = dict(attribution="author", polarity="negative", scope="durable", act="constraint", timing="now")
        for support, answered, reason in (
            ("unsupported", None, "evidence_support_unsupported"),
            ("supported", None, "negation_not_preserved"),
            ("supported", "must not", "negation_not_preserved"),
        ):
            verdicts = prepare_support(
                envelope(prop),
                (src,),
                lambda m, support=support, answered=answered, extra=traits, **kw: (
                    stance_reply(m, answered) or _verdict(m, support=support, extra=extra)
                ),
            )
            with core.storage.read(ctx) as tx:
                roots = tx.claims.roots((f"{src.ref}@{src.revision}",))
            with using_support(verdicts):
                assert accept(core, ctx, prop).items[0].state == "proposed", (predicate, value, support)
                assert qualify(prop, roots).reason == reason, (predicate, value, support)
        with using_support(prepare_support(envelope(prop), (src,), None)):
            assert accept(core, ctx, prop).items[0].state == "proposed", ("offline", predicate, value)


def test_denials_are_read_again_without_their_source_in_one_request(app):
    core, ctx = app
    text = "TEST-样品间谢绝拍照，也谢绝饮食。TEST-样品间在二楼。"
    src = capture(core, ctx, text, key="TEST-alone/1")
    claims = [
        _positioned(src, quote, kind=kind, subject="TEST-样品间", predicate=predicate, value=value, valid_from=None)
        for quote, kind, predicate, value in (
            ("TEST-样品间谢绝拍照，也谢绝饮食。", "constraint", "参观规定", "谢绝拍照"),
            ("TEST-样品间谢绝拍照，也谢绝饮食。", "constraint", "饮食规定", "饮食"),
            ("TEST-样品间在二楼。", "fact", "位置", "二楼"),
        )
    ]
    traits = dict(attribution="author", scope="durable", act="constraint", timing="now")
    alone = []

    def judge(messages, *, reading="answer", **_kw):
        body = json.loads(messages[-1]["content"])
        if "items" not in body:
            polarity = "affirmative" if body["proposal"]["value_text"] == "二楼" else "negative"
            return _verdict(messages, extra=dict(traits, polarity=polarity))
        alone.append(messages)
        if reading == "timeout":
            late = TimeoutError()
            late.error_type = "timeout"
            raise late
        if reading == "garbled":
            return "no JSON"
        denials = {"谢绝拍照": "谢绝", "饮食": None}
        return json.dumps({"results": [dict(id=i["id"], denial=denials[i["value_text"]]) for i in body["items"]]})

    batch = dict(envelope(claims[0]), claim_proposals=claims)
    with using_support(prepare_support(batch, (src,), judge)):
        assert [accept(core, ctx, claim).items[0].state for claim in claims] == ["active", "proposed", "active"]
    assert len(alone) == 1
    request = json.dumps(alone[0], ensure_ascii=False)
    assert text not in request and "也谢绝饮食" not in request and "二楼" not in request

    # No answer is not a verdict: both denials wait for a retry, and the statement beside them is unaffected.
    for reading, state in (("timeout", "unavailable_transient"), ("garbled", "unavailable")):
        verdicts = prepare_support(batch, (src,), lambda m, how=reading, **kw: judge(m, reading=how, **kw))
        assert [verdict.state for verdict in verdicts] == [state, state, "supported"], reading

    alone.clear()
    prepare_support(dict(batch, claim_proposals=claims[2:]), (src,), judge)
    assert not alone


def test_a_limit_read_as_a_denial_is_kept_only_while_the_stored_fields_hold_it(app):
    core, ctx = app
    traits = dict(attribution="author", scope="durable", act="constraint", timing="now", polarity="negative")
    cases = (
        ("TEST-纸盒只能放 A4。", "TEST-纸盒", "只能放", "A4", "只能", "active"),
        (
            "TEST-badge printer only takes 54 mm rolls.",
            "TEST-badge printer",
            "only takes",
            "54 mm rolls",
            "only",
            "active",
        ),
        ("TEST-会議室は役員だけが使えます。", "TEST-会議室", "使える人", "役員だけ", "だけ", "active"),
        ("TEST-纸盒只能放 A4。", "TEST-纸盒", "放", "A4", None, "proposed"),
        # Wording the stored fields do not hold proves nothing.
        ("TEST-纸盒只能放 A4。", "TEST-纸盒", "放", "A4", "只能", "proposed"),
    )
    for index, (text, subject, predicate, value, limit, state) in enumerate(cases):
        src = capture(core, ctx, text, key=f"TEST-limit/{index}")
        prop = _positioned(
            src, text, kind="constraint", subject=subject, predicate=predicate, value=value, valid_from=None
        )
        verdicts = prepare_support(
            envelope(prop),
            (src,),
            lambda m, limit=limit, **_kw: stance_reply(m, limit) or _verdict(m, extra=traits),
        )
        with using_support(verdicts):
            assert accept(core, ctx, prop).items[0].state == state, (predicate, value, limit)


def test_pasted_fenced_blockquoted_and_support_window_boundaries(app):
    from scope_recall.core.semantic_proposals import _span_support_context

    core, ctx = app

    # A host paste stays blocked whatever the judge answers. A fence or a blockquote is formatting the writer may use
    # for their own text too, so there the judge's reading of who states it decides either way.
    blocked_sources = (
        (
            "<pasted_content>TEST-验样工位先查底纸厚度，再做抽检。</pasted_content>",
            "TEST-验样工位先查底纸厚度，再做抽检。",
            "procedure",
        ),
        ("```\nTEST-验样工位先查底纸厚度，再做抽检。\n```", "TEST-验样工位先查底纸厚度，再做抽检。", "procedure"),
        ("> TEST-验样工位先查底纸厚度，再做抽检。", "TEST-验样工位先查底纸厚度，再做抽检。", "procedure"),
        (
            "参考别人的配置示例：\n```yaml\n# sample config\nTEST-项目配色用深灰。\n```",
            "TEST-项目配色用深灰。",
            "decision",
        ),
        ("> TEST-项目配色用深灰。", "TEST-项目配色用深灰。", "decision"),
    )
    for index, (text, quote, kind) in enumerate(blocked_sources):
        src = capture(core, ctx, text, key=f"TEST-pasted-claim/{index}")
        extra = (
            dict(
                subject="TEST-验样工位",
                predicate="步骤",
                value="先查底纸厚度，再做抽检",
                procedure=dict(
                    conditions=[],
                    non_applicable=[],
                    method=["先查底纸厚度", "再做抽检"],
                    verification_basis="user_accepted",
                    counterexample_refs=[],
                ),
            )
            if kind == "procedure"
            else dict(subject="TEST-项目", predicate="配色", value="深灰")
        )
        prop = _positioned(src, quote, kind=kind, valid_from=None, **extra)
        for attribution in ("quoted_or_example", "author"):
            verdicts = prepare_support(
                envelope(prop),
                (src,),
                lambda m, act=kind, who=attribution, **kw: _verdict(
                    m, extra=dict(attribution=who, polarity="affirmative", scope="durable", act=act, timing="now")
                ),
            )
            kept = attribution == "author" and not text.startswith("<pasted_content>")
            with using_support(verdicts):
                state = accept(core, ctx, prop).items[0].state
            assert state == ("active" if kept else "proposed"), (attribution, text)

    # Inline third-party attribution is gated by 9-key attribution=third_party and by offline judge-free fallback.
    for index, text in enumerate(("同事说：TEST-项目配色用深灰。", "张三：TEST-项目配色用深灰。")):
        src = capture(core, ctx, text, key=f"TEST-third-party/{index}")
        prop = _positioned(
            src,
            "TEST-项目配色用深灰。",
            kind="decision",
            subject="TEST-项目",
            predicate="配色",
            value="深灰",
            valid_from=None,
        )
        verdicts = prepare_support(
            envelope(prop),
            (src,),
            lambda m, **kw: _verdict(
                m,
                extra=dict(
                    attribution="third_party", polarity="affirmative", scope="durable", act="decision", timing="now"
                ),
            ),
        )
        with using_support(verdicts):
            assert accept(core, ctx, prop).items[0].state == "proposed", text
        with using_support(prepare_support(envelope(prop), (src,), None)):
            assert accept(core, ctx, prop).items[0].state == "proposed", ("offline", text)

    # First-person preference under an ordinary colon heading binds via 9-key without speaker-label false positives.
    from dataclasses import replace

    from scope_recall.contracts import TrustedSourcePrincipal

    owner_ctx = replace(ctx, source_principal=TrustedSourcePrincipal("human", "verified", "principal:TEST-owner"))
    headed_pref = capture(core, owner_ctx, "周刊：我平时偏好深色主题。", key="TEST-valid-prefix/self-heading")
    headed_prop = _positioned(
        headed_pref,
        headed_pref.event["content"],
        kind="preference",
        subject="current_user",
        predicate="界面主题",
        value="深色主题",
        valid_from=None,
    )
    headed_verdicts = prepare_support(
        envelope(headed_prop),
        (headed_pref,),
        lambda m, **kw: _verdict(
            m, extra=dict(attribution="author", polarity="affirmative", scope="durable", act="preference", timing="now")
        ),
    )
    with using_support(headed_verdicts):
        saved = accept(core, owner_ctx, headed_prop).items[0]
        assert saved.state == "active"
        assert core.current_claim(owner_ctx, saved.ref).payload["subject"] == "principal:TEST-owner"

    # Valid authored prefixes stay active without heading-dictionary false positives.
    for index, (text, quote, subject, predicate, value) in enumerate(
        (
            (
                "Client: web-app\nTEST-project 数据库定为 PostgreSQL。",
                "TEST-project 数据库定为 PostgreSQL。",
                "TEST-project",
                "数据库",
                "PostgreSQL",
            ),
            (
                "From now on: TEST-project 数据库定为 PostgreSQL。",
                "From now on: TEST-project 数据库定为 PostgreSQL。",
                "TEST-project",
                "数据库",
                "PostgreSQL",
            ),
            (
                "By default: TEST-project 数据库定为 PostgreSQL。",
                "By default: TEST-project 数据库定为 PostgreSQL。",
                "TEST-project",
                "数据库",
                "PostgreSQL",
            ),
            (
                "theme: TEST-project 配色定为深灰。",
                "theme: TEST-project 配色定为深灰。",
                "TEST-project",
                "配色",
                "深灰",
            ),
            (
                "周刊：TEST-project 配色定为深灰。",
                "周刊：TEST-project 配色定为深灰。",
                "TEST-project",
                "配色",
                "深灰",
            ),
            (
                "转发地址：TEST-代理转发地址定为 10.0.0.5。",
                "转发地址：TEST-代理转发地址定为 10.0.0.5。",
                "TEST-代理",
                "转发地址",
                "10.0.0.5",
            ),
        )
    ):
        src = capture(core, ctx, text, key=f"TEST-valid-prefix/{index}")
        prop = _positioned(
            src, quote, kind="decision", subject=subject, predicate=predicate, value=value, valid_from=None
        )
        verdicts = prepare_support(
            envelope(prop),
            (src,),
            lambda m, **kw: _verdict(
                m,
                extra=dict(attribution="author", polarity="affirmative", scope="durable", act="decision", timing="now"),
            ),
        )
        with using_support(verdicts):
            assert accept(core, ctx, prop).items[0].state == "active", text

    # English sentence boundaries split cleanly in _span_support_context without exceeding the limit or leaking tails.
    long_intro = "Intro sentence " + ("word " * 120) + "end. "
    target = "TEST-service uses port 8443."
    trailing = " Trailing unrelated sentence."
    full = long_intro + target + trailing
    start = full.index(target)
    window = _span_support_context(full, {"quote": target, "start": start, "end": start + len(target)})
    assert target in window
    assert "Trailing unrelated" not in window
    assert len(window) <= len(target) + 420


def test_consolidation_prunes_hallucinated_entity_names_and_keeps_projection_clean(app):
    from scope_recall.core.worker_consolidation import build_consolidation_model, decode_consolidation_result

    core, ctx = app
    src = capture(
        core,
        ctx,
        "南坡戏院的舞台宽度尚未确定，南坡戏院的台口高度为六米。",
        key="TEST-hallucinated-entity-name/1",
    )
    raw = json.dumps(
        {
            "claim_proposals": [
                {
                    "kind": "fact",
                    "subject": "南坡戏院的台口高度",
                    "predicate": "为六米",
                    "value_text": "南坡戏院的台口高度为六米。",
                    "conditions": [],
                    "statement_kind": "assertion",
                    "valid_from": src.event["occurred_at"],
                    "valid_to": None,
                    "entity_type": "place",
                    "entity_names": ["南坡剧院", "南坡戏院"],
                    "evidence_spans": [
                        {
                            "source_ref": src.ref,
                            "source_revision": src.revision,
                            "quote": "南坡戏院的台口高度为六米。",
                        }
                    ],
                }
            ],
            "resume_proposals": [],
            "reference_proposals": [],
        },
        ensure_ascii=False,
    )
    rejected = []
    decoded = decode_consolidation_result(raw, (src,), rejected_items=rejected)
    assert decoded["claim_proposals"][0]["entity_names"] == ["南坡戏院"]

    class _ReplayPort:
        supports_batch_judge = True

        def __init__(self):
            self.calls = 0

        def propose(self, messages, *, remaining_seconds=30.0):
            self.calls += 1
            payload = json.loads(messages[-1]["content"])
            if "proposal" in payload and "sources" in payload:
                if "candidates" in payload and payload["candidates"]:
                    return json.dumps(
                        dict(
                            support="supported",
                            action="duplicate",
                            target_ref=payload["candidates"][0]["ref"],
                            target_revision=payload["candidates"][0]["revision"],
                        )
                    )
                return json.dumps(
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
                    )
                )
            return raw

    with core.storage.write(ctx) as tx:
        tx._check(write=True).execute("UPDATE work_items SET state='done' WHERE work_type='embed'")
    receipt = core.drain_worker(
        ctx,
        consolidation=build_consolidation_model(_ReplayPort()),
        max_items=8,
        remaining_seconds=30.0,
    )
    assert receipt.failed == 0
    with core.storage.read(ctx) as tx:
        row = (
            tx._check()
            .execute(
                "SELECT v.state, v.entity_resolved, v.payload_json FROM claims c "
                "JOIN claim_versions v ON v.claim_id=c.claim_id AND v.revision=c.current_revision"
            )
            .fetchone()
        )
    assert row["state"] == "active" and row["entity_resolved"] == 1
    assert json.loads(row["payload_json"])["entity_names"] == ["南坡戏院"]


def test_nine_key_strict_subject_binding_blocks_omitted_modifiers_and_hallucinations(app):
    from scope_recall.core.entity_resolution import entity_name_evidenced

    core, ctx = app
    lying_nine_key = lambda m, **kw: _verdict(  # noqa: E731
        m,
        extra=dict(attribution="author", polarity="affirmative", scope="durable", act="assertion", timing="now"),
    )

    # Exact verbatim subjects (and pure inline spaces between adjacent CJK/Kana characters) promote cleanly.
    verbatim_cases = (
        ("杉丘展馆的背板材质待定，白橡木只是备选之一。", "杉丘展馆的背板", "材质", "待定", ["杉丘展馆"]),
        ("南坡新戏院的舞台宽度是六米。", "南坡新戏院", "舞台宽度", "六米", ["南坡新戏院"]),
        ("棕榈厅 墙面材料 竹木，尚未敲定。", "棕榈厅墙面材料", "候选材料", "竹木，尚未敲定", ["棕榈厅"]),
        ("TEST-台 紙厚 3mm、ただし仮案です。", "TEST-台紙厚", "状态", "3mm、ただし仮案です", ["TEST-台"]),
        (
            "アトリエ南のレポートは日本語で提出してください。",
            "アトリエ南のレポート",
            "提出言語",
            "日本語",
            ["アトリエ南"],
        ),
    )
    for idx, (text, subject, predicate, value, entity_names) in enumerate(verbatim_cases):
        src = capture(core, ctx, text, key=f"TEST-strict-subject/ok-{idx}")
        prop = _positioned(src, text, kind="fact", subject=subject, predicate=predicate, value=value, valid_from=None)
        prop["entity_names"] = entity_names
        with using_support(prepare_support(envelope(prop), (src,), lying_nine_key)):
            accepted = accept(core, ctx, prop)
        assert accepted.items[0].state == "active"
        stored = core.current_claim(ctx, accepted.items[0].ref)
        assert entity_name_evidenced(stored, entity_names[0], sources=(src,)) is True

    # Dropping modifiers/connectors, crossing newlines/punctuation, or collapsing ASCII spaces stays blocked.
    dropped_or_altered = (
        ("南坡新戏院的舞台宽度是六米。", "南坡戏院", "舞台宽度", "六米"),
        ("南坡旧戏院的舞台宽度是五米。", "南坡戏院", "舞台宽度", "五米"),
        ("杉丘展馆和背板的报价尚未确认。", "杉丘展馆背板", "报价", "尚未确认"),
        ("杉丘展馆的背板材质待定，白橡木只是备选之一。", "杉丘展馆背板", "材质", "待定"),
        ("南坡戏院的舞台宽度尚未确定。", "南坡剧院", "舞台宽度", "尚未确定"),
        ("棕榈厅\n墙面材料 竹木，尚未敲定。", "棕榈厅墙面材料", "候选材料", "竹木，尚未敲定"),
        ("棕榈厅，墙面材料尚未敲定。", "棕榈厅墙面材料", "状态", "尚未敲定"),
        ("Harbor dashboard theme is dark.", "Harbordashboard", "theme", "dark"),
    )
    for idx, (text, subject, predicate, value) in enumerate(dropped_or_altered):
        src = capture(core, ctx, text, key=f"TEST-strict-subject/bad-{idx}")
        prop = _positioned(src, text, kind="fact", subject=subject, predicate=predicate, value=value, valid_from=None)
        with using_support(prepare_support(envelope(prop), (src,), lying_nine_key)):
            rejected = accept(core, ctx, prop).items[0]
        with core.storage.read(ctx) as tx:
            rejected_ver = tx.claims.version(rejected.ref, rejected.revision)
        assert (rejected_ver.state, rejected_ver.reason) == ("proposed", "subject_not_bound"), (text, subject)


def test_japanese_katakana_lexical_indexing_and_cross_session_recall(app):
    from dataclasses import replace

    from scope_recall.core.events import lexical_terms
    from scope_recall.core.recall_policy import query_has_specific_anchor
    from scope_recall.core.retrieval import AUTOMATIC_PACKET_BUDGET_UNITS

    assert {"アトリエ", "レポート"} <= set(lexical_terms("今後は、アトリエ南のレポートは日本語で提出してください。"))
    assert "アトリエ" in lexical_terms("ｱﾄﾘｴ南")
    assert "はどこですか" not in lexical_terms("デプロイ先はどこですか？")
    assert query_has_specific_anchor("デプロイ先はどこですか？", {}, 400_000) is True
    assert query_has_specific_anchor("デプロイ先はどこですか？", {"デプロイ": 3}, 400_000) is True
    assert query_has_specific_anchor("デプロイ先はどこですか？", {"デプロイ": 60_000}, 400_000) is False
    assert query_has_specific_anchor("今の進捗はどう？", {"進捗": 0}, 400_000) is False

    core, ctx = app
    text = "今後は、アトリエ南のレポートは日本語で提出してください。"
    src = capture(core, ctx, text, key="TEST-jp-katakana/1")
    prop = _positioned(
        src,
        text,
        kind="constraint",
        subject="アトリエ南のレポート",
        predicate="提出言語",
        value="アトリエ南のレポートは日本語で提出する",
        conditions=["今後は"],
        valid_from=src.event["occurred_at"],
    )
    verdicts = prepare_support(
        envelope(prop),
        (src,),
        lambda m, **kw: _verdict(
            m,
            extra=dict(attribution="author", polarity="affirmative", scope="durable", act="decision", timing="now"),
        ),
    )
    with using_support(verdicts):
        saved = accept(core, ctx, prop).items[0]
    assert saved.state == "active"

    query = "アトリエ南のレポートは何語で提出しますか？"
    other_session = replace(ctx, session_id="TEST-jp-katakana-recall-session")
    packet = core.recall_packet(
        other_session,
        {
            "protocol_version": "1.1",
            "request_id": "req-jp-katakana",
            "query": query,
            "mode": "current",
            "max_items": 8,
            "budget_tokens": AUTOMATIC_PACKET_BUDGET_UNITS,
        },
        deadline_seconds=15.0,
    )
    assert any(item.get("kind") == "claim" and "日本語" in str(item.get("content", "")) for item in packet["items"])


def test_japanese_katakana_legacy_unindexed_store_recalls_via_vectors(app, tmp_path):
    import hashlib
    import math
    from dataclasses import replace

    from scope_recall.core import CoreConfig, MemoryCore, lexical_index
    from scope_recall.core.events import lexical_terms
    from scope_recall.core.recall_policy import RecallPolicy, query_has_specific_anchor
    from scope_recall.core.retrieval import AUTOMATIC_PACKET_BUDGET_UNITS
    from scope_recall.runtime.vector_port import VectorEmbedPort, VectorPort
    from scope_recall.vector.sqlite_store import SQLiteVectorStore

    core, ctx = app
    text = "今後は、アトリエ南のレポートは日本語で提出してください。"
    src = capture(core, ctx, text, key="TEST-jp-katakana-legacy/1")
    dims = 64
    space = hashlib.sha256(b"test-jp-katakana-legacy-vec").hexdigest()

    class LocalEmbedder:
        def _vec(self, raw: str) -> list[float]:
            out = [0.0] * dims
            for token in lexical_terms(raw):
                idx = int.from_bytes(hashlib.sha256(token.encode("utf-8")).digest()[:4], "little") % dims
                out[idx] += 1.0
            norm = math.sqrt(sum(v * v for v in out)) or 1.0
            return [v / norm for v in out]

        def embed_source(self, source, remaining_seconds=1.0):
            return self._vec(source.event.get("content") or "")

        def embed_text(self, raw, remaining_seconds=1.0):
            return self._vec(raw)

        def embed_query(self, raw, remaining_seconds=1.0):
            return self._vec(raw)

    companion = SQLiteVectorStore(tmp_path / "jp_vectors.sqlite3", table_name="jp_vec", dimensions=dims)
    companion.open()
    try:
        embedder = LocalEmbedder()
        embed_port = VectorEmbedPort(
            companion,
            embedder,
            agent_id=ctx.binding.agent_id,
            installation_id=ctx.binding.installation_id,
            embedding_space=space,
        )
        vec_port = VectorPort(companion, embedder, expected_embedding_space=space)
        vcore = MemoryCore(
            CoreConfig(ctx.binding),
            clock=core.clock,
            vectors=vec_port,
            retrieval_policy=RecallPolicy(vector_threshold=0.25, embedding_space_id=space),
        )
        bg = capture(vcore, ctx, "背景記録 0 は通常運用のログです。", key="TEST-jp-bg/0")
        vcore.drain_worker(ctx, owner_id="jp-worker", embed=embed_port, max_items=20, remaining_seconds=30)

        with vcore.storage.write(ctx) as tx:
            conn = tx._check(write=True)
            # Bulk-clone >2,048 background rows so corpus_size exceeds VECTOR_CALIBRATION_CORPUS_SIZE (2,048)
            # and exercises the mature extreme-value vector margin in end-to-end mode="auto" recall.
            cols = [r[1] for r in conn.execute("PRAGMA table_info(source_events)") if r[1] != "source_id"]
            template = dict(
                zip(
                    cols,
                    conn.execute(f"SELECT {','.join(cols)} FROM source_events WHERE event_id=?", (bg.ref,)).fetchone(),
                    strict=True,
                )
            )
            placeholders = ",".join("?" for _ in cols)
            rows = []
            for idx in range(1, 2060):
                row = dict(
                    template,
                    event_id=f"event-jp-bulk-{idx:04d}",
                    source_event_key=f"TEST-jp-bg/{idx}",
                    source_group_key=f"TEST-jp-bg/{idx}",
                )
                rows.append(tuple(row[c] for c in cols))
            conn.executemany(f"INSERT INTO source_events({','.join(cols)}) VALUES ({placeholders})", rows)
            total_docs = conn.execute("SELECT COUNT(*) FROM source_events").fetchone()[0]
            assert total_docs > 2048

            sid = lexical_index.source_id(conn, src.ref, src.revision)
            assert sid is not None
            legacy_terms = [t for t in lexical_terms(text) if t not in {"アトリエ", "レポート"}]
            lexical_index.unindex_beyond(conn, sid, keep=legacy_terms)
            conn.execute("DELETE FROM lexical_terms WHERE term IN ('アトリエ', 'レポート')")
            df = lexical_index.document_frequency(conn, ("アトリエ", "レポート"))
        assert df == {}
        pure_katakana_query = "アトリエのレポートは？"
        assert query_has_specific_anchor(pure_katakana_query, df, total_docs) is True

        for mode in ("current", "auto"):
            unreindexed = vcore.recall_packet(
                replace(ctx, session_id=f"TEST-jp-katakana-unreindexed-{mode}"),
                {
                    "protocol_version": "1.1",
                    "request_id": f"req-jp-katakana-unreindexed-{mode}",
                    "query": pure_katakana_query,
                    "mode": mode,
                    "max_items": 8,
                    "budget_tokens": AUTOMATIC_PACKET_BUDGET_UNITS,
                },
                deadline_seconds=15.0,
            )
            assert any("日本語" in str(item.get("content", "")) for item in unreindexed["items"]), mode
    finally:
        companion.close()


def test_offline_preference_rejects_unproved_predicates_without_judge(app):
    from dataclasses import replace

    from scope_recall.contracts import TrustedSourcePrincipal

    core, ctx = app
    owner = replace(ctx, source_principal=TrustedSourcePrincipal("human", "verified", "principal:TEST-owner"))

    # Without a semantic judge, mismatched/unproved preference predicates must never become active.
    mismatched = (
        ("我喜欢喝黑咖啡。", "最讨厌的饮料", "黑咖啡"),
        ("我上班喜欢坐地铁。", "周末出游喜欢", "坐地铁"),
        ("我写后端喜欢用 Python。", "前端开发语言", "Python"),
    )
    for idx, (text, predicate, value) in enumerate(mismatched):
        src = capture(core, owner, text, key=f"TEST-pref-offline/bad-{idx}")
        prop = _positioned(
            src,
            text,
            kind="preference",
            subject="user",
            predicate=predicate,
            value=value,
            valid_from=src.event["occurred_at"],
        )
        offline_verdicts = prepare_support(envelope(prop), (src,), None)
        assert [v.state for v in offline_verdicts] == ["unavailable"]
        with using_support(offline_verdicts):
            assert accept(core, owner, prop).items[0].state == "proposed", (text, predicate)

    # With a configured 9-key reviewer, truthful preferences promote while dissent/error fail closed.
    src_ok = capture(core, owner, "我写后端喜欢用 Python。", key="TEST-pref-offline/ok")
    prop_ok = _positioned(
        src_ok,
        "我写后端喜欢用 Python。",
        kind="preference",
        subject="user",
        predicate="后端开发语言",
        value="Python",
        valid_from=src_ok.event["occurred_at"],
    )
    judged_ok = prepare_support(
        envelope(prop_ok),
        (src_ok,),
        lambda m, **kw: _verdict(
            m,
            extra=dict(attribution="author", polarity="affirmative", scope="durable", act="preference", timing="now"),
        ),
    )
    with using_support(judged_ok):
        saved = accept(core, owner, prop_ok).items[0]
    assert saved.state == "active"
    assert core.current_claim(owner, saved.ref).payload["subject"] == "principal:TEST-owner"

    for bad_judge in (
        lambda m, **kw: _verdict(m, support="unsupported"),
        lambda *_a, **_kw: "{bad-json",
    ):
        with using_support(prepare_support(envelope(prop_ok), (src_ok,), bad_judge)):
            assert accept(core, owner, prop_ok).items[0].state == "proposed"


def test_mixed_source_proposals_never_bypass_configured_judge(app):
    core, ctx = app
    ok_9key = dict(attribution="author", polarity="affirmative", scope="durable", act="assertion", timing="now")
    unknown_9key = dict(
        attribution="author", polarity="affirmative", scope="durable", act="assertion", timing="unknown"
    )

    def build_mixed(h_src, h_text: str, e_src, e_text: str, idx: int):
        base = _positioned(
            h_src,
            h_text,
            kind="fact",
            subject=f"TEST-project-{idx}",
            predicate="配色",
            value="蓝色",
            valid_from=h_src.event["occurred_at"],
        )
        base["evidence_spans"].append(
            {
                "source_ref": e_src.ref,
                "source_revision": e_src.revision,
                "quote": e_text,
                "start": 0,
                "end": len(e_text),
            }
        )
        return base

    for extra_origin in ("tool_observation", "assistant_visible"):
        for idx, bad_judge in enumerate(
            (
                lambda m, **kw: _verdict(m, support="unsupported", extra=ok_9key),
                lambda m, **kw: _verdict(m, support="supported", extra=unknown_9key),
                lambda *_a, **_kw: "{corrupt-json",
                lambda *_a, **_kw: (_ for _ in ()).throw(TimeoutError("judge timed out")),
            )
        ):
            human_text = f"TEST-project-{idx} 配色 蓝色。"
            extra_text = f"日志确认 ({extra_origin})：TEST-project-{idx} 配色 蓝色。"
            human_src = capture(core, ctx, human_text, key=f"TEST-mixed/{extra_origin}/human/{idx}")
            extra_src = capture(
                core,
                ctx,
                extra_text,
                origin=extra_origin,
                key=f"TEST-mixed/{extra_origin}/extra/{idx}",
            )
            mixed_prop = build_mixed(human_src, human_text, extra_src, extra_text, idx)
            verdicts = prepare_support(envelope(mixed_prop), (human_src, extra_src), bad_judge)
            with using_support(verdicts):
                saved = accept(core, ctx, mixed_prop).items[0]
            assert saved.state == "proposed", (extra_origin, idx)

        if extra_origin == "tool_observation":
            ok_h_text = "TEST-project-99 配色 蓝色。"
            ok_e_text = "日志确认 (tool_observation)：TEST-project-99 配色 蓝色。"
            ok_h_src = capture(core, ctx, ok_h_text, key="TEST-mixed/tool_observation/human/99")
            ok_e_src = capture(
                core, ctx, ok_e_text, origin="tool_observation", key="TEST-mixed/tool_observation/extra/99"
            )
            ok_prop = build_mixed(ok_h_src, ok_h_text, ok_e_src, ok_e_text, 99)
            ok_verdicts = prepare_support(
                envelope(ok_prop), (ok_h_src, ok_e_src), lambda m, **kw: _verdict(m, extra=ok_9key)
            )
            with using_support(ok_verdicts):
                ok_saved = accept(core, ctx, ok_prop).items[0]
                assert (ok_saved.state, core.claim_history(ctx, ok_saved.ref)[-1].reason) == (
                    "active",
                    "normalized_evidence_supported",
                )

    ack_src = capture(core, ctx, "收到。", key="TEST-mixed/auth/human")
    asst_text = "建议把 TEST-混源展台 的 默认材质 设为 胡桃木。"
    asst_src = capture(core, ctx, asst_text, origin="assistant_visible", key="TEST-mixed/auth/asst")
    asst_prop = _positioned(
        asst_src,
        asst_text,
        kind="decision",
        subject="TEST-混源展台",
        predicate="默认材质",
        value="胡桃木",
        valid_from=asst_src.event["occurred_at"],
    )
    asst_prop["evidence_spans"].append(
        {"source_ref": ack_src.ref, "source_revision": ack_src.revision, "quote": "收到。", "start": 0, "end": 3}
    )
    dec_9key = dict(attribution="author", polarity="affirmative", scope="durable", act="decision", timing="now")
    with using_support(
        prepare_support(envelope(asst_prop), (ack_src, asst_src), lambda m, **kw: _verdict(m, extra=dec_9key))
    ):
        assert accept(core, ctx, asst_prop).items[0].state == "proposed"


def test_nine_key_future_and_past_timing_require_directional_interval_consistency(app):
    core, ctx = app
    core.clock.now = "2026-09-01T10:00:00Z"

    fut_text = "下个月开始，TEST-周报改用英文。"
    fut_src = capture(core, ctx, fut_text, when="2026-09-01T10:00:00Z", key="TEST-time-dir/fut-bad")
    fut_bad = _positioned(
        fut_src,
        fut_text,
        kind="decision",
        subject="TEST-周报",
        predicate="语言",
        value="英文",
        valid_from="2026-09-01T10:00:00Z",
    )
    fut_9key = dict(attribution="author", polarity="affirmative", scope="durable", act="decision", timing="future")
    with using_support(prepare_support(envelope(fut_bad), (fut_src,), lambda m, **kw: _verdict(m, extra=fut_9key))):
        saved_bad = accept(core, ctx, fut_bad).items[0]
    assert saved_bad.state == "proposed"
    assert core.claim_history(ctx, saved_bad.ref)[-1].reason == "future_start_unknown"
    core.clock.now = "2026-09-06T10:00:00Z"
    assert core.current_claim(ctx, saved_bad.ref) is None

    core.clock.now = "2026-09-01T10:00:00Z"
    sched_text = "从 2026-10-01 开始，TEST-月报改用法文。"
    sched_src = capture(core, ctx, sched_text, when="2026-09-01T10:00:00Z", key="TEST-time-dir/fut-ok")
    sched_prop = _positioned(
        sched_src,
        sched_text,
        kind="decision",
        subject="TEST-月报",
        predicate="语言",
        value="法文",
        valid_from="2026-10-01T00:00:00Z",
    )
    with using_support(
        prepare_support(envelope(sched_prop), (sched_src,), lambda m, **kw: _verdict(m, extra=fut_9key))
    ):
        saved_sched = accept(core, ctx, sched_prop).items[0]
    assert saved_sched.state == "active"
    core.clock.now = "2026-09-06T10:00:00Z"
    assert core.current_claim(ctx, saved_sched.ref) is None
    core.clock.now = "2026-10-02T00:00:00Z"
    assert core.current_claim(ctx, saved_sched.ref).payload["value_text"] == "法文"

    core.clock.now = "2026-09-01T10:00:00Z"
    past_text = "2020-01-01 那年 TEST-归档库 使用 MySQL。"
    past_src = capture(core, ctx, past_text, when="2026-09-01T10:00:00Z", key="TEST-time-dir/past-no-end")
    past_9key = dict(attribution="author", polarity="affirmative", scope="durable", act="assertion", timing="past")

    past_copied_start = _positioned(
        past_src,
        past_text,
        kind="fact",
        subject="TEST-归档库",
        predicate="数据库",
        value="MySQL",
        valid_from="2026-09-01T10:00:00Z",
    )
    with using_support(
        prepare_support(envelope(past_copied_start), (past_src,), lambda m, **kw: _verdict(m, extra=past_9key))
    ):
        saved_copied = accept(core, ctx, past_copied_start).items[0]
    assert (saved_copied.state, core.claim_history(ctx, saved_copied.ref)[-1].reason) == (
        "proposed",
        "historical_start_unknown",
    )

    past_open_end = _positioned(
        past_src,
        past_text,
        kind="fact",
        subject="TEST-归档库",
        predicate="引擎",
        value="MySQL",
        valid_from="2020-01-01T00:00:00Z",
        valid_to=None,
    )
    with using_support(
        prepare_support(envelope(past_open_end), (past_src,), lambda m, **kw: _verdict(m, extra=past_9key))
    ):
        saved_open = accept(core, ctx, past_open_end).items[0]
    assert (saved_open.state, core.claim_history(ctx, saved_open.ref)[-1].reason) == (
        "proposed",
        "temporal_scope_unknown",
    )
    core.clock.now = "2026-09-06T10:00:00Z"
    assert core.current_claim(ctx, saved_open.ref) is None

    core.clock.now = "2026-09-01T10:00:00Z"
    closed_text = "2020-01-01 至 2021-01-01 期间，TEST-归档库 主库 使用 MySQL。"
    closed_src = capture(core, ctx, closed_text, when="2026-09-01T10:00:00Z", key="TEST-time-dir/past-closed")
    past_closed = _positioned(
        closed_src,
        closed_text,
        kind="fact",
        subject="TEST-归档库",
        predicate="主库",
        value="MySQL",
        valid_from="2020-01-01T00:00:00Z",
        valid_to="2021-01-01T00:00:00Z",
    )
    with using_support(
        prepare_support(envelope(past_closed), (closed_src,), lambda m, **kw: _verdict(m, extra=past_9key))
    ):
        saved_closed = accept(core, ctx, past_closed).items[0]
    assert saved_closed.state == "active"
    core.clock.now = "2026-09-06T10:00:00Z"
    assert core.current_claim(ctx, saved_closed.ref) is None


def test_support_judge_is_not_called_when_budget_expires_before_outbound_call(app):
    from scope_recall.core.semantic_proposals import prepare_publication

    core, ctx = app

    class SteppingClock:
        def __init__(self, base_clock, values: list[float]):
            self._base = base_clock
            self._values = list(values)
            self._last = values[-1]

        def __getattr__(self, name: str):
            return getattr(self._base, name)

        def monotonic(self) -> float:
            return self._values.pop(0) if self._values else self._last

    b_text = "TEST-预算台 的 宽度 为 六米，高度 为 三米。"
    b_src = capture(core, ctx, b_text, key="TEST-budget/batch")
    p1 = _positioned(b_src, b_text, kind="fact", subject="TEST-预算台", predicate="宽度", value="六米")
    p2 = _positioned(b_src, b_text, kind="fact", subject="TEST-预算台", predicate="高度", value="三米")
    calls = 0

    def counting_judge(*_a, **_kw):
        nonlocal calls
        calls += 1
        return "{}"

    batch_clock = SteppingClock(core.clock, [0.0, 0.2, 1.5, 1.5])
    batch_verdicts = prepare_publication(
        core.storage,
        ctx,
        {"claim_proposals": [p1, p2]},
        (b_src,),
        counting_judge,
        batch_judge=counting_judge,
        remaining_seconds=1.0,
        clock=batch_clock,
    )
    assert calls == 0
    assert all(v.judge_attempted and v.state.startswith("unavailable") for v in batch_verdicts)
    with using_support(batch_verdicts):
        res = accept(core, ctx, p1, p2)
    assert [item.state for item in res.items] == ["proposed", "proposed"]

    single_clock = SteppingClock(core.clock, [0.0, 0.2, 1.5, 1.5])
    single_verdicts = prepare_publication(
        core.storage,
        ctx,
        envelope(p1),
        (b_src,),
        counting_judge,
        remaining_seconds=1.0,
        clock=single_clock,
    )
    assert calls == 0
    assert single_verdicts[0].judge_attempted and single_verdicts[0].state.startswith("unavailable")
    with using_support(single_verdicts):
        assert accept(core, ctx, p1).items[0].state == "proposed"


def test_mixed_human_and_assistant_non_fact_kinds_never_lose_verdict(app):
    core, ctx = app
    unknown_9key = dict(attribution="author", polarity="affirmative", scope="durable", act="decision", timing="unknown")

    for kind in ("decision", "preference", "constraint"):
        for idx, bad_judge in enumerate(
            (
                lambda m, **kw: _verdict(m, support="uncertain"),
                lambda m, **kw: _verdict(m, support="supported", extra=unknown_9key),
                lambda *_a, **_kw: "{corrupt-json",
                lambda *_a, **_kw: (_ for _ in ()).throw(TimeoutError("judge timed out")),
            )
        ):
            h_text = f"TEST-{kind}-{idx} 配色 蓝色。"
            a_text = f"已记录：TEST-{kind}-{idx} 配色 蓝色。"
            h_src = capture(core, ctx, h_text, key=f"TEST-mixed-nf/{kind}/h/{idx}")
            a_src = capture(core, ctx, a_text, origin="assistant_visible", key=f"TEST-mixed-nf/{kind}/a/{idx}")
            prop = _positioned(
                h_src,
                h_text,
                kind=kind,
                subject=f"TEST-{kind}-{idx}",
                predicate="配色",
                value="蓝色",
                valid_from=h_src.event["occurred_at"],
            )
            prop["evidence_spans"].append(
                {
                    "source_ref": a_src.ref,
                    "source_revision": a_src.revision,
                    "quote": a_text,
                    "start": 0,
                    "end": len(a_text),
                }
            )
            verdicts = prepare_support(envelope(prop), (h_src, a_src), bad_judge)
            with using_support(verdicts):
                saved = accept(core, ctx, prop).items[0]
            assert saved.state == "proposed", (kind, idx)

    # Mismatched/missing verdict inside an active using_support scope must also fail closed.
    t_text = "TEST-unmatched 配色 蓝色。"
    t_src = capture(core, ctx, t_text, key="TEST-mixed-nf/unmatched")
    t_prop = _positioned(t_src, t_text, kind="decision", subject="TEST-unmatched", predicate="配色", value="蓝色")
    with using_support(()):
        assert accept(core, ctx, t_prop).items[0].state == "proposed"


def test_nine_key_unknown_source_time_blocks_unverifiable_past_and_future_intervals(app):
    core, ctx = app
    core.clock.now = "2026-09-06T10:00:00Z"

    past_text = "2026-01-01 至 2027-01-01 期间，TEST-未知时间库 主库 使用 MySQL。"
    past_src = capture(core, ctx, past_text, when=None, key="TEST-time-unk/past")
    past_prop = _positioned(
        past_src,
        past_text,
        kind="fact",
        subject="TEST-未知时间库",
        predicate="主库",
        value="MySQL",
        valid_from="2026-01-01T00:00:00Z",
        valid_to="2027-01-01T00:00:00Z",
    )
    past_9key = dict(attribution="author", polarity="affirmative", scope="durable", act="assertion", timing="past")
    with using_support(prepare_support(envelope(past_prop), (past_src,), lambda m, **kw: _verdict(m, extra=past_9key))):
        saved_past = accept(core, ctx, past_prop).items[0]
    assert (saved_past.state, core.claim_history(ctx, saved_past.ref)[-1].reason) == (
        "proposed",
        "historical_start_unknown",
    )
    assert core.current_claim(ctx, saved_past.ref) is None

    fut_text = "2027-01-01 起，TEST-未知时间周报 改用 英文。"
    fut_src = capture(core, ctx, fut_text, when=None, key="TEST-time-unk/fut")
    fut_prop = _positioned(
        fut_src,
        fut_text,
        kind="decision",
        subject="TEST-未知时间周报",
        predicate="语言",
        value="英文",
        valid_from="2027-01-01T00:00:00Z",
    )
    fut_9key = dict(attribution="author", polarity="affirmative", scope="durable", act="decision", timing="future")
    with using_support(prepare_support(envelope(fut_prop), (fut_src,), lambda m, **kw: _verdict(m, extra=fut_9key))):
        saved_fut = accept(core, ctx, fut_prop).items[0]
    assert (saved_fut.state, core.claim_history(ctx, saved_fut.ref)[-1].reason) == (
        "proposed",
        "future_start_unknown",
    )
    assert core.current_claim(ctx, saved_fut.ref) is None


def test_japanese_katakana_legacy_auto_vector_admission_over_large_corpus():
    from types import SimpleNamespace

    from scope_recall.core.recall_policy import RecallPolicy, extreme_value_vector_margin

    corpus_size = 3000
    base = 0.25
    margin = extreme_value_vector_margin(corpus_size)
    assert margin > 0.0
    policy = RecallPolicy(vector_threshold=base, auto_vector_threshold=base)
    query = "アトリエのレポートは？"

    strong_event = SimpleNamespace(kind="event", vector_score=base + margin + 0.02, matched_query_terms=())
    weak_event = SimpleNamespace(kind="event", vector_score=base + margin * 0.5, matched_query_terms=())
    # Legacy unindexed store (df={}): strong Katakana vector hit passes auto admission, weak hit stays rejected.
    assert policy._vector_automatic_admission(strong_event, query, term_frequencies={}, corpus_size=corpus_size) is True
    assert policy._vector_automatic_admission(weak_event, query, term_frequencies={}, corpus_size=corpus_size) is False
    # Once reindexed with ubiquitous Katakana (df=900/3000), unanchored event no longer gets legacy fallback.
    ubiquitous_df = {"アトリエ": 900, "レポート": 900}
    assert (
        policy._vector_automatic_admission(strong_event, query, term_frequencies=ubiquitous_df, corpus_size=corpus_size)
        is False
    )


def _oversized_claim_port(src, *, goal_text, claim_a, claim_b, batch_mode, reverse_order, with_resume):
    from scope_recall.core.episodes import source_watermark

    refs = [f"{src.ref}@{src.revision}"]
    nine_key = dict(
        support="supported",
        action="new",
        target_ref=None,
        target_revision=None,
        attribution="author",
        polarity="affirmative",
        scope="durable",
        act="assertion",
        timing="now",
    )

    class _Port:
        supports_batch_judge = batch_mode

        def __init__(self):
            self.extract_pages = 0
            self.judge_calls = 0

        def propose(self, messages, *, remaining_seconds=30.0):
            payload = json.loads(messages[-1]["content"])
            if "items" in payload and "sources" in payload:
                self.judge_calls += 1
                return json.dumps({"results": [{"id": item["id"], **nine_key} for item in payload["items"]]})
            if "proposal" in payload and "sources" in payload:
                self.judge_calls += 1
                return json.dumps(nine_key)
            self.extract_pages += 1
            page_text = payload["sources"][0]["content"]
            claims_out = []
            if claim_a in page_text:
                claims_out.append(
                    draft(
                        src,
                        "仓库A",
                        predicate="存放地点",
                        evidence_spans=[dict(source_ref=src.ref, source_revision=src.revision, quote=claim_a)],
                    )
                )
            if claim_b in page_text:
                claims_out.append(
                    draft(
                        src,
                        "蓝色",
                        predicate="配色",
                        evidence_spans=[dict(source_ref=src.ref, source_revision=src.revision, quote=claim_b)],
                    )
                )
            if reverse_order:
                claims_out.reverse()
            resumes_out = (
                [
                    dict(
                        episode_ref=None,
                        goal=dict(text=goal_text, evidence_refs=refs),
                        decisions=[],
                        verified_progress=[],
                        open_items=[],
                        blockers=[],
                        next_step=None,
                        next_step_basis="unknown",
                        artifact_refs=[],
                        source_watermark=source_watermark(refs),
                        evidence_refs=refs,
                    )
                ]
                if (with_resume and self.extract_pages == 1)
                else []
            )
            return json.dumps(
                dict(
                    protocol_version="1.1",
                    source_refs=refs,
                    claim_proposals=claims_out,
                    resume_proposals=resumes_out,
                    reference_proposals=[],
                ),
                ensure_ascii=False,
            )

    return _Port()


@pytest.mark.parametrize(
    "batch_mode,reverse_order,with_resume",
    [
        (True, False, True),
        (False, False, True),
        (False, True, False),
        (True, True, False),
    ],
)
def test_oversized_claim_sentence_isolates_budget_refusal_and_publishes_sibling_claims(
    app, batch_mode, reverse_order, with_resume
):
    import sqlite3

    from scope_recall.core import CoreConfig, MemoryCore
    from scope_recall.core.worker_consolidation import build_consolidation_model

    core, ctx = app
    goal_text = "请逐项核对以下库存"
    claim_a = "TEST-project 存放地点 仓库A。"
    claim_b = "TEST-project 配色 蓝色。"
    long_list = "，".join(f"物料{i:04d}数量10" for i in range(1600))
    full_text = f"{goal_text}，{long_list}，{claim_a}\n{claim_b}"
    assert len(full_text.encode("utf-8")) > 32000
    src = capture(core, ctx, full_text, key=f"TEST-over-claim-{batch_mode}-{reverse_order}-{with_resume}")

    with core.storage.write(ctx) as tx:
        tx._check(write=True).execute("UPDATE work_items SET state='done' WHERE work_type='embed'")

    port = _oversized_claim_port(
        src,
        goal_text=goal_text,
        claim_a=claim_a,
        claim_b=claim_b,
        batch_mode=batch_mode,
        reverse_order=reverse_order,
        with_resume=with_resume,
    )
    active_core = core
    sec = 10
    for turn in range(25):
        core.clock.now = f"2026-09-06T12:{sec // 60:02d}:{sec % 60:02d}Z"
        sec += 10
        step = active_core.drain_worker(
            ctx, consolidation=build_consolidation_model(port), max_items=1, remaining_seconds=30.0
        )
        assert step.failed == 0 and step.retried == 0
        if turn == 0:
            active_core = MemoryCore(CoreConfig(ctx.binding), clock=core.clock)
        if step.deferred == 0:
            break

    assert port.extract_pages >= 2 and port.judge_calls == 1
    with contextlib.closing(sqlite3.connect(core.storage.path)) as db:
        (work_row,) = db.execute(
            "SELECT state,consolidation_offset FROM work_items WHERE work_type='consolidate' AND subject_ref=?",
            (src.ref,),
        ).fetchall()
        assert work_row == ("done", len(full_text))
        assert db.execute("SELECT COUNT(*) FROM consolidation_fragments").fetchone()[0] == 0
        claim_rows = [
            (json.loads(p)["value_text"], state)
            for p, state in db.execute("SELECT payload_json,state FROM claim_versions")
        ]
        assert claim_rows == [("蓝色", "active")]
        errors = db.execute("SELECT stage,error_code,error_field FROM work_error_details").fetchall()
        (outcome,) = db.execute("SELECT disposition,detail FROM consolidation_outcomes").fetchall()
    assert ("claim", "DERIVATION_INVALID", "support_input_budget") in errors
    if with_resume:
        assert ("summary", "DERIVATION_INVALID", "resume_support_input_budget") in errors
    assert outcome[0] == "partial" and "support_input_budget" in outcome[1]


@pytest.mark.parametrize("batch_mode,with_sibling", [(False, True), (True, True), (False, False), (True, False)])
def test_serialized_claim_message_budget_overrun_isolates_single_and_batch_paths(
    app, monkeypatch, batch_mode, with_sibling
):
    import sqlite3

    from scope_recall.core import semantic_proposals, support_batch
    from scope_recall.core.worker_consolidation import build_consolidation_model

    core, ctx = app
    claim_a = "TEST-project 存放地点 仓库A。"
    claim_b = "TEST-project 配色 蓝色。"
    src = capture(core, ctx, f"{claim_a}\n{claim_b}", key=f"TEST-msg-budget-{batch_mode}-{with_sibling}")

    real_req = support_batch.support_request_messages

    def fail_claim_a(body, *, extra_rule, budget, memory_instruction=None, derived=False):
        if "items" in body and any(item["proposal"]["value_text"] == "仓库A" for item in body["items"]):
            raise ContractError("INPUT_INVALID", "support_input_budget")
        if "proposal" in body and body["proposal"]["value_text"] == "仓库A":
            raise ContractError("INPUT_INVALID", "support_input_budget")
        return real_req(
            body, extra_rule=extra_rule, budget=budget, memory_instruction=memory_instruction, derived=derived
        )

    monkeypatch.setattr(support_batch, "support_request_messages", fail_claim_a)
    monkeypatch.setattr(semantic_proposals, "support_request_messages", fail_claim_a)

    port = _oversized_claim_port(
        src,
        goal_text="",
        claim_a=claim_a,
        claim_b=claim_b if with_sibling else "__MISSING__",
        batch_mode=batch_mode,
        reverse_order=False,
        with_resume=False,
    )
    with core.storage.write(ctx) as tx:
        tx._check(write=True).execute("UPDATE work_items SET state='done' WHERE work_type='embed'")

    receipt = core.drain_worker(ctx, consolidation=build_consolidation_model(port), max_items=1, remaining_seconds=30.0)
    assert receipt.completed == 1 and receipt.failed == 0 and receipt.retried == 0
    with contextlib.closing(sqlite3.connect(core.storage.path)) as db:
        claim_rows = [
            (json.loads(p)["value_text"], state)
            for p, state in db.execute("SELECT payload_json,state FROM claim_versions")
        ]
        errors = db.execute("SELECT stage,error_code,error_field FROM work_error_details").fetchall()
        (outcome,) = db.execute("SELECT disposition,detail FROM consolidation_outcomes").fetchall()
    assert claim_rows == ([("蓝色", "active")] if with_sibling else [])
    assert errors == [("claim", "DERIVATION_INVALID", "support_input_budget")]
    assert outcome == ("partial", "support_input_budget")


@pytest.mark.parametrize("overrun_mode", ["window", "serialized"])
def test_direct_claim_unavailable_input_budget_stays_proposed_through_auto_review_until_new_evidence(
    app, monkeypatch, overrun_mode
):
    import sqlite3

    from scope_recall.core import CoreConfig, MemoryCore, semantic_proposals, support_batch
    from scope_recall.core.worker_consolidation import build_consolidation_model

    core, ctx = app
    claim_quote = "TEST-project 存放地点 仓库A。"
    if overrun_mode == "window":
        long_list = "，".join(f"物料{i:04d}数量10" for i in range(1600))
        text = f"请逐项核对以下库存，{long_list}，{claim_quote}"
        assert len(text.encode("utf-8")) > 32000
    else:
        text = claim_quote
        real_req = support_batch.support_request_messages

        def fail_serialized(body, *, extra_rule, budget, memory_instruction=None, derived=False):
            if any(s["source_ref"] == src.ref for s in body.get("sources") or () if s.get("content")):
                raise ContractError("INPUT_INVALID", "support_input_budget")
            return real_req(
                body, extra_rule=extra_rule, budget=budget, memory_instruction=memory_instruction, derived=derived
            )

        monkeypatch.setattr(support_batch, "support_request_messages", fail_serialized)
        monkeypatch.setattr(semantic_proposals, "support_request_messages", fail_serialized)

    src = capture(core, ctx, text, key=f"TEST-direct-budget-{overrun_mode}")
    prop = _positioned(src, claim_quote, kind="fact", subject="TEST-project", predicate="存放地点", value="仓库A")
    judge_calls = 0

    def nine_key_judge(*_a, **_kw):
        nonlocal judge_calls
        judge_calls += 1
        return json.dumps(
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
            )
        )

    verdicts = prepare_support(envelope(prop), (src,), nine_key_judge)
    assert judge_calls == 0 and verdicts[0].state == "unavailable_input_budget"
    with using_support(verdicts):
        saved = accept(core, ctx, prop).items[0]
    assert saved.state == "proposed"
    assert core.claim_history(ctx, saved.ref)[-1].reason == "evidence_support_input_budget"

    # Restart MemoryCore and run automatic candidate review with NO new evidence: must stay proposed.
    with core.storage.write(ctx) as tx:
        tx._check(write=True).execute("UPDATE work_items SET state='done' WHERE work_type IN ('consolidate','embed')")

    class _CandidatePort:
        def __init__(self, target_proposal):
            self.target_proposal = target_proposal
            self.eval_calls = 0
            self.support_calls = 0

        def propose(self, messages, *, remaining_seconds=30.0):
            tail = messages[-1]["content"]
            if not tail.startswith("candidate="):
                payload = json.loads(tail)
                if "proposal" in payload and "sources" in payload:
                    self.support_calls += 1
                    return nine_key_judge()
            self.eval_calls += 1
            refs = list(
                dict.fromkeys(
                    f"{s['source_ref']}@{s['source_revision']}" for s in self.target_proposal["evidence_spans"]
                )
            )
            return json.dumps(
                dict(
                    protocol_version="1.1",
                    source_refs=refs,
                    claim_proposals=[self.target_proposal],
                    resume_proposals=[],
                    reference_proposals=[],
                ),
                ensure_ascii=False,
            )

    restarted = MemoryCore(CoreConfig(ctx.binding), clock=core.clock)
    core.clock.now = "2026-09-06T12:05:00Z"
    echo_port = _CandidatePort(prop)
    receipt = restarted.drain_worker(
        ctx, consolidation=build_consolidation_model(echo_port), max_items=4, remaining_seconds=30.0
    )
    assert receipt.failed == 0 and echo_port.eval_calls == 1 and echo_port.support_calls == 0
    with contextlib.closing(sqlite3.connect(core.storage.path)) as db:
        states = [row[0] for row in db.execute("SELECT state FROM claim_versions WHERE claim_id=?", (saved.ref,))]
        (lc_state,) = db.execute(
            "SELECT processing_state FROM candidate_lifecycle WHERE candidate_ref=? AND candidate_revision=?",
            (saved.ref, saved.revision),
        ).fetchone()
    assert states == ["proposed"] and lc_state == "waiting_evidence"

    # Once a concise new human source arrives and passes real support judging, the candidate promotes to active.
    core.clock.now = "2026-09-06T12:10:00Z"
    followup = capture(
        restarted, ctx, "确认：TEST-project 存放地点 仓库A。", key=f"TEST-direct-budget-new-{overrun_mode}"
    )
    with restarted.storage.write(ctx) as tx:
        tx._check(write=True).execute("UPDATE work_items SET state='done' WHERE work_type IN ('consolidate','embed')")
        tx.candidates.observe_source(followup.ref, followup.revision, observed_at="2026-09-06T12:10:01Z")
    new_prop = _positioned(
        followup,
        followup.event["content"],
        kind="fact",
        subject="TEST-project",
        predicate="存放地点",
        value="仓库A",
    )
    core.clock.now = "2026-09-06T12:30:00Z"
    promote_port = _CandidatePort(new_prop)
    receipt2 = restarted.drain_worker(
        ctx, consolidation=build_consolidation_model(promote_port), max_items=4, remaining_seconds=30.0
    )
    assert receipt2.failed == 0 and promote_port.eval_calls == 1 and promote_port.support_calls == 1
    assert restarted.current_claim(ctx, saved.ref).state == "active"


def test_nine_key_verdict_resolves_unknown_statement_kind_and_preserves_recall_eligibility(app):
    from dataclasses import replace

    from scope_recall.contracts import TrustedSourcePrincipal
    from scope_recall.core.claims import UNASSERTED_STATEMENTS, states_a_value
    from scope_recall.core.retrieval import AUTOMATIC_PACKET_BUDGET_UNITS

    core, base_ctx = app
    ctx = replace(
        base_ctx,
        source_principal=TrustedSourcePrincipal("human", "verified", principal_ref="principal:TEST-owner"),
    )
    samples = (
        (
            "fact",
            "Cedar studio wall color is TBD.",
            "Cedar studio wall color",
            "status",
            "Cedar studio wall color is TBD.",
            "assertion",
            "What is the Cedar studio wall color?",
        ),
        (
            "fact",
            "展示台の高さは未定です。",
            "展示台の高さ",
            "状態",
            "未定です",
            "decision",
            "展示台の高さはどうなっていますか？",
        ),
        (
            "preference",
            "我平时写归档纪要偏好使用紧凑表格。",
            "current_user",
            "归档纪要排版格式",
            "紧凑表格",
            "preference",
            "我写归档纪要有什么排版偏好？",
        ),
        (
            "constraint",
            "北岸展架材质不要用不锈钢。",
            "北岸展架材质",
            "材质禁用限制",
            "不要用不锈钢",
            "constraint",
            "北岸展架材质有什么限制？",
        ),
        (
            "decision",
            "星湾工作台的默认端口定为 9443。",
            "星湾工作台",
            "默认端口",
            "9443",
            "decision",
            "星湾工作台的默认端口是多少？",
        ),
    )
    for idx, (kind, text, subject, predicate, value, judged_act, query) in enumerate(samples):
        src = capture(core, ctx, text, key=f"TEST-unknown-stmt-ok/{idx}")
        prop = _positioned(
            src,
            text,
            kind=kind,
            subject=subject,
            predicate=predicate,
            value=value,
            statement_kind="unknown",
            valid_from=None,
        )
        verdicts = prepare_support(
            envelope(prop),
            (src,),
            lambda m, act=judged_act, **kw: _verdict(
                m,
                extra=dict(attribution="author", polarity="affirmative", scope="durable", act=act, timing="now"),
            ),
        )
        with using_support(verdicts, judge_required=True):
            saved = accept(core, ctx, prop).items[0]
        assert saved.state == "active"
        with core.storage.read(ctx) as tx:
            ver = tx.claims.version(saved.ref, saved.revision)
        expected_stmt_kind = "decision" if kind == "decision" else "assertion"
        assert ver.payload["statement_kind"] == expected_stmt_kind
        assert states_a_value(ver) is True

        other_session = replace(ctx, session_id=f"TEST-unknown-stmt-recall-{idx}")
        for mode in ("current", "auto"):
            pkt = core.recall_packet(
                other_session,
                {
                    "protocol_version": "1.1",
                    "request_id": f"req-unknown-stmt-{mode}-{idx}",
                    "query": query,
                    "mode": mode,
                    "max_items": 8,
                    "budget_tokens": AUTOMATIC_PACKET_BUDGET_UNITS,
                },
                deadline_seconds=15.0,
            )
            allowed_refs = {saved.ref} if mode == "current" else {saved.ref, src.ref}
            assert any(it.get("ref") in allowed_refs and value in str(it.get("content", "")) for it in pkt["items"]), (
                kind,
                judged_act,
                mode,
                pkt,
            )
        # Directly verify _classify_automatic_structured (recall.py:3153) never marks the active claim incompatible.
        search_ctx, _ = core._search_context(
            other_session,
            {
                "protocol_version": "1.1",
                "request_id": f"req-unknown-stmt-autostruct-{idx}",
                "query": query,
                "mode": "auto",
                "max_items": 8,
                "budget_tokens": AUTOMATIC_PACKET_BUDGET_UNITS,
            },
            (),
            15.0,
            True,
            None,
            None,
            invocation=((), (), "primary"),
        )
        with core.storage.read(other_session) as tx:
            from scope_recall.core.retrieval import CandidateRef
            from scope_recall.core.retrieval_hydration import RetrievalHydration

            cand = CandidateRef("claim", saved.ref, saved.revision, "lexical")
            obj = RetrievalHydration().hydrate(tx, cand, search_ctx)
            assert obj is not None
            personal_keys = frozenset({cand.key}) if kind in {"preference", "constraint"} else frozenset()
            s_matches, s_anchors, incomp, _ = core.recall_pipeline._classify_automatic_structured(
                tx,
                search_ctx,
                query,
                [(cand, obj)],
                [(cand, obj)],
                signals=(frozenset({cand.key}), frozenset(), (), personal_keys),
            )
        assert cand.key not in incomp and cand.key in s_matches, (kind, judged_act, incomp, s_matches)
        if kind in {"preference", "constraint"}:
            assert cand.key in s_anchors, (kind, s_anchors)

    # 9-key act='unasserted' on statement_kind='unknown' still blocks promotion.
    src_unasserted = capture(core, ctx, "Harbor theme might be green.", key="TEST-unknown-stmt-unasserted")
    prop_unasserted = _positioned(
        src_unasserted,
        "Harbor theme might be green.",
        kind="fact",
        subject="Harbor theme",
        predicate="color",
        value="green",
        statement_kind="unknown",
        valid_from=None,
    )
    verdicts_unasserted = prepare_support(
        envelope(prop_unasserted),
        (src_unasserted,),
        lambda m, **kw: _verdict(
            m,
            extra=dict(
                attribution="author", polarity="affirmative", scope="unasserted", act="unasserted", timing="unknown"
            ),
        ),
    )
    with using_support(verdicts_unasserted, judge_required=True):
        blocked_9k = accept(core, ctx, prop_unasserted).items[0]
    assert blocked_9k.state == "proposed"

    # Legacy 7-key verdicts (no act/timing) and offline mode (judge=None) still block statement_kind='unknown'.
    src_7k = capture(core, ctx, "Orchard port is 8443.", key="TEST-unknown-stmt-7k")
    prop_7k = _positioned(
        src_7k,
        "Orchard port is 8443.",
        kind="fact",
        subject="Orchard",
        predicate="port",
        value="8443",
        statement_kind="unknown",
        valid_from=None,
    )
    verdicts_7k = prepare_support(
        envelope(prop_7k),
        (src_7k,),
        lambda m, **kw: _verdict(m, extra=dict(attribution="author", polarity="affirmative", scope="durable")),
    )
    with using_support(verdicts_7k, judge_required=True):
        blocked_7k = accept(core, ctx, prop_7k).items[0]
    assert blocked_7k.state == "proposed"

    src_off = capture(core, ctx, "Orchard backup port is 9443.", key="TEST-unknown-stmt-offline")
    prop_off = _positioned(
        src_off,
        "Orchard backup port is 9443.",
        kind="fact",
        subject="Orchard",
        predicate="backup port",
        value="9443",
        statement_kind="unknown",
        valid_from=None,
    )
    with using_support(prepare_support(envelope(prop_off), (src_off,), None), judge_required=False):
        blocked_off = accept(core, ctx, prop_off).items[0]
    assert blocked_off.state == "proposed"

    # Explicit non-asserted statement_kinds remain blocked even under a 9-key act='assertion' verdict.
    for explicit_unasserted in sorted(UNASSERTED_STATEMENTS - {"unknown"}):
        src_exp = capture(
            core, ctx, f"Beacon stage note ({explicit_unasserted}).", key=f"TEST-exp-{explicit_unasserted}"
        )
        prop_exp = _positioned(
            src_exp,
            src_exp.event["content"],
            kind="fact",
            subject="Beacon",
            predicate="stage note",
            value=explicit_unasserted,
            statement_kind=explicit_unasserted,
            valid_from=None,
        )
        verdicts_exp = prepare_support(
            envelope(prop_exp),
            (src_exp,),
            lambda m, **kw: _verdict(
                m,
                extra=dict(
                    attribution="author", polarity="affirmative", scope="durable", act="assertion", timing="now"
                ),
            ),
        )
        with using_support(verdicts_exp, judge_required=True):
            blocked_exp = accept(core, ctx, prop_exp).items[0]
        with core.storage.read(ctx) as tx:
            ver_exp = tx.claims.version(blocked_exp.ref, blocked_exp.revision)
        assert (ver_exp.state, ver_exp.reason) == ("proposed", "statement_not_asserted")


def test_lenient_batch_strips_mismatched_kind_blocks_while_strict_decode_refuses(app):
    from scope_recall.core.worker_consolidation import decode_consolidation_result

    core, ctx = app
    src = capture(core, ctx, "以后默认把周报结论放在第一页。", key="TEST-mismatched-kind-block/1")
    base_claim = {
        "kind": "preference",
        "subject": "current_user",
        "predicate": "周报结论默认位置",
        "value_text": "把周报结论放在第一页",
        "conditions": ["以后默认"],
        "statement_kind": "assertion",
        "valid_from": src.event["occurred_at"],
        "valid_to": None,
        "evidence_spans": [
            {"source_ref": src.ref, "source_revision": src.revision, "quote": "以后默认把周报结论放在第一页。"}
        ],
        "procedure": {
            "conditions": ["以后默认"],
            "non_applicable": [],
            "method": ["把周报结论放在第一页"],
            "verification_basis": "user_accepted",
            "counterexample_refs": [],
        },
    }
    raw = json.dumps(
        {"claim_proposals": [base_claim], "resume_proposals": [], "reference_proposals": []},
        ensure_ascii=False,
    )
    rejected = []
    decoded = decode_consolidation_result(raw, (src,), rejected_items=rejected)
    assert rejected == []
    assert len(decoded["claim_proposals"]) == 1
    assert "procedure" not in decoded["claim_proposals"][0]

    # Strict envelope validation (rejected_items=None, candidate=None) still refuses mismatched sub-blocks.
    with pytest.raises(ContractError):
        decode_consolidation_result(raw, (src,))

    # Non-dict malformed sub-blocks are never masked by lenient_batch.
    malformed_raw = json.dumps(
        {
            "claim_proposals": [dict(base_claim, procedure="invalid-non-dict")],
            "resume_proposals": [],
            "reference_proposals": [],
        },
        ensure_ascii=False,
    )
    rejected_bad = []
    decoded_bad = decode_consolidation_result(malformed_raw, (src,), rejected_items=rejected_bad)
    assert decoded_bad["claim_proposals"] == [] and len(rejected_bad) == 1

    # Valid procedure claims retain their required procedure dict.
    proc_claim = dict(base_claim, kind="procedure")
    proc_raw = json.dumps(
        {"claim_proposals": [proc_claim], "resume_proposals": [], "reference_proposals": []},
        ensure_ascii=False,
    )
    rejected_proc = []
    decoded_proc = decode_consolidation_result(proc_raw, (src,), rejected_items=rejected_proc)
    assert rejected_proc == [] and "procedure" in decoded_proc["claim_proposals"][0]
