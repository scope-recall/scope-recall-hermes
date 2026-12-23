"""Contracts for orthogonal conditional scope anchoring, monotonic canonicalization, and recall."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
from scope_recall.contracts import ContractError, TrustedSourcePrincipal
from scope_recall.core.evidence_support import using_support
from scope_recall.core.retrieval import AUTOMATIC_PACKET_BUDGET_UNITS
from scope_recall.core.semantic_proposals import prepare_support, validate_judgement
from scope_recall.core.worker_consolidation import build_consolidation_model
from v11_support import stance_reply

from tests.contract.test_claims import accept, capture, draft
from tests.contract.test_claims import app as app
from tests.contract.test_normalized_evidence import envelope


def _owner_ctx(base_ctx, principal_ref: str = "principal:TEST-owner"):
    return replace(
        base_ctx,
        source_principal=TrustedSourcePrincipal("human", "verified", principal_ref=principal_ref),
    )


def _positioned(source, quote: str, **changes):
    value = changes.pop("value", "")
    proposal = draft(source, value, quote_override=quote, **changes)
    start = source.event["content"].index(quote)
    proposal["evidence_spans"][0].update(start=start, end=start + len(quote))
    return proposal


def _judged(**overrides) -> dict:
    conditions = overrides.pop("conditions", None)
    payload = {
        "support": "supported",
        "action": "new",
        "target_ref": None,
        "target_revision": None,
        "attribution": "author",
        "polarity": "affirmative",
        "scope": "durable",
        "act": "assertion",
        "timing": "now",
    }
    payload.update(overrides)
    if conditions is not None:
        payload["conditions"] = conditions
    return payload


def _mark_embed_done(core, ctx) -> None:
    with core.storage.write(ctx) as tx:
        tx._check(write=True).execute("UPDATE work_items SET state='done' WHERE work_type='embed'")


def _admit_judged(core, ctx, src, proposal, **overrides):
    candidates, denial = overrides.pop("candidates", ()), overrides.pop("denial", None)
    verdicts = prepare_support(
        envelope(proposal),
        (src,),
        lambda m, **_kw: stance_reply(m, denial) or json.dumps(_judged(**overrides), ensure_ascii=False),
        candidates=candidates,
    )
    with using_support(verdicts):
        return accept(core, ctx, proposal).items[0]


def _recall(core, ctx, query: str, *, mode: str = "auto", request_id: str = "req-cond") -> dict:
    return core.recall_packet(
        ctx,
        {
            "protocol_version": "1.1",
            "request_id": request_id,
            "query": query,
            "mode": mode,
            "max_items": 8,
            "budget_tokens": AUTOMATIC_PACKET_BUDGET_UNITS,
        },
        deadline_seconds=15.0,
    )


class _ScriptedConsolidationPort:
    """Stub model port emitting scripted claim proposals and per-proposal verdicts."""

    def __init__(self, proposals_factory, verdict_factory):
        self._proposals_factory = proposals_factory
        self._verdict_factory = verdict_factory
        self.extract_calls = 0
        self.judge_calls = 0

    def propose(self, messages, *, remaining_seconds=30.0):
        tail = messages[-1]["content"]
        if tail.startswith("candidate="):
            return json.dumps({"claim_proposals": []})
        payload = json.loads(tail)
        if "proposal" in payload and "sources" in payload:
            self.judge_calls += 1
            return json.dumps(self._verdict_factory(payload), ensure_ascii=False)
        if "items" in payload and "sources" in payload:
            self.judge_calls += 1
            results = []
            for item in payload["items"]:
                verdict = self._verdict_factory({"proposal": item["proposal"], "sources": payload["sources"]})
                results.append({"id": item["id"], **verdict})
            return json.dumps({"results": results}, ensure_ascii=False)
        self.extract_calls += 1
        return json.dumps(
            {
                "claim_proposals": self._proposals_factory(payload),
                "resume_proposals": [],
                "reference_proposals": [],
            },
            ensure_ascii=False,
        )


def test_structured_judgement_validation_contract():
    base_four = {"support": "supported", "action": "new", "target_ref": None, "target_revision": None}
    assert validate_judgement(base_four, []) == base_four

    nine = _judged(scope="conditional", act="preference", conditions=None)
    assert "conditions" not in validate_judgement(nine, [])

    ten_durable = _judged(scope="durable", conditions=[])
    assert validate_judgement(ten_durable, [])["conditions"] == []

    ten_cond = _judged(scope="conditional", act="preference", conditions=[" 星图周报 ", "星图周报"])
    assert validate_judgement(ten_cond, [])["conditions"] == ["星图周报"]

    ten_unsup = _judged(support="unsupported", scope="conditional", act="preference", conditions=[])
    assert validate_judgement(ten_unsup, [])["conditions"] == []

    for state, scope in (("unsupported", "unasserted"), ("unsupported", "ephemeral_turn"), ("uncertain", "durable")):
        echoed = _judged(support=state, scope=scope, act="unasserted", conditions=["星图周报"])
        assert validate_judgement(echoed, [])["conditions"] == []

    invalid_cases = [
        _judged(scope="conditional", act="preference", conditions=[]),
        _judged(scope="durable", conditions=["星图周报"]),
        _judged(scope="ephemeral_turn", conditions=["星图周报"]),
        _judged(scope="unasserted", conditions=["星图周报"]),
        {**_judged(scope="conditional"), "conditions": "星图周报"},
        {**_judged(scope="conditional"), "conditions": None},
        {**_judged(scope="conditional"), "conditions": [""]},
        {**_judged(scope="conditional"), "conditions": ["   "]},
        {**_judged(scope="conditional"), "conditions": [42]},
    ]
    for bad in invalid_cases:
        with pytest.raises(ContractError) as exc_info:
            validate_judgement(bad, [])
        assert exc_info.value.code == "DERIVATION_INVALID" and exc_info.value.field == "conditions"

    # What the assertion itself denies is never this judge's to say: it has read the source.
    with pytest.raises(ContractError) as exc_info:
        validate_judgement(_judged(polarity="negative", claim_denial="must not", conditions=[]), [])
    assert exc_info.value.code == "DERIVATION_INVALID" and exc_info.value.field == "support_verdict"


def test_conditional_preference_anchors_omitted_conditions_in_single_pass(app):
    core, base_ctx = app
    ctx = _owner_ctx(base_ctx)
    text = "以后默认给我发星图周报时把结论放在第一页。"
    src = capture(core, ctx, text, key="TEST-ortho-omit/1")
    _mark_embed_done(core, ctx)

    port = _ScriptedConsolidationPort(
        proposals_factory=lambda _p: [
            {
                "kind": "preference",
                "subject": "current_user",
                "predicate": "星图周报结论排版",
                "value_text": "把结论放在第一页",
                "conditions": [],
                "statement_kind": "unknown",
                "valid_from": src.event["occurred_at"],
                "valid_to": None,
                "evidence_spans": [{"source_ref": src.ref, "source_revision": src.revision, "quote": text}],
            }
        ],
        verdict_factory=lambda _p: _judged(
            scope="conditional", act="preference", timing="now", conditions=["星图周报"]
        ),
    )

    core.clock.now = "2026-09-06T12:00:05Z"
    receipt = core.drain_worker(ctx, consolidation=build_consolidation_model(port), max_items=4, remaining_seconds=30.0)
    assert receipt.completed >= 1 and receipt.retried == 0 and receipt.failed == 0
    assert port.extract_calls == 1 and port.judge_calls == 1

    with core.storage.read(ctx) as tx:
        rows = (
            tx._check()
            .execute(
                "SELECT v.state, v.payload_json FROM claims c "
                "JOIN claim_versions v ON v.claim_id=c.claim_id AND v.revision=c.current_revision "
                "WHERE c.kind='preference'"
            )
            .fetchall()
        )
    assert len(rows) == 1 and rows[0][0] == "active"
    payload = json.loads(rows[0][1])
    assert payload["conditions"] == ["星图周报"]
    assert payload["statement_kind"] == "assertion"


def test_conditional_preference_canonicalizes_near_verbatim_without_batch_retry(app):
    core, base_ctx = app
    ctx = _owner_ctx(base_ctx)
    text = "星图看板端口是 8088。以后默认给我发星图周报时把结论放在第一页。"
    src = capture(core, ctx, text, key="TEST-ortho-near/1")
    _mark_embed_done(core, ctx)

    def make_proposals(_payload):
        return [
            {
                "kind": "fact",
                "subject": "星图看板",
                "predicate": "端口",
                "value_text": "8088",
                "conditions": [],
                "statement_kind": "assertion",
                "valid_from": src.event["occurred_at"],
                "valid_to": None,
                "evidence_spans": [
                    {"source_ref": src.ref, "source_revision": src.revision, "quote": "星图看板端口是 8088。"}
                ],
            },
            {
                "kind": "preference",
                "subject": "current_user",
                "predicate": "星图周报结论排版",
                "value_text": "把结论放在第一页",
                "conditions": ["发送星图周报时"],
                "statement_kind": "unknown",
                "valid_from": src.event["occurred_at"],
                "valid_to": None,
                "evidence_spans": [
                    {
                        "source_ref": src.ref,
                        "source_revision": src.revision,
                        "quote": "以后默认给我发星图周报时把结论放在第一页。",
                    }
                ],
            },
        ]

    def make_verdict(payload):
        prop = payload["proposal"]
        if prop["kind"] == "preference":
            return _judged(scope="conditional", act="preference", timing="now", conditions=["星图周报"])
        return _judged(scope="durable", act="assertion", timing="now", conditions=[])

    port = _ScriptedConsolidationPort(make_proposals, make_verdict)
    core.clock.now = "2026-09-06T12:00:05Z"
    receipt = core.drain_worker(ctx, consolidation=build_consolidation_model(port), max_items=4, remaining_seconds=30.0)
    assert receipt.completed >= 1 and receipt.retried == 0 and receipt.failed == 0
    assert port.extract_calls == 1

    with core.storage.read(ctx) as tx:
        rows = (
            tx._check()
            .execute(
                "SELECT c.kind, v.state, v.payload_json FROM claims c "
                "JOIN claim_versions v ON v.claim_id=c.claim_id AND v.revision=c.current_revision"
            )
            .fetchall()
        )
    by_kind = {r[0]: (r[1], json.loads(r[2])) for r in rows}
    assert by_kind["fact"][0] == "active" and by_kind["fact"][1]["value_text"] == "8088"
    assert by_kind["preference"][0] == "active" and by_kind["preference"][1]["conditions"] == ["星图周报"]


def test_bloated_condition_wrapper_tightens_indexes_and_recalls_selectively(app):
    core, base_ctx = app
    ctx = _owner_ctx(base_ctx)
    text = "以后默认给我发星图周报时把结论放在第一页。"
    src = capture(core, ctx, text, key="TEST-ortho-tighten/1")
    proposal = _positioned(
        src,
        text,
        kind="preference",
        subject="current_user",
        predicate="排版偏好",
        value="把结论放在第一页",
        conditions=["以后默认给我发星图周报时"],
        statement_kind="unknown",
    )
    verdicts = prepare_support(
        envelope(proposal),
        (src,),
        lambda _m, **_kw: json.dumps(
            _judged(scope="conditional", act="preference", timing="now", conditions=["给我发星图周报时"]),
            ensure_ascii=False,
        ),
    )
    with using_support(verdicts):
        saved = accept(core, ctx, proposal).items[0]
    assert saved.state == "active"

    claim = core.current_claim(ctx, saved.ref)
    assert claim is not None and claim.payload["conditions"] == ["给我发星图周报时"]

    with core.storage.read(ctx) as tx:
        indexed_terms = {
            row[0]
            for row in tx._check().execute(
                "SELECT t.term FROM claim_lexical_postings p "
                "JOIN lexical_terms t ON t.term_id=p.term_id WHERE p.claim_id=?",
                (saved.ref,),
            )
        }
    assert {"星图", "周报"}.issubset(indexed_terms)

    other_session = replace(ctx, session_id="TEST-ortho-recall-session")

    unrelated = _recall(core, other_session, "今天午饭吃什么？", mode="auto", request_id="req-unrelated")
    assert not any("第一页" in str(it.get("content", "")) for it in unrelated["items"])
    assert not any("第一页" in str(it.get("content", "")) for it in unrelated.get("background") or ())

    for idx, query in enumerate(("给我发星图周报时有什么排版偏好？", "给我发星图周报时我有什么要求？")):
        for mode in ("auto", "current"):
            pkt = _recall(core, other_session, query, mode=mode, request_id=f"req-hit-{idx}-{mode}")
            assert any(it.get("kind") == "claim" and "第一页" in str(it.get("content", "")) for it in pkt["items"]), (
                query,
                mode,
                pkt,
            )

    for idx, blocked_query in enumerate(
        (
            "是不是发星图周报？",
            "如果不发星图周报用什么格式？",
            "星图周报是周二发吗？",
            "给客户发星图周报时有什么排版偏好？",
        )
    ):
        pkt = _recall(core, other_session, blocked_query, mode="auto", request_id=f"req-block-{idx}")
        assert not any(it.get("kind") == "claim" and "第一页" in str(it.get("content", "")) for it in pkt["items"]), (
            blocked_query,
            pkt,
        )


@pytest.mark.parametrize(
    "text,quote,value,verdict_cond",
    [
        (
            "以后默认给我发星图周报时把结论放在第一页。",
            "以后默认给我发星图周报时把结论放在第一页。",
            "把结论放在第一页",
            "以后默认给我发星图周报时把结论放在第一页。",
        ),
        (
            "以后默认给我发星图周报时把结论放在第一页。",
            "以后默认给我发星图周报时把结论放在第一页。",
            "把结论放在第一页",
            "以后默认给我发星图周报时把结论放在第一页",
        ),
        (
            "以后默认给我发星图周报时把结论放在第一页。",
            "以后默认给我发星图周报时把结论放在第一页。",
            "把结论放在第一页",
            "星图周报时把结论放在第一页",
        ),
        (
            "昨天大促复盘已结束。海湾监控台日志级别设为 info。",
            "海湾监控台日志级别设为 info。",
            "info",
            "昨天大促复盘",
        ),
        (
            "青苔展厅的入口朝向是北。",
            "青苔展厅的入口朝向是北。",
            "北",
            "入口朝向是北",
        ),
        (
            "星图周报时封面配色用深灰。",
            "星图周报时封面配色用深灰。",
            "深灰",
            "封面配色用深灰",
        ),
        (
            "星图周报时封面用深灰。",
            "星图周报时封面用深灰。",
            "深灰",
            "星图周报时封面用深灰",
        ),
        (
            "以后默认给我发星图周报时把结论放在第一页。",
            "以后默认给我发星图周报时把结论放在第一页。",
            "把结论放在第一页",
            "给我发星图周报时把结论放在第一页",
        ),
    ],
)
def test_full_sentence_value_absorbing_and_cross_sentence_conditions_fail_closed(app, text, quote, value, verdict_cond):
    core, base_ctx = app
    ctx = _owner_ctx(base_ctx)
    src = capture(core, ctx, text, key=f"TEST-ortho-bad-cond/{hash((text, value, verdict_cond))}")
    is_pref = "把结论放在" in text
    proposal = _positioned(
        src,
        quote,
        kind="preference" if is_pref else "fact",
        subject="current_user"
        if is_pref
        else ("星图周报" if "星图周报" in text else ("青苔展厅" if "青苔" in text else "海湾监控台")),
        predicate="排版偏好"
        if is_pref
        else ("封面配色" if "深灰" in value else ("入口朝向" if value == "北" else "日志级别")),
        value=value,
        conditions=[],
        statement_kind="assertion",
    )
    verdicts = prepare_support(
        envelope(proposal),
        (src,),
        lambda _m, **_kw: json.dumps(
            _judged(
                scope="conditional",
                act="preference" if is_pref else "decision",
                timing="now",
                conditions=[verdict_cond],
            ),
            ensure_ascii=False,
        ),
    )
    with using_support(verdicts):
        saved = accept(core, ctx, proposal).items[0]
    assert saved.state == "proposed"
    assert core.claim_history(ctx, saved.ref)[-1].reason == "condition_not_supported"


def test_multi_condition_monotonic_retention_and_no_silent_drop(app):
    core, base_ctx = app
    ctx = _owner_ctx(base_ctx)
    text = "发归档版星图周报时默认把结论放在第一页。"
    src = capture(core, ctx, text, key="TEST-ortho-multi/1")

    proposal = _positioned(
        src,
        text,
        kind="preference",
        subject="current_user",
        predicate="排版偏好",
        value="把结论放在第一页",
        conditions=["发归档版星图周报时", "归档版"],
        statement_kind="assertion",
    )
    saved = _admit_judged(
        core, ctx, src, proposal, scope="conditional", act="preference", timing="now", conditions=["星图周报"]
    )
    assert saved.state == "active"
    claim = core.current_claim(ctx, saved.ref)
    assert claim is not None and claim.payload["conditions"] == ["发归档版星图周报时"]

    disjoint_text = "周末给海外客户发报告时用英文。"
    src_disjoint = capture(core, ctx, disjoint_text, key="TEST-ortho-multi/disjoint")
    disjoint_prop = _positioned(
        src_disjoint,
        disjoint_text,
        kind="preference",
        subject="current_user",
        predicate="报告语言",
        value="用英文",
        conditions=["周末", "给海外客户发报告时"],
        statement_kind="assertion",
    )
    disjoint_saved = _admit_judged(
        core,
        ctx,
        src_disjoint,
        disjoint_prop,
        scope="conditional",
        act="preference",
        timing="now",
        conditions=["给海外客户发报告时"],
    )
    assert disjoint_saved.state == "active"
    disjoint_claim = core.current_claim(ctx, disjoint_saved.ref)
    assert disjoint_claim is not None and disjoint_claim.payload["conditions"] == ["周末", "给海外客户发报告时"]

    ungrounded = _positioned(
        src,
        text,
        kind="preference",
        subject="current_user",
        predicate="封面字号",
        value="把结论放在第一页",
        conditions=["完全不存在的前提"],
        statement_kind="assertion",
    )
    blocked = _admit_judged(core, ctx, src, ungrounded, scope="durable", act="preference", timing="now", conditions=[])
    assert blocked.state == "proposed"
    assert core.claim_history(ctx, blocked.ref)[-1].reason == "condition_not_supported"


def test_conditional_anchoring_clears_cross_slot_merge_target(app):
    core, base_ctx = app
    ctx = _owner_ctx(base_ctx)
    global_text = "我默认把结论放在最后一页。"
    src_global = capture(core, ctx, global_text, key="TEST-ortho-slot/global", when="2026-09-01T10:00:00Z")
    global_prop = _positioned(
        src_global,
        global_text,
        kind="preference",
        subject="current_user",
        predicate="结论排版",
        value="把结论放在最后一页",
        conditions=[],
        statement_kind="assertion",
    )
    global_saved = _admit_judged(
        core, ctx, src_global, global_prop, scope="durable", act="preference", timing="now", conditions=[]
    )
    assert global_saved.state == "active"

    cond_text = "以后默认给我发星图周报时把结论放在第一页。"
    src_cond = capture(core, ctx, cond_text, key="TEST-ortho-slot/cond", when="2026-09-02T10:00:00Z")
    cond_prop = _positioned(
        src_cond,
        cond_text,
        kind="preference",
        subject="current_user",
        predicate="结论排版",
        value="把结论放在第一页",
        conditions=[],
        statement_kind="assertion",
    )
    existing = core.current_claim(ctx, global_saved.ref)
    assert existing is not None
    cond_saved = _admit_judged(
        core,
        ctx,
        src_cond,
        cond_prop,
        action="update",
        target_ref=existing.ref,
        target_revision=existing.revision,
        scope="conditional",
        act="preference",
        timing="now",
        conditions=["星图周报"],
        candidates=[dict(ref=existing.ref, revision=existing.revision, payload=existing.payload)],
    )
    assert cond_saved.state == "active" and cond_saved.ref != global_saved.ref
    global_after, cond_after = core.current_claim(ctx, global_saved.ref), core.current_claim(ctx, cond_saved.ref)
    assert global_after is not None and global_after.payload["value_text"] == "把结论放在最后一页"
    assert global_after.payload["conditions"] == []
    assert cond_after is not None and cond_after.payload["value_text"] == "把结论放在第一页"
    assert cond_after.payload["conditions"] == ["星图周报"]


def test_disjoint_repeated_char_allowed_while_ungrounded_drop_and_clause_splice_blocked(app):
    core, base_ctx = app
    ctx = _owner_ctx(base_ctx)

    repeat_text = "A类客户默认选A。"
    src_rep = capture(core, ctx, repeat_text, key="TEST-ortho-rep/1")
    rep_prop = _positioned(
        src_rep, repeat_text, kind="fact", subject="A类客户", predicate="默认档位", value="A", conditions=[]
    )
    rep_saved = _admit_judged(
        core, ctx, src_rep, rep_prop, scope="conditional", act="assertion", timing="now", conditions=["A类客户"]
    )
    assert rep_saved.state == "active" and core.current_claim(ctx, rep_saved.ref).payload["conditions"] == ["A类客户"]

    # Unrelated fabricated original condition must not be silently dropped even when verdict picks another real token.
    drop_text = "内部团队发送星图周报时把结论放在第一页。"
    src_drop = capture(core, ctx, drop_text, key="TEST-ortho-drop/1")
    drop_prop = _positioned(
        src_drop,
        drop_text,
        kind="preference",
        subject="current_user",
        predicate="排版偏好",
        value="把结论放在第一页",
        conditions=["内部团队", "编造前提"],
    )
    drop_saved = _admit_judged(
        core, ctx, src_drop, drop_prop, scope="conditional", act="preference", timing="now", conditions=["内部团队"]
    )
    assert drop_saved.state == "proposed"
    assert core.claim_history(ctx, drop_saved.ref)[-1].reason == "condition_not_supported"

    # Mutually exclusive clause conditions must not be spliced into a combined pair.
    splice_text = "生产环境不开启调试，沙箱环境开启调试。"
    src_splice = capture(core, ctx, splice_text, key="TEST-ortho-splice/1")
    splice_prop = _positioned(
        src_splice,
        splice_text,
        kind="fact",
        subject="调试开关",
        predicate="开关状态",
        value="开启调试",
        conditions=["沙箱环境"],
    )
    splice_saved = _admit_judged(
        core, ctx, src_splice, splice_prop, scope="conditional", act="assertion", timing="now", conditions=["生产环境"]
    )
    assert splice_saved.state == "proposed"
    assert core.claim_history(ctx, splice_saved.ref)[-1].reason == "condition_not_supported"


def test_same_conditional_slot_update_supersedes_without_duplicate_active_claims(app):
    core, base_ctx = app
    ctx = _owner_ctx(base_ctx)
    first_text = "以后默认给我发星图周报时把结论放在第二页。"
    src_first = capture(core, ctx, first_text, key="TEST-ortho-same-slot/1", when="2026-09-01T10:00:00Z")
    first_prop = _positioned(
        src_first,
        first_text,
        kind="preference",
        subject="current_user",
        predicate="结论排版",
        value="把结论放在第二页",
        conditions=["发星图周报时"],
    )
    first_saved = _admit_judged(
        core,
        ctx,
        src_first,
        first_prop,
        scope="conditional",
        act="preference",
        timing="now",
        conditions=["发星图周报时"],
    )
    assert first_saved.state == "active"

    second_text = "以后默认给我发星图周报时把结论放在第一页。"
    src_second = capture(core, ctx, second_text, key="TEST-ortho-same-slot/2", when="2026-09-02T10:00:00Z")
    second_prop = _positioned(
        src_second,
        second_text,
        kind="preference",
        subject="current_user",
        predicate="结论排版",
        value="把结论放在第一页",
        conditions=["星图周报"],
    )
    existing = core.current_claim(ctx, first_saved.ref)
    assert existing is not None
    second_saved = _admit_judged(
        core,
        ctx,
        src_second,
        second_prop,
        action="update",
        target_ref=existing.ref,
        target_revision=existing.revision,
        scope="conditional",
        act="preference",
        timing="now",
        conditions=["发星图周报时"],
        candidates=[dict(ref=existing.ref, revision=existing.revision, payload=existing.payload)],
    )
    assert second_saved.state == "active" and second_saved.ref == first_saved.ref
    updated = core.current_claim(ctx, first_saved.ref)
    assert updated is not None and updated.payload["value_text"] == "把结论放在第一页"
    assert updated.payload["conditions"] == ["发星图周报时"]


def test_conditional_domain_constraint_recalls_in_auto_mode_without_leaking_blocked_queries(app):
    core, base_ctx = app
    owner_ctx = replace(_owner_ctx(base_ctx), project_id=None, project_root=None)
    text = "以后默认给我发星图周报时把结论放在第一页。"
    src = capture(core, owner_ctx, text, key="TEST-ortho-constraint/1")
    prop = _positioned(
        src,
        text,
        kind="constraint",
        subject="星图周报",
        predicate="格式要求",
        value="把结论放在第一页",
        conditions=[],
        statement_kind="unknown",
    )
    saved = _admit_judged(
        core, owner_ctx, src, prop, scope="conditional", act="constraint", timing="now", conditions=["星图周报"]
    )
    assert saved.state == "active"

    other_session = replace(owner_ctx, session_id="TEST-ortho-constraint-recall")
    for idx, q in enumerate(("给我发星图周报时有什么排版习惯？", "发星图周报时有什么格式要求？")):
        pkt = _recall(core, other_session, q, mode="auto", request_id=f"req-cons-hit-{idx}")
        assert any(it.get("kind") == "claim" and "第一页" in str(it.get("content", "")) for it in pkt["items"]), (
            q,
            pkt,
        )
    pkt_cur = _recall(core, other_session, "发星图周报时有什么规则？", mode="current", request_id="req-cons-cur")
    assert any(it.get("kind") == "claim" and "第一页" in str(it.get("content", "")) for it in pkt_cur["items"]), pkt_cur

    blocked = (
        "帮我查下明天的天气。",
        "昨天星图周报谁写的？",
        "星图周报和月报哪个更重要？",
        "是不是发星图周报？",
        "如果不发星图周报用什么格式？",
        "不发星图周报时有什么排版习惯？",
        "假设发星图周报时改成第二页会怎样？",
        "星图周报是周二发吗？",
        "发月度复盘时有什么排版习惯？",
    )
    for idx, q in enumerate(blocked):
        pkt = _recall(core, other_session, q, mode="auto", request_id=f"req-cons-blk-{idx}")
        assert not any(it.get("kind") == "claim" and "第一页" in str(it.get("content", "")) for it in pkt["items"]), (
            q,
            pkt,
        )
        assert not any("第一页" in str(it.get("content", "")) for it in pkt.get("background") or ()), (q, pkt)

    outsider = replace(
        _owner_ctx(base_ctx, "principal:desktop-human:outsider"),
        project_id=None,
        project_root=None,
        session_id="TEST-outsider",
    )
    pkt_out = _recall(core, outsider, "给我发星图周报时有什么排版习惯？", mode="auto", request_id="req-cons-outsider")
    assert not any(it.get("kind") == "claim" and "第一页" in str(it.get("content", "")) for it in pkt_out["items"]), (
        pkt_out
    )

    src_sfx = capture(core, owner_ctx, "在生产环境部署网关时开启审计日志。", key="TEST-ortho-sfx/1")
    sfx_cases = (
        ("测试环境", "环境"),
        ("非生产环境", "生产环境"),
        ("测试生产环境", "生产环境"),
        ("生产环境外", "生产环境"),
    )
    for idx, (bad_orig, v_cond) in enumerate(sfx_cases):
        prop_sfx = _positioned(
            src_sfx,
            "在生产环境部署网关时开启审计日志。",
            kind="constraint",
            subject="网关",
            predicate=f"审计日志-{idx}",
            value="开启审计日志",
            conditions=[bad_orig],
        )
        saved_sfx = _admit_judged(
            core,
            owner_ctx,
            src_sfx,
            prop_sfx,
            scope="conditional",
            act="constraint",
            timing="now",
            conditions=[v_cond],
        )
        assert saved_sfx.state == "proposed", (bad_orig, v_cond)
        assert core.claim_history(owner_ctx, saved_sfx.ref)[-1].reason == "condition_not_supported", (bad_orig, v_cond)

    for idx, v_cond in enumerate(("星图周报", "发星图周报时", "给我发星图周报时")):
        prop_rep = _positioned(
            src,
            text,
            kind="preference",
            subject="current_user",
            predicate=f"排版修补-{idx}",
            value="把结论放在第一页",
            conditions=["默认发送星图周报时"],
        )
        saved_rep = _admit_judged(
            core, owner_ctx, src, prop_rep, scope="conditional", act="preference", timing="now", conditions=[v_cond]
        )
        assert saved_rep.state == "active", v_cond
        assert core.current_claim(owner_ctx, saved_rep.ref).payload["conditions"] == [v_cond]


def test_conditional_procedure_inflected_steps_and_auto_polar_filtering(app):
    core, base_ctx = app
    owner_ctx = replace(_owner_ctx(base_ctx), project_id=None, project_root=None)
    zh_text = "每次提交季度预算表时，默认把汇率基准写在页脚。"
    src_zh = capture(core, owner_ctx, zh_text, key="TEST-ortho-proc-zh/1")
    prop_zh = _positioned(
        src_zh,
        zh_text,
        kind="procedure",
        subject="汇率基准",
        predicate="默认写在",
        value="页脚",
        conditions=["每次提交季度预算表时"],
        procedure={
            "conditions": ["每次提交季度预算表时"],
            "non_applicable": [],
            "method": ["把汇率基准写在页脚"],
            "verification_basis": "user_accepted",
            "counterexample_refs": [],
        },
    )
    saved_zh = _admit_judged(
        core,
        owner_ctx,
        src_zh,
        prop_zh,
        scope="conditional",
        act="procedure",
        timing="now",
        conditions=["提交季度预算表时"],
    )
    assert saved_zh.state == "active"
    assert core.current_claim(owner_ctx, saved_zh.ref).payload["conditions"] == ["提交季度预算表时"]

    other_session = replace(owner_ctx, session_id="TEST-ortho-proc-recall")
    hit_cur = _recall(
        core, other_session, "提交季度预算表时有什么格式要求？", mode="current", request_id="req-proc-cur"
    )
    assert any(it.get("kind") == "procedure" and "页脚" in str(it.get("content", "")) for it in hit_cur["items"]), (
        hit_cur
    )
    for idx, q in enumerate(("我提交季度预算表时有什么格式要求？", "现在提交季度预算表，汇率基准写哪？")):
        hit = _recall(core, other_session, q, mode="auto", request_id=f"req-proc-hit-{idx}")
        assert any(it.get("kind") == "procedure" and "页脚" in str(it.get("content", "")) for it in hit["items"]), (
            q,
            hit,
        )
    for idx, q in enumerate(("是不是提交季度预算表？", "今天午饭吃什么？")):
        blk = _recall(core, other_session, q, mode="auto", request_id=f"req-proc-blk-{idx}")
        assert not any(
            it.get("kind") in {"claim", "procedure"} and "页脚" in str(it.get("content", "")) for it in blk["items"]
        ), (q, blk)

    ja_text = "障害報告書を作成するときは、影響範囲を最初に書いてください。"
    src_ja = capture(core, owner_ctx, ja_text, key="TEST-ortho-proc-ja/1")
    ok_ja = _positioned(
        src_ja,
        ja_text,
        kind="procedure",
        subject="障害報告書",
        predicate="作成順序",
        value="影響範囲を最初に書く",
        conditions=["障害報告書を作成するとき"],
        procedure={
            "conditions": ["障害報告書を作成するとき"],
            "non_applicable": [],
            "method": ["影響範囲を最初に書く"],
            "verification_basis": "user_accepted",
            "counterexample_refs": [],
        },
    )
    assert (
        _admit_judged(
            core,
            owner_ctx,
            src_ja,
            ok_ja,
            scope="conditional",
            act="procedure",
            timing="now",
            conditions=["障害報告書を作成するとき"],
        ).state
        == "active"
    )
    reordered_ja = _positioned(
        src_ja,
        ja_text,
        kind="procedure",
        subject="障害報告書",
        predicate="作成時の記載順序",
        value="最初に影響範囲を書く",
        conditions=["障害報告書を作成するときは"],
        procedure={
            "conditions": ["障害報告書を作成するときは"],
            "non_applicable": [],
            "method": ["最初に影響範囲を書く"],
            "verification_basis": "user_accepted",
            "counterexample_refs": [],
        },
    )
    assert (
        _admit_judged(
            core,
            owner_ctx,
            src_ja,
            reordered_ja,
            scope="conditional",
            act="procedure",
            timing="now",
            conditions=["障害報告書を作成するときは"],
        ).state
        == "active"
    )
    bad_ja = _positioned(
        src_ja,
        ja_text,
        kind="procedure",
        subject="障害報告書",
        predicate="偽手順",
        value="影響範囲を最初に書く",
        conditions=["障害報告書を作成するとき"],
        procedure={
            "conditions": ["障害報告書を作成するとき"],
            "non_applicable": [],
            "method": ["古いログを削除する"],
            "verification_basis": "user_accepted",
            "counterexample_refs": [],
        },
    )
    bad_saved = _admit_judged(
        core,
        owner_ctx,
        src_ja,
        bad_ja,
        scope="conditional",
        act="procedure",
        timing="now",
        conditions=["障害報告書を作成するとき"],
    )
    assert bad_saved.state == "proposed"
    assert core.claim_history(owner_ctx, bad_saved.ref)[-1].reason == "method_steps_unproved"


def test_full_sentence_value_text_allows_strict_short_condition_while_blocking_condition_only_value(app):
    core, base_ctx = app
    owner_ctx = _owner_ctx(base_ctx)
    text = "以后默认给我发星图周报时把结论放在第一页。"
    src = capture(core, owner_ctx, text, key="TEST-ortho-fullval/1")

    full_val_prop = _positioned(
        src,
        text,
        kind="preference",
        subject="current_user",
        predicate="排版规则",
        value=text,
        conditions=["给我发星图周报时"],
    )
    admitted = _admit_judged(
        core,
        owner_ctx,
        src,
        full_val_prop,
        scope="conditional",
        act="preference",
        timing="now",
        conditions=["给我发星图周报时"],
    )
    assert admitted.state == "active"
    assert core.current_claim(owner_ctx, admitted.ref).payload["conditions"] == ["给我发星图周报时"]

    cond_only_val = _positioned(
        src,
        text,
        kind="preference",
        subject="current_user",
        predicate="误抽条件为值",
        value="给我发星图周报时",
        conditions=["给我发星图周报"],
    )
    blocked = _admit_judged(
        core,
        owner_ctx,
        src,
        cond_only_val,
        scope="conditional",
        act="preference",
        timing="now",
        conditions=["给我发星图周报"],
    )
    assert blocked.state == "proposed"
    assert core.claim_history(owner_ctx, blocked.ref)[-1].reason == "condition_not_supported"


def test_sha256_target_ref_typo_canonicalizes_uniquely_while_unknown_still_fails():
    exact = "claim-0cc6979c14ed8a33bdaf8dea61a23825f333db8275a29c74d910574db39e00a1"
    typo = "claim-0cc6979c14ed8a33bdaf8dea61a23825f333db827c7a29c74d910574db39e00a"
    exact_b = "claim-a26caeb56d4b2ccdaa8ab9c7bccd26c6f6c935626dfb9920f23aadf1f26271df"
    typo_b = "claim-a26ca03956d4b2ccdaa8ab9c1bccd26c6f6c935626dfb3850f23aadf1f26271df"
    other = "claim-f1e2d3c4b5a697887766554433221100ffeeddccbbaa99887766554433221100"
    cands = [{"ref": exact, "revision": 1}, {"ref": exact_b, "revision": 1}, {"ref": other, "revision": 1}]

    for noisy, canonical in ((typo, exact), (typo_b, exact_b)):
        verdict = {"support": "supported", "action": "duplicate", "target_ref": noisy, "target_revision": 1}
        assert validate_judgement(verdict, cands)["target_ref"] == canonical

    for zero_rev in (0, None):
        fixed = validate_judgement(
            {"support": "supported", "action": "duplicate", "target_ref": exact, "target_revision": zero_rev}, cands
        )
        assert (fixed["target_ref"], fixed["target_revision"]) == (exact, 1)

    for bad_ref, bad_rev in (
        ("claim-TEST-unknown", 1),
        ("claim-TEST-unknown", 0),
        (exact, 2),
        (exact, False),
        (typo, 2),
        ("claim-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", 1),
    ):
        with pytest.raises(ContractError) as exc_info:
            validate_judgement(
                {"support": "supported", "action": "duplicate", "target_ref": bad_ref, "target_revision": bad_rev},
                cands,
            )
        assert exc_info.value.code == "DERIVATION_INVALID" and exc_info.value.field == "merge_target"


def test_durable_verdict_strips_self_subject_echo_and_preserves_grounded_conditions(app):
    core, base_ctx = app
    ctx = _owner_ctx(base_ctx)

    ja_text = "本番APIのログには個人情報を絶対に出力しないでください。"
    src_ja = capture(core, ctx, ja_text, key="TEST-ortho-durable-echo/1")
    echo_prop = _positioned(
        src_ja,
        ja_text,
        kind="constraint",
        subject="本番APIのログ",
        predicate="個人情報を出力しない",
        value="個人情報を絶対に出力しない",
        conditions=["本番APIのログ"],
    )
    echo_saved = _admit_judged(core, ctx, src_ja, echo_prop, scope="durable", act="constraint", conditions=[])
    assert echo_saved.state == "active"
    assert core.current_claim(ctx, echo_saved.ref).payload["conditions"] == []

    # Grounded non-subject conditions must NEVER be silently dropped even if a judge emits scope=durable.
    monotonic_cases = (
        ("在沙箱环境部署时跳过审批。", "current_user", "审批流程", "跳过审批", ["沙箱环境"]),
        ("如果值班表调整，需要提前通知运维。", "current_user", "通知运维", "提前通知运维", ["如果值班表调整"]),
        (
            "Only when deploying to staging, skip manual approval.",
            "current_user",
            "approval",
            "skip manual approval",
            ["deploying to staging"],
        ),
        ("在非沙箱环境部署之外，沙箱环境跳过审批。", "非沙箱环境部署", "审批策略", "跳过审批", ["沙箱环境"]),
    )
    for idx, (text, subj, pred, val, conds) in enumerate(monotonic_cases):
        src_m = capture(core, ctx, text, key=f"TEST-ortho-monotonic/{idx}")
        prop_m = _positioned(
            src_m, text, kind="constraint", subject=subj, predicate=pred, value=val, conditions=list(conds)
        )
        saved_m = _admit_judged(core, ctx, src_m, prop_m, scope="durable", act="constraint", conditions=[])
        assert saved_m.state == "active"
        assert core.current_claim(ctx, saved_m.ref).payload["conditions"] == conds

    en_text = "Beacon gateway retry timeout is 450ms, tentative draft for benchmark only."
    src_en = capture(core, ctx, en_text, key="TEST-ortho-durable-caveat/1")
    caveat_prop = _positioned(
        src_en,
        en_text,
        kind="fact",
        subject="Beacon gateway retry timeout",
        predicate="is",
        value="450ms",
        conditions=["tentative draft for benchmark only"],
    )
    caveat_saved = _admit_judged(
        core, ctx, src_en, caveat_prop, support="unsupported", scope="unasserted", act="unasserted", conditions=[]
    )
    assert caveat_saved.state == "proposed"


def test_clause_head_wrapper_negative_kana_and_procedure_safety_guards(app):
    from scope_recall.core.source_qualification import conditions_match, matched_condition_span

    core, base_ctx = app
    owner_ctx = replace(_owner_ctx(base_ctx), project_id=None, project_root=None)

    # Japanese negative endings and English prefixes must never flip polarity.
    for cond, ctx_text in (
        ("ログインしない", "いまログインしています。次の手順を教えて。"),
        ("データ送信しない", "いまデータ送信しています。"),
        ("ログインしない場合は", "いまログインしています。"),
        ("unauthorized deployment", "authorized deployment steps"),
    ):
        assert matched_condition_span(ctx_text, cond) is None, (cond, ctx_text)
        assert conditions_match([cond], ctx_text) is False, (cond, ctx_text)
    assert matched_condition_span("いま障害報告書を作成するときです。", "障害報告書を作成するときは") == (
        "障害報告書を作成するとき"
    )
    assert matched_condition_span("我提交月度巡检表时有什么格式要求？", "每次提交月度巡检表时") == "提交月度巡检表"
    assert matched_condition_span("环境部署网关时有什么要求？", "生产环境部署网关时") is None

    text = "以后默认给我发星图周报时把结论放在第一页。"
    src = capture(core, owner_ctx, text, key="TEST-ortho-head-wrap/1")
    wrap_prop = _positioned(
        src,
        text,
        kind="preference",
        subject="current_user",
        predicate="默认要求",
        value="把结论放在第一页",
        conditions=["默认给我发星图周报时"],
    )
    wrap_saved = _admit_judged(
        core, owner_ctx, src, wrap_prop, scope="conditional", act="preference", conditions=["默认给我发星图周报时"]
    )
    assert wrap_saved.state == "active"

    overlap_prop = _positioned(
        src,
        text,
        kind="preference",
        subject="current_user",
        predicate="部分重叠值",
        value="发星图周报时把结论放在第一页",
        conditions=[],
    )
    overlap_saved = _admit_judged(
        core, owner_ctx, src, overlap_prop, scope="conditional", act="preference", conditions=["给我发星图周报时"]
    )
    assert overlap_saved.state == "active"
    assert core.current_claim(owner_ctx, overlap_saved.ref).payload["conditions"] == ["给我发星图周报时"]

    zh_self_prop = _positioned(
        src,
        text,
        kind="preference",
        subject="当前用户",
        predicate="中文自指主语",
        value="把结论放在第一页",
        conditions=[],
    )
    zh_self_saved = _admit_judged(
        core, owner_ctx, src, zh_self_prop, scope="conditional", act="preference", conditions=["给我发星图周报时"]
    )
    assert zh_self_saved.state == "active"
    assert core.current_claim(owner_ctx, zh_self_saved.ref).payload["subject"] == "principal:TEST-owner"

    other_session = replace(owner_ctx, session_id="TEST-ortho-head-wrap-recall")
    hit = _recall(core, other_session, "给我发星图周报时有什么排版习惯？", mode="auto", request_id="req-wrap-hit")
    assert any(it.get("kind") == "claim" and "第一页" in str(it.get("content", "")) for it in hit["items"]), hit

    env_text = "生产环境部署网关时开启审计日志。"
    src_env = capture(core, owner_ctx, env_text, key="TEST-ortho-env/1")
    env_prop = _positioned(
        src_env,
        env_text,
        kind="constraint",
        subject="网关",
        predicate="日志",
        value="开启审计日志",
        conditions=["生产环境部署网关时"],
    )
    assert (
        _admit_judged(
            core, owner_ctx, src_env, env_prop, scope="conditional", act="constraint", conditions=["生产环境部署网关时"]
        ).state
        == "active"
    )
    for req_id, query in (
        ("req-env-blk", "测试环境部署网关时有什么要求？"),
        ("req-env-unqual-blk", "环境部署网关时有什么要求？"),
    ):
        blk_env = _recall(core, other_session, query, mode="auto", request_id=req_id)
        assert not any(
            it.get("kind") in {"claim", "procedure"} and "开启审计日志" in str(it.get("content", ""))
            for it in blk_env["items"]
        ), (query, blk_env)
        assert not any("开启审计日志" in str(it.get("content", "")) for it in blk_env.get("background") or ()), (
            query,
            blk_env,
        )

    neg_env_text = "非生产环境部署网关时开启调试日志。"
    src_neg = capture(core, owner_ctx, neg_env_text, key="TEST-ortho-negenv/1")
    neg_prop = _positioned(
        src_neg,
        neg_env_text,
        kind="constraint",
        subject="网关",
        predicate="调试日志",
        value="开启调试日志",
        conditions=["非生产环境部署网关时"],
    )
    assert (
        _admit_judged(
            core,
            owner_ctx,
            src_neg,
            neg_prop,
            scope="conditional",
            act="constraint",
            conditions=["非生产环境部署网关时"],
        ).state
        == "active"
    )
    blk_neg = _recall(core, other_session, "生产环境部署网关时有什么要求？", mode="auto", request_id="req-negenv-blk")
    assert not any(
        it.get("kind") in {"claim", "procedure"} and "开启调试日志" in str(it.get("content", ""))
        for it in blk_neg["items"]
    ), blk_neg
    assert not any("开启调试日志" in str(it.get("content", "")) for it in blk_neg.get("background") or ()), blk_neg

    proc_text = "我以后整理彩排记录时，固定先列出灯光变更。"
    src_proc = capture(core, owner_ctx, proc_text, key="TEST-ortho-proc-basis/1")
    for basis, expected_state, expected_reason in (
        ("unknown", "active", None),
        ("observed_once", "proposed", "method_observation_unproved"),
        ("inferred_suggestion", "proposed", "method_is_suggestion"),
    ):
        proc_prop = _positioned(
            src_proc,
            proc_text,
            kind="procedure",
            subject="current_user",
            predicate=f"彩排顺序-{basis}",
            value="灯光变更",
            conditions=["整理彩排记录时"],
            procedure={
                "conditions": [],
                "non_applicable": [],
                "method": ["固定先列出灯光变更"],
                "verification_basis": basis,
                "counterexample_refs": [],
            },
        )
        res = _admit_judged(
            core, owner_ctx, src_proc, proc_prop, scope="conditional", act="procedure", conditions=["整理彩排记录时"]
        )
        assert res.state == expected_state, basis
        if expected_reason is not None:
            assert core.claim_history(owner_ctx, res.ref)[-1].reason == expected_reason

    # Negation flips and word-interior prefix collisions in procedure steps must fail closed.
    bad_proc_cases = (
        ("部署时不要删除生产数据库，也不要清空备份表。", "删除生产数据库", "删除生产数据库", "negation_not_preserved"),
        (
            "Never drop production database tables during deploy.",
            "drop production database tables",
            "drop production database tables",
            "negation_not_preserved",
        ),
        (
            "You should undelete archived records before backup.",
            "undelete archived records before backup",
            "delete archived records before backup",
            "method_steps_unproved",
        ),
        (
            "When deploying, use port 443 during deploy.",
            "use port 443 during deploy",
            "use port 80 during deploy",
            "method_steps_unproved",
        ),
        (
            "デプロイ時は本番DBを削除しないでください。",
            "本番DBを削除する",
            "本番DBを削除する",
            "negation_not_preserved",
        ),
    )
    for idx, (ptxt, val_text, bad_step, bad_reason) in enumerate(bad_proc_cases):
        sp = capture(core, owner_ctx, ptxt, key=f"TEST-ortho-bad-proc/{idx}")
        pp = _positioned(
            sp,
            ptxt,
            kind="procedure",
            subject="本番DB" if "本番DB" in ptxt else "current_user",
            predicate=f"bad-proc-{idx}",
            value=val_text,
            conditions=[],
            procedure={
                "conditions": [],
                "non_applicable": [],
                "method": [bad_step],
                "verification_basis": "user_accepted",
                "counterexample_refs": [],
            },
        )
        blocked_p = _admit_judged(
            core,
            owner_ctx,
            sp,
            pp,
            polarity="negative" if "本番DB" in ptxt else "affirmative",
            denial=None,
            scope="durable",
            act="procedure",
            conditions=[],
        )
        assert blocked_p.state == "proposed", (ptxt, bad_step)
        assert core.claim_history(owner_ctx, blocked_p.ref)[-1].reason == bad_reason, (ptxt, bad_step)

    ja_neg_src = capture(core, owner_ctx, "デプロイ時は本番DBを削除しないでください。", key="TEST-ortho-ja-neg-proc/ok")
    ja_neg_prop = _positioned(
        ja_neg_src,
        "デプロイ時は本番DBを削除しないでください。",
        kind="procedure",
        subject="current_user",
        predicate="ja-neg-proc",
        value="本番DBを削除しない",
        conditions=[],
        procedure={
            "conditions": [],
            "non_applicable": [],
            "method": ["本番DBを削除しない"],
            "verification_basis": "user_accepted",
            "counterexample_refs": [],
        },
    )
    assert (
        _admit_judged(
            core,
            owner_ctx,
            ja_neg_src,
            ja_neg_prop,
            polarity="negative",
            denial="しない",
            scope="durable",
            act="procedure",
            conditions=[],
        ).state
        == "active"
    )


def test_named_subject_conditional_preference_recalls_in_auto_mode_for_owner_only(app):
    core, base_ctx = app
    owner_ctx = replace(_owner_ctx(base_ctx), project_id=None, project_root=None)
    text = "以后默认给我发星图周报时把结论放在第一页。"
    src = capture(core, owner_ctx, text, key="TEST-ortho-named-pref/1")
    prop = _positioned(
        src,
        text,
        kind="preference",
        subject="星图周报",
        predicate="结论放在第一页",
        value="星图周报的结论放在第一页",
        conditions=[],
        statement_kind="unknown",
    )
    saved = _admit_judged(
        core, owner_ctx, src, prop, scope="conditional", act="preference", timing="now", conditions=["给我发星图周报时"]
    )
    assert saved.state == "active"

    other_session = replace(owner_ctx, session_id="TEST-ortho-named-pref-recall")
    hit = _recall(core, other_session, "给我发星图周报时有什么排版习惯？", mode="auto", request_id="req-npref-hit")
    assert any(it.get("kind") == "claim" and "第一页" in str(it.get("content", "")) for it in hit["items"]), hit

    for idx, blocked_q in enumerate(("明天天气怎么样？", "是不是发星图周报？")):
        blk = _recall(core, other_session, blocked_q, mode="auto", request_id=f"req-npref-blk-{idx}")
        assert not any(it.get("kind") == "claim" and "第一页" in str(it.get("content", "")) for it in blk["items"]), (
            blocked_q,
            blk,
        )

    outsider = replace(
        _owner_ctx(base_ctx, "principal:desktop-human:outsider"),
        project_id=None,
        project_root=None,
        session_id="TEST-ortho-named-pref-outsider",
    )
    out_pkt = _recall(core, outsider, "给我发星图周报时有什么排版习惯？", mode="auto", request_id="req-npref-out")
    assert not any(it.get("kind") == "claim" and "第一页" in str(it.get("content", "")) for it in out_pkt["items"]), (
        out_pkt
    )


def test_long_condition_monotonic_qualifier_preservation_and_ja_negative_recall(app):
    core, base_ctx = app
    owner_ctx = replace(_owner_ctx(base_ctx), project_id=None, project_root=None)

    long_text = "我给海外客户发送需要法务和财务联合签章的季度验收报告时用英文。"
    long_cond = "给海外客户发送需要法务和财务联合签章的季度验收报告时"
    src_long = capture(core, owner_ctx, long_text, key="TEST-ortho-long-cond/1")
    prop_long = _positioned(
        src_long,
        long_text,
        kind="preference",
        subject="current_user",
        predicate="长条件报告语言",
        value="用英文",
        conditions=[long_cond],
    )
    saved_long = _admit_judged(
        core, owner_ctx, src_long, prop_long, scope="conditional", act="preference", conditions=[long_cond]
    )
    assert saved_long.state == "active"
    assert core.current_claim(owner_ctx, saved_long.ref).payload["conditions"] == [long_cond]

    reader = replace(owner_ctx, session_id="TEST-ortho-long-recall")
    for mode in ("current", "auto"):
        pkt = _recall(
            core,
            reader,
            "我给海外客户发送需要法务和财务联合签章的季度验收报告时使用什么语言？",
            mode=mode,
            request_id=f"req-long-hit-{mode}",
        )
        assert any(
            it.get("kind") == "claim"
            and it.get("temporal_status") == "current"
            and "用英文" in str(it.get("content", ""))
            for it in pkt["items"]
        ), (mode, pkt)
    domestic_long = _recall(
        core,
        reader,
        "我给国内客户发送季度验收报告时使用什么语言？",
        mode="auto",
        request_id="req-long-domestic",
    )
    assert not any(
        it.get("kind") == "claim" and it.get("temporal_status") == "current" for it in domestic_long["items"]
    ), domestic_long

    short_text = "我给海外客户发送季度验收报告时用英文。"
    full_cond, short_cond = "给海外客户发送季度验收报告时", "发送季度验收报告时"
    for idx, (orig_cond, verdict_cond) in enumerate(((full_cond, short_cond), (short_cond, full_cond))):
        src_s = capture(core, owner_ctx, short_text, key=f"TEST-ortho-mono-dir/{idx}")
        prop_s = _positioned(
            src_s,
            short_text,
            kind="preference",
            subject="current_user",
            predicate=f"季度验收报告语言-{idx}",
            value="用英文",
            conditions=[orig_cond],
        )
        saved_s = _admit_judged(
            core, owner_ctx, src_s, prop_s, scope="conditional", act="preference", conditions=[verdict_cond]
        )
        assert saved_s.state == "active", (orig_cond, verdict_cond)
        assert core.current_claim(owner_ctx, saved_s.ref).payload["conditions"] == [full_cond]

    overseas_pkt = _recall(
        core,
        reader,
        "我给海外客户发送季度验收报告时使用什么语言？",
        mode="auto",
        request_id="req-mono-overseas",
    )
    assert any(
        it.get("kind") == "claim" and it.get("temporal_status") == "current" and "用英文" in str(it.get("content", ""))
        for it in overseas_pkt["items"]
    ), overseas_pkt
    domestic_pkt = _recall(
        core,
        reader,
        "我给国内客户发送季度验收报告时使用什么语言？",
        mode="auto",
        request_id="req-mono-domestic",
    )
    assert not any(
        it.get("kind") == "claim" and it.get("temporal_status") == "current" for it in domestic_pkt["items"]
    ), domestic_pkt

    ja_text = "本番APIのログには個人情報を絶対に出力しないでください。"
    src_ja = capture(core, owner_ctx, ja_text, key="TEST-ortho-ja-neg-pred/1")
    prop_ja = _positioned(
        src_ja,
        ja_text,
        kind="constraint",
        subject="本番APIのログ",
        predicate="出力してはいけないもの",
        value="個人情報",
        conditions=["本番APIのログには"],
    )
    saved_ja = _admit_judged(
        core,
        owner_ctx,
        src_ja,
        prop_ja,
        polarity="negative",
        denial="いけない",
        scope="conditional",
        act="constraint",
        conditions=["本番APIのログには"],
    )
    assert saved_ja.state == "active"
    for mode in ("current", "auto"):
        ja_hit = _recall(
            core,
            reader,
            "本番APIのログ出力にどんな制限がありますか？",
            mode=mode,
            request_id=f"req-ja-neg-{mode}",
        )
        assert any(
            it.get("kind") == "claim"
            and it.get("temporal_status") == "current"
            and "個人情報" in str(it.get("content", ""))
            for it in ja_hit["items"]
        ), (mode, ja_hit)
    ja_other = _recall(
        core,
        reader,
        "ステージングAPIのログ出力にどんな制限がありますか？",
        mode="auto",
        request_id="req-ja-neg-other",
    )
    assert not any(it.get("kind") == "claim" and it.get("temporal_status") == "current" for it in ja_other["items"]), (
        ja_other
    )


@pytest.mark.parametrize(
    "text,predicate,value,original,extended,expected",
    [
        # The added words reach the value: they may be a limit or the start of the conclusion.
        (
            "以后默认给我发星图周报时把结论放在第一页。",
            "结论位置",
            "第一页",
            "给我发星图周报时",
            "以后默认给我发星图周报时把结论放在",
            None,
        ),
        (
            "Page one holds the summary when sending weekly reports.",
            "summary placement",
            "Page one",
            "sending weekly reports",
            "holds the summary when sending weekly reports",
            None,
        ),
        # The added words stay clear of the value, so they can only narrow the trigger.
        (
            "When sending weekly reports to overseas clients, use English.",
            "report language",
            "use English",
            "sending weekly reports",
            "sending weekly reports to overseas clients",
            ["sending weekly reports to overseas clients"],
        ),
        (
            "给海外客户发送季度验收报告时统一使用英文。",
            "报告语言",
            "英文",
            "发送季度验收报告",
            "给海外客户发送季度验收报告时",
            ["给海外客户发送季度验收报告时"],
        ),
    ],
)
def test_verdict_may_narrow_a_trigger_but_not_extend_it_into_the_conclusion(
    app, text, predicate, value, original, extended, expected
):
    core, base_ctx = app
    ctx = _owner_ctx(base_ctx)
    src = capture(core, ctx, text, key="TEST-ortho-boundary/1")
    prop = _positioned(
        src,
        text,
        kind="preference",
        subject="current_user",
        predicate=predicate,
        value=value,
        conditions=[original],
    )
    saved = _admit_judged(core, ctx, src, prop, scope="conditional", act="preference", conditions=[extended])
    if expected is None:
        assert saved.state == "proposed"
        assert core.claim_history(ctx, saved.ref)[-1].reason == "condition_not_supported"
        assert core.claim_history(ctx, saved.ref)[-1].payload["conditions"] == [original]
    else:
        assert saved.state == "active"
        assert core.current_claim(ctx, saved.ref).payload["conditions"] == expected


def test_topic_phrase_matches_the_same_noun_and_not_a_longer_one(app):
    from scope_recall.core.source_qualification import matched_condition_span

    for query, condition, matched in (
        ("本番環境でデバッグログの設定は？", "本番環境では", "本番環境"),
        ("本番環境のデバッグログはどうする？", "本番環境では", "本番環境"),
        ("本番環境以外でデバッグログの設定は？", "本番環境では", None),
        ("本番環境以外と本番環境でデバッグログの設定は違う？", "本番環境では", "本番環境"),
        ("海外チーム以外には何語で送る？", "海外チームには", None),
        ("海外チームリーダーに何語で送る？", "海外チームには", None),
        ("障害報告書を作成するとき何を書く？", "障害報告書を作成するときは", "障害報告書を作成するとき"),
    ):
        assert matched_condition_span(query, condition) == matched, (query, condition)

    core, base_ctx = app
    ctx = replace(_owner_ctx(base_ctx), project_id=None, project_root=None)
    text = "本番環境ではデバッグログを無効にする。"
    src = capture(core, ctx, text, key="TEST-ortho-topic/1")
    prop = _positioned(
        src,
        text,
        kind="constraint",
        subject="デバッグログ",
        predicate="設定",
        value="無効",
        conditions=["本番環境では"],
    )
    saved = _admit_judged(core, ctx, src, prop, scope="conditional", act="constraint", conditions=["本番環境では"])
    assert saved.state == "active"
    reader = replace(ctx, session_id="TEST-ortho-topic-reader")
    for index, (query, expected) in enumerate(
        (("本番環境でデバッグログの設定は？", True), ("本番環境以外でデバッグログの設定は？", False))
    ):
        packet = _recall(core, reader, query, mode="auto", request_id=f"req-topic-{index}")
        assert any(it.get("kind") == "claim" for it in packet["items"]) is expected, query


@pytest.mark.parametrize(
    "text,subject,predicate,value,query",
    [
        ("生产库绝对不能开放公网访问。", "生产库", "访问策略", "开放公网访问", "生产库的访问策略是什么？"),
        (
            "Do not enable public access on the billing database.",
            "billing database",
            "access policy",
            "enable public access",
            "What is the billing database access policy?",
        ),
    ],
)
def test_reversed_candidate_is_not_injected_while_its_source_is(app, text, subject, predicate, value, query):
    core, base_ctx = app
    ctx = replace(_owner_ctx(base_ctx), project_id=None, project_root=None)
    src = capture(core, ctx, text, key="TEST-ortho-reversed/1")
    prop = _positioned(src, text, kind="constraint", subject=subject, predicate=predicate, value=value)
    traits = dict(polarity="negative", denial=None, scope="durable", act="constraint")
    saved = _admit_judged(core, ctx, src, prop, conditions=[], **traits)
    assert saved.state == "proposed"
    reader = replace(ctx, session_id="TEST-ortho-reversed-reader")
    injected = _recall(core, reader, query, mode="auto", request_id="req-reversed-auto")["items"]
    assert [it["ref"] for it in injected] == [src.ref]
    asked = {it["ref"]: it for it in _recall(core, reader, query, mode="current", request_id="req-reversed")["items"]}
    assert src.ref in asked
    assert asked[saved.ref]["temporal_status"] == "historical"
    assert asked[saved.ref]["qualification_reason"] == "negation_not_preserved"
