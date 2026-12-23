"""Adversarial trilingual generalization contracts across admission, governance, recall, and worker settlement."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
from scope_recall.contracts import ContractError, TrustedSourcePrincipal
from scope_recall.core.evidence_support import using_support
from scope_recall.core.recall_gatekeeper import _display_subject
from scope_recall.core.retrieval import AUTOMATIC_PACKET_BUDGET_UNITS
from scope_recall.core.semantic_proposals import prepare_support
from scope_recall.core.worker_consolidation import build_consolidation_model
from v11_support import stance_reply

from tests.contract.test_claims import accept, capture, draft
from tests.contract.test_claims import app as app
from tests.contract.test_episode_authority import ref as ref_of
from tests.contract.test_episode_authority import resume, source_watermark
from tests.contract.test_normalized_evidence import envelope
from tests.contract.test_worker import _mark_embed_done, worker_app


def _owner_ctx(base_ctx, principal_ref: str = "principal:TEST-owner"):
    return replace(base_ctx, source_principal=TrustedSourcePrincipal("human", "verified", principal_ref=principal_ref))


def _positioned(source, quote: str, **changes):
    value = changes.pop("value", "")
    proposal = draft(source, value, quote_override=quote, **changes)
    start = source.event["content"].index(quote)
    proposal["evidence_spans"][0].update(start=start, end=start + len(quote))
    return proposal


def _judged(**overrides) -> dict:
    base = dict(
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
    )
    base.update(overrides)
    return base


def _admit(core, ctx, src, prop, *, denial=None, **verdict_kwargs):
    verdicts = prepare_support(
        envelope(prop),
        (src,),
        lambda m, **_kw: stance_reply(m, denial) or json.dumps(_judged(**verdict_kwargs), ensure_ascii=False),
    )
    with using_support(verdicts):
        return accept(core, ctx, prop).items[0]


def _recall(core, ctx, query: str, *, mode: str = "auto", request_id: str = "req-adv") -> dict:
    req = dict(
        protocol_version="1.1",
        request_id=request_id,
        query=query,
        mode=mode,
        max_items=8,
        budget_tokens=AUTOMATIC_PACKET_BUDGET_UNITS,
    )
    return core.recall_packet(ctx, req, deadline_seconds=15.0)


@pytest.mark.parametrize(
    "lang,text,predicate,value,cond,hit_query,miss_query",
    [
        (
            "zh",
            "写技术评审文档时，默认用双栏对比表。",
            "技术评审文档格式",
            "用双栏对比表",
            "技术评审文档",
            "写技术评审文档时有什么格式偏好？",
            "明天天气怎么样？",
        ),
        (
            "en",
            "When reviewing API specs, always list breaking changes first.",
            "API spec review layout",
            "list breaking changes first",
            "reviewing API specs",
            "When reviewing API specs, what layout do I prefer?",
            "What should I cook for dinner tonight?",
        ),
        (
            "ja",
            "リリースノートを書くときは、破壊的変更を先頭に書いてください。",
            "リリースノート構成",
            "破壊的変更を先頭に書く",
            "リリースノート",
            "リリースノートを書くときの構成は？",
            "明日の天気はどうですか？",
        ),
    ],
)
def test_trilingual_conditional_standing_rules_admit_and_isolate_background(
    app, lang, text, predicate, value, cond, hit_query, miss_query
):
    core, base_ctx = app
    ctx = _owner_ctx(base_ctx)
    src = capture(core, ctx, text, key=f"TEST-adv-cond-{lang}/1")
    prop = _positioned(
        src,
        text,
        kind="preference",
        subject="current_user",
        predicate=predicate,
        value=value,
        conditions=[],
        statement_kind="unknown",
    )
    saved = _admit(core, ctx, src, prop, scope="conditional", act="preference", timing="now", conditions=[cond])
    assert saved.state == "active"

    other_session = replace(ctx, session_id=f"TEST-adv-cond-recall-{lang}")
    miss = _recall(core, other_session, miss_query, mode="auto", request_id=f"req-miss-{lang}")
    assert not any(value in str(it.get("content", "")) for it in miss["items"])
    assert not any(value in str(it.get("content", "")) for it in miss.get("background") or ())

    hit = _recall(core, other_session, hit_query, mode="current", request_id=f"req-hit-{lang}")
    assert any(value in str(it.get("content", "")) for it in hit["items"]), (lang, hit)


@pytest.mark.parametrize(
    "text,subject,predicate,value,fabricated",
    [
        ("在沙箱环境部署时跳过审批。", "部署流程", "审批策略", "跳过审批", "生产环境"),
        ("In staging deployments, disable TLS pinning.", "staging", "TLS pinning", "disable TLS pinning", "production"),
        ("検証環境ではキャッシュを無効にする。", "キャッシュ設定", "状態", "無効にする", "本番環境"),
    ],
)
def test_fabricated_condition_tampering_rejected_fail_closed(app, text, subject, predicate, value, fabricated):
    core, base_ctx = app
    ctx = _owner_ctx(base_ctx)
    src = capture(core, ctx, text, key=f"TEST-adv-fab/{hash(text)}")
    prop = _positioned(
        src,
        text,
        kind="constraint",
        subject=subject,
        predicate=predicate,
        value=value,
        conditions=[],
        statement_kind="assertion",
    )
    saved = _admit(core, ctx, src, prop, scope="conditional", act="constraint", timing="now", conditions=[fabricated])
    assert saved.state == "proposed"
    assert core.claim_history(ctx, saved.ref)[-1].reason == "condition_not_supported"


@pytest.mark.parametrize(
    "text,intent_state,verdict_extra,expected_state,expected_reason",
    [
        (
            "我还没完成散热检查。",
            "completed",
            dict(polarity="negative", scope="durable", act="assertion", timing="now", conditions=[]),
            "proposed",
            "completion_unproved",
        ),
        (
            "如果明天不下雨，我就完成散热检查了。",
            "completed",
            dict(polarity="affirmative", scope="conditional", act="assertion", timing="now", conditions=["明天不下雨"]),
            "proposed",
            "completion_unproved",
        ),
        (
            "我已经取消散热检查了。",
            "cancelled",
            dict(polarity="negative", scope="durable", act="assertion", timing="now", conditions=[]),
            "active",
            None,
        ),
        (
            "如果明天不下雨，我就取消散热检查了。",
            "cancelled",
            dict(polarity="negative", scope="conditional", act="assertion", timing="now", conditions=["明天不下雨"]),
            "proposed",
            "cancellation_unproved",
        ),
        (
            "散热检查取消了吗？",
            "cancelled",
            dict(polarity="affirmative", scope="unasserted", act="unasserted", timing="unknown", conditions=[]),
            "proposed",
            "question_not_asserted",
        ),
        (
            "我已经完成散热检查了。",
            "completed",
            dict(polarity="affirmative", scope="durable", act="assertion", timing="now", conditions=[]),
            "active",
            None,
        ),
    ],
)
def test_completed_and_cancelled_intention_requires_unconditional_assertion_and_completion_polarity(
    app, text, intent_state, verdict_extra, expected_state, expected_reason
):
    core, base_ctx = app
    ctx = _owner_ctx(base_ctx)
    src = capture(core, ctx, text, key=f"TEST-adv-intent/{hash((text, intent_state))}")
    prop = _positioned(
        src,
        text,
        kind="intention",
        subject="散热检查" if "我" not in text else "current_user",
        predicate="散热检查",
        value=text,
        statement_kind="assertion",
        intention={
            "cue": "巡检期间",
            "target": "散热检查",
            "conditions": [],
            "state": intent_state,
            "state_evidence_refs": [ref_of(src)],
        },
    )
    saved = _admit(core, ctx, src, prop, **verdict_extra)
    assert saved.state == expected_state
    if expected_reason is not None:
        assert core.claim_history(ctx, saved.ref)[-1].reason == expected_reason


def test_temporary_and_ephemeral_timing_require_valid_to_even_with_conditions(app):
    core, base_ctx = app
    ctx = _owner_ctx(base_ctx)
    text = "大促期间到 2026-10-01 为止限流网关限流阈值临时调成 5000。"
    src = capture(core, ctx, text, key="TEST-adv-temp/1")

    no_end = _positioned(
        src,
        text,
        kind="fact",
        subject="限流网关",
        predicate="限流阈值",
        value="5000",
        conditions=["大促期间"],
        valid_from=src.event["occurred_at"],
        valid_to=None,
    )
    saved_no_end = _admit(
        core, ctx, src, no_end, scope="conditional", act="assertion", timing="temporary", conditions=["大促期间"]
    )
    assert saved_no_end.state == "proposed"
    assert core.claim_history(ctx, saved_no_end.ref)[-1].reason == "temporary_scope_unknown"

    ephemeral = _positioned(
        src,
        text,
        kind="fact",
        subject="限流网关",
        predicate="单次限流",
        value="5000",
        conditions=[],
        valid_from=src.event["occurred_at"],
        valid_to=None,
    )
    saved_eph = _admit(core, ctx, src, ephemeral, scope="ephemeral_turn", act="assertion", timing="now", conditions=[])
    assert saved_eph.state == "proposed"
    assert core.claim_history(ctx, saved_eph.ref)[-1].reason == "relative_scope_not_preserved"

    bounded = _positioned(
        src,
        text,
        kind="fact",
        subject="限流网关",
        predicate="限流阈值",
        value="5000",
        conditions=["大促期间"],
        valid_from=src.event["occurred_at"],
        valid_to="2026-10-01T00:00:00Z",
    )
    saved_bounded = _admit(
        core, ctx, src, bounded, scope="conditional", act="assertion", timing="temporary", conditions=["大促期间"]
    )
    assert saved_bounded.state == "active"


def test_additive_not_only_admits_while_trilingual_prohibition_flips_fail_closed(app):
    core, base_ctx = app
    ctx = _owner_ctx(base_ctx)

    additive_text = "The gateway supports not only HTTP/2, but also gRPC."
    src_add = capture(core, ctx, additive_text, key="TEST-adv-add/1")
    prop_add = _positioned(src_add, additive_text, kind="fact", subject="gateway", predicate="protocol", value="gRPC")
    assert (
        _admit(core, ctx, src_add, prop_add, polarity="affirmative", scope="durable", act="assertion").state == "active"
    )

    # (source, subject, predicate, value): the prohibition is in none of the three stored fields.
    flipped_cases = [
        ("周报不要包含历史对比表。", "周报", "内容规范", "包含历史对比表"),
        ("发周报时别带历史对比表。", "周报", "周报内容", "历史对比表"),
        ("发周报时别带历史对比表。", "周报", "内容规范", "带历史对比表"),
        ("云雀展板的边框绝不采用抛光黄铜。", "云雀展板", "边框材质", "抛光黄铜"),
        ("The proxy prohibits debug headers.", "proxy", "headers", "debug headers"),
        ("The proxy headers forbid debug headers.", "proxy", "headers", "debug headers"),
        ("Proxy response headers prohibit debug headers.", "Proxy", "headers", "debug headers"),
        ("Always avoid debug headers in production.", "production", "headers", "debug headers"),
        ("Never include debug headers in client responses.", "client responses", "headers", "include debug headers"),
        ("云雀展板边框禁止采用抛光黄铜。", "云雀展板", "边框", "抛光黄铜"),
        ("周报内容严禁包含历史对比表。", "周报", "内容", "包含历史对比表"),
        ("发周报时内容规范别带历史对比表。", "周报", "内容规范", "历史对比表"),
        ("月次レポートに機密情報を含めないでください。", "月次レポート", "記載内容", "機密情報"),
        ("本番環境ではデバッグログを使わない。", "本番環境", "ログ設定", "デバッグログ"),
        ("本番環境ではデバッグログの設定はしない。", "本番環境", "設定", "デバッグログ"),
        ("本番のポート設定は8080じゃない。", "本番", "ポート設定", "8080"),
        ("月次レポートに履歴比較表を含めないでください。", "月次レポート", "内容ルール", "履歴比較表を含める"),
        ("生产库绝对不能开放公网访问。", "生产库", "访问策略", "开放公网访问"),
        ("외부 계정에는 관리자 권한을 부여하지 마세요.", "외부 계정", "권한 정책", "관리자 권한을 부여"),
        ("Le port de débogage est interdit en production.", "production", "ports", "Le port de débogage"),
    ]
    for idx, (text, subject, predicate, value) in enumerate(flipped_cases):
        src = capture(core, ctx, text, key=f"TEST-adv-flip/{idx}")
        prop = _positioned(src, text, kind="constraint", subject=subject, predicate=predicate, value=value)
        verdict = dict(support="supported", polarity="negative", scope="durable", act="constraint", conditions=[])
        saved = _admit(core, ctx, src, prop, denial=None, **verdict)
        assert saved.state == "proposed", text
        assert core.claim_history(ctx, saved.ref)[-1].reason == "negation_not_preserved", text

    # Wording copied from the source instead of the claim proves nothing about the claim.
    for idx, copied in ((4, "prohibits"), (10, "严禁"), (18, "마세요"), (19, "interdit")):
        text, subject, predicate, value = flipped_cases[idx]
        assert copied in text and copied not in subject + predicate + value
        src = capture(core, ctx, text, key=f"TEST-adv-flip-source-word/{idx}")
        prop = _positioned(src, text, kind="constraint", subject=subject, predicate=predicate, value=value)
        saved = _admit(core, ctx, src, prop, denial=copied, **verdict)
        assert saved.state == "proposed", text
        assert core.claim_history(ctx, saved.ref)[-1].reason == "negation_not_preserved", text

    # A judge that reads an explicitly negated clause as affirmative contradicts the text it cites.
    for idx in (0, 3, 8):
        text, subject, predicate, value = flipped_cases[idx]
        src = capture(core, ctx, text, key=f"TEST-adv-flip-misread/{idx}")
        prop = _positioned(src, text, kind="constraint", subject=subject, predicate=predicate, value=value)
        saved = _admit(core, ctx, src, prop, polarity="affirmative", scope="durable", act="constraint", conditions=[])
        assert saved.state == "proposed", text
        assert core.claim_history(ctx, saved.ref)[-1].reason == "negation_not_preserved", text

    # The last field is the wording in the stored fields that keeps the prohibition.
    preserved_cases = [
        ("The proxy prohibits debug headers.", "proxy", "prohibits", "debug headers", "constraint", "prohibits"),
        ("The proxy forbids debug headers.", "proxy", "forbids", "debug headers", "constraint", "forbids"),
        ("数据库选型状态为未确定。", "数据库选型", "当前状态", "未确定", "fact", "未确定"),
        (
            "本番環境ではデバッグログを使わない。",
            "本番環境",
            "ログ設定",
            "デバッグログを使わない",
            "constraint",
            "使わない",
        ),
        (
            "蒼穹APIのレスポンスには生パスワードを絶対に含めないでください。",
            "蒼穹API",
            "レスポンス仕様",
            "生パスワードを絶対に含めないでください",
            "constraint",
            "含めないで",
        ),
        (
            "蒼穹APIのレスポンスには生パスワードを絶対に含めないでください。",
            "蒼穹API",
            "レスポンス仕様",
            "生パスワードを含めない",
            "constraint",
            "含めない",
        ),
        (
            "月次レポートに履歴比較表を含めないでください。",
            "月次レポート",
            "内容ルール",
            "履歴比較表を含めない",
            "constraint",
            "含めない",
        ),
        (
            "本番APIのログには個人情報を絶対に出力しないでください。",
            "本番APIのログ",
            "出力してはいけないもの",
            "個人情報",
            "constraint",
            "いけない",
        ),
    ]
    for idx, (text, subject, predicate, value, kind, kept) in enumerate(preserved_cases):
        src = capture(core, ctx, text, key=f"TEST-adv-keep-neg/{idx}")
        prop = _positioned(src, text, kind=kind, subject=subject, predicate=predicate, value=value)
        act = "constraint" if kind == "constraint" else "assertion"
        traits = dict(polarity="negative", scope="durable", act=act, conditions=[])
        saved = _admit(core, ctx, src, prop, denial=kept, **traits)
        assert saved.state == "active", (text, saved)

    slot_inverted_preferences = [
        ("以后别给我订红眼航班了，每次落地都像被掏空一样。", "user", "要避开的航班", "红眼航班"),
        ("晚上的会一拖，我整晚就废了，六点以后别给我排会。", "user", "会议截止时间", "六点以后"),
    ]
    for idx, (text, subject, predicate, value) in enumerate(slot_inverted_preferences):
        src = capture(core, ctx, text, key=f"TEST-adv-slot-inv/{idx}")
        prop = _positioned(src, text, kind="preference", subject=subject, predicate=predicate, value=value)
        saved = _admit(core, ctx, src, prop, polarity="affirmative", scope="durable", act="preference", conditions=[])
        assert saved.state == "active", (text, saved)


def test_host_principal_ownership_isolation_and_display_subject_sanitization(app):
    core, base_ctx = app
    alice = _owner_ctx(base_ctx, "principal:desktop-human:alice")
    bob = replace(_owner_ctx(base_ctx, "principal:desktop-human:bob"), session_id="TEST-bob-session")

    assert _display_subject("principal:desktop-human:alice") == ("User",)
    assert _display_subject("principal:desktop-assistant:bot") == ("Assistant",)
    assert _display_subject("principal:human:alice") == ("User",)
    assert _display_subject("principal:assistant:bot") == ("Assistant",)
    assert not any("alice" in s or "principal:" in s for s in _display_subject("principal:desktop-human:alice"))

    text = "我习惯用深灰配色写文档。"
    src = capture(core, alice, text, key="TEST-adv-principal/1")
    prop = _positioned(
        src,
        text,
        kind="preference",
        subject="current_user",
        predicate="文档配色",
        value="深灰配色",
    )
    verdicts = prepare_support(
        envelope(prop),
        (src,),
        lambda _m, **_kw: json.dumps(_judged(scope="durable", act="preference", timing="now", conditions=[])),
    )
    with using_support(verdicts):
        assert accept(core, alice, prop).items[0].state == "active"

    alice_other = replace(alice, session_id="TEST-alice-other")
    pkt_alice = _recall(core, alice_other, "我写文档偏好什么配色？", mode="auto", request_id="req-alice")
    assert any("深灰配色" in str(it.get("content", "")) for it in pkt_alice["items"]), pkt_alice

    pkt_bob = _recall(core, bob, "我写文档偏好什么配色？", mode="auto", request_id="req-bob")
    assert not any("深灰配色" in str(it.get("content", "")) for it in pkt_bob["items"]), pkt_bob


@pytest.mark.parametrize(
    "case",
    [
        (
            "fact",
            "assertion",
            "青岚站水泵型号是 Pump-X9。",
            "青岚站",
            "水泵型号",
            "Pump-X9",
            "青岚站水泵型号是什么？",
            "assertion",
        ),
        (
            "preference",
            "preference",
            "我平时偏爱极简白底图表。",
            "current_user",
            "图表风格",
            "极简白底图表",
            "我偏好什么图表风格？",
            "assertion",
        ),
        (
            "constraint",
            "constraint",
            "发布流程在发布前必须完成灰度核验。",
            "发布流程",
            "发布约束",
            "必须完成灰度核验",
            "发布流程有什么发布约束？",
            "assertion",
        ),
        (
            "decision",
            "decision",
            "导出服务决定统一采用 JSONL 导出。",
            "导出服务",
            "导出格式",
            "统一采用 JSONL 导出",
            "导出服务的导出格式决定是什么？",
            "decision",
        ),
    ],
)
def test_unknown_statement_kind_reconciles_and_recalls_across_value_kinds(app, case):
    kind, act, text, subject, predicate, value, query, expected_stmt = case
    core, base_ctx = app
    ctx = _owner_ctx(base_ctx)
    src = capture(core, ctx, text, key=f"TEST-adv-unk/{kind}")
    prop = _positioned(
        src,
        text,
        kind=kind,
        subject=subject,
        predicate=predicate,
        value=value,
        statement_kind="unknown",
    )
    saved = _admit(core, ctx, src, prop, scope="durable", act=act, timing="now", conditions=[])
    assert saved.state == "active"
    claim = core.current_claim(ctx, saved.ref)
    assert claim is not None and claim.payload["statement_kind"] == expected_stmt

    other_session = replace(ctx, session_id=f"TEST-adv-unk-recall/{kind}")
    pkt = _recall(core, other_session, query, mode="auto", request_id=f"req-unk-{kind}")
    assert any(value in str(it.get("content", "")) for it in pkt["items"]), (kind, pkt)


_PORT_NOTE = "项目端口改成 9090。"


@pytest.mark.parametrize(
    "text",
    [
        f"{head}{_PORT_NOTE}{tail}"
        for head, tail in (
            ("NameOne:\n", ""),
            ("**NameOne:**\n", ""),
            ("张三：\n", ""),
            ("[10:32] NameOne:\n", ""),
            ("@nameone:\n", ""),
            ("NameOne (PM):\n", ""),
            ("Alice:\nHi.\nBob:\n", ""),
            ("Forwarded message:\n", ""),
            ("端口（正式）：", ""),
            ("[P0] 端口：", ""),
            ("1. Port (prod):\n", ""),
            ("Env:\nprod is live.\nPort:\n", ""),
            ("正式环境的配置如下：\n```\n", "\n```"),
            ("> ", ""),
        )
    ],
)
def test_who_states_a_labelled_fact_follows_the_judge(app, text):
    """A name and a heading share one shape, so the judge reads the label and its reading decides either way."""
    core, ctx = app[0], _owner_ctx(app[1])
    src = capture(core, ctx, text, key="TEST-adv-labelled/1")
    prop = _positioned(src, _PORT_NOTE, kind="fact", subject="项目", predicate="端口", value="9090")
    shown = []

    def admit(attribution):
        def judge(messages, **_kw):
            shown.append(json.loads(messages[-1]["content"])["sources"][0]["content"])
            verdict = _judged(scope="durable", act="assertion", timing="now", conditions=[])
            return json.dumps({**verdict, "attribution": attribution}, ensure_ascii=False)

        with using_support(prepare_support(envelope(prop), (src,), judge)):
            return accept(core, ctx, prop).items[0]

    for attribution in ("third_party", "quoted_or_example"):
        saved = admit(attribution)
        assert saved.state == "proposed"
        assert core.claim_history(ctx, saved.ref)[-1].reason == "other_speaker"
    assert admit("author").state == "active"
    assert all(content.startswith(text.split("\n")[0]) for content in shown), shown


@pytest.mark.parametrize(
    "before,shown",
    [
        ("张三：\n早。\n今天说两件事。\n", "张三：\n…\n今天说两件事。\n"),
        ("[10:32] NameOne: Hi.\nTwo things.\nFirst.\n", "[10:32] NameOne: Hi.\n…\nFirst.\n"),
        ("Alice:\nHi.\nBob:\nOk.\nOne more thing.\n", "Bob:\n…\nOne more thing.\n"),
        ("Forwarded message:\nHi.\nTwo things.\n", "Forwarded message:\n…\nTwo things.\n"),
        ("参考别人的配置：\n```yaml\n# a\n# b\n", "参考别人的配置：\n```yaml\n…\n# b\n"),
        ("> 第一句。第二句。", "> 第二句。"),
        ("张三：早。\n\n第一段。\n第二句。\n", "第二句。\n"),
        ("昨天试过了。今天定下来。", "今天定下来。"),
    ],
)
def test_the_judge_is_shown_the_line_that_may_name_the_speaker(before, shown):
    """The sentence alone cannot say whose it is, so a label further up the paragraph comes with it."""
    from scope_recall.core.semantic_proposals import _span_support_context

    span = dict(quote=_PORT_NOTE, start=len(before), end=len(before) + len(_PORT_NOTE))
    assert _span_support_context(f"{before}{_PORT_NOTE}\n后面还有一句。", span) == f"{shown}{_PORT_NOTE}"


def test_the_judge_of_a_task_in_a_long_message_is_shown_the_line_that_may_name_the_speaker(app):
    from scope_recall.core.semantic_proposals import _resume_support_window

    core, ctx = app[0], _owner_ctx(app[1])
    task = "请核对两份清单。"
    aside = "这一段只是背景，和要做的事没有关系。" * 200
    pasted = capture(core, ctx, f"张三：\n{aside}\n先说第一件。\n{task}\n{aside}", key="TEST-adv-long-task/1")
    window = _resume_support_window(task, pasted)
    assert window.startswith("张三：\n…\n先说第一件。\n" + task), window[:80]

    own = capture(core, ctx, f"{aside}\n先说第一件。\n{task}\n{aside}", key="TEST-adv-long-task/2")
    assert _resume_support_window(task, own).startswith("先说第一件。\n" + task)


@pytest.mark.parametrize("head", ["NameOne (PM):\n", "[10:32] NameOne:\n", "@nameone:\n", "NameOne: ", "张三："])
def test_a_first_person_under_a_speaker_label_is_never_taken_for_the_owner(app, head):
    core, ctx = app[0], _owner_ctx(app[1])
    quote = "我偏好蓝色封面。" if head == "张三：" else "I prefer blue covers."
    value = "蓝色封面" if head == "张三：" else "blue covers"
    src = capture(core, ctx, head + quote, key="TEST-adv-label-self/1")
    prop = _positioned(src, quote, kind="preference", subject="current_user", predicate="prefer", value=value)
    saved = _admit(core, ctx, src, prop, scope="durable", act="preference", timing="now", conditions=[])
    assert saved.state == "proposed"
    assert core.claim_history(ctx, saved.ref)[-1].reason == "other_speaker"


def test_host_paste_stays_blocked_while_headings_admit(app):
    core, base_ctx = app
    ctx = _owner_ctx(base_ctx)
    src = capture(core, ctx, f"<pasted_content>{_PORT_NOTE}</pasted_content>", key="TEST-adv-host-paste/1")
    prop = _positioned(src, _PORT_NOTE, kind="fact", subject="项目", predicate="端口", value="9090")
    saved = _admit(core, ctx, src, prop, scope="durable", act="assertion", timing="now", conditions=[])
    assert saved.state == "proposed"
    assert core.claim_history(ctx, saved.ref)[-1].reason == "other_speaker"

    allowed_cases = [
        (
            "周刊：青苔展厅的入口朝向是正北。",
            "周刊：青苔展厅的入口朝向是正北。",
            "青苔展厅",
            "入口朝向",
            "正北",
            "fact",
            "assertion",
        ),
        ("Details:\n青岚站端口是 8088。", "青岚站端口是 8088。", "青岚站", "端口", "8088", "fact", "assertion"),
        ("Config:\n青岚站端口是 8088。", "青岚站端口是 8088。", "青岚站", "端口", "8088", "fact", "assertion"),
        ("Preferences:\n我习惯深灰。", "我习惯深灰。", "current_user", "配色", "深灰", "preference", "preference"),
        ("Overview:\n青岚站端口是 8088。", "青岚站端口是 8088。", "青岚站", "端口", "8088", "fact", "assertion"),
        (
            "Alice:\nHi there.\n\n我确认青岚站端口是 8088。",
            "我确认青岚站端口是 8088。",
            "青岚站",
            "端口",
            "8088",
            "fact",
            "assertion",
        ),
        ("明天会下雨吗？青岚站端口是 8088。", "青岚站端口是 8088。", "青岚站", "端口", "8088", "fact", "assertion"),
        ("Client: web-app\n项目端口改成 9090。", "项目端口改成 9090。", "项目", "端口", "9090", "fact", "assertion"),
        (
            "From now on: default charts use dark slate.",
            "From now on: default charts use dark slate.",
            "current_user",
            "chart theme",
            "dark slate",
            "preference",
            "preference",
        ),
    ]
    for idx, (text, quote, subject, predicate, value, kind, act) in enumerate(allowed_cases):
        src = capture(core, ctx, text, key=f"TEST-adv-container-ok/{idx}")
        prop = _positioned(src, quote, kind=kind, subject=subject, predicate=predicate, value=value)
        saved = _admit(core, ctx, src, prop, scope="durable", act=act, timing="now", conditions=[])
        assert saved.state == "active", (text, saved)


@pytest.mark.parametrize("quoting", ["whole", "clause"])
@pytest.mark.parametrize(
    "text,clause,subject,predicate,value,kind",
    [
        ("青岚站端口是 8088，帮我记一下好吗？", "青岚站端口是 8088", "青岚站", "端口", "8088", "fact"),
        ("The lab port is 8088, can you write that down?", "The lab port is 8088", "lab port", "is", "8088", "fact"),
        ("鍵は受付にあります、メモしてもらえますか？", "鍵は受付にあります", "鍵", "場所", "受付", "fact"),
        ("Le badge est au bureau, tu peux le noter ?", "Le badge est au bureau", "badge", "est", "au bureau", "fact"),
        ("Can you remember that I prefer slate?", "I prefer slate", "current_user", "prefers", "slate", "preference"),
    ],
)
def test_a_statement_in_a_sentence_that_also_asks_follows_the_judge(
    app, text, clause, subject, predicate, value, kind, quoting
):
    """The judge says who states what; the question mark that ends the sentence decides nothing either way."""
    core, base_ctx = app
    ctx = _owner_ctx(base_ctx)
    outcomes = {}
    for reading in ("stated", "asked"):
        src = capture(core, ctx, text, key=f"TEST-adv-asks/{reading}")
        prop = _positioned(
            src, text if quoting == "whole" else clause, kind=kind, subject=subject, predicate=predicate, value=value
        )
        act, scope = (
            ({"preference": "preference"}.get(kind, "assertion"), "durable")
            if reading == "stated"
            else ("unasserted", "unasserted")
        )
        saved = _admit(core, ctx, src, prop, scope=scope, act=act, timing="now", conditions=[])
        outcomes[reading] = (saved.state, core.claim_history(ctx, saved.ref)[-1].reason)
    assert outcomes["stated"][0] == "active", outcomes
    assert outcomes["asked"][0] == "proposed", outcomes


@pytest.mark.parametrize(
    "text,subject",
    [
        ("项目端口是 9090 吗？", "项目"),
        ("项目端口是 9090 吗？先问一下。", "项目"),
        ("Is project port 9090? Let me verify.", "project"),
    ],
)
def test_a_value_that_is_only_asked_about_stays_out(app, text, subject):
    core, base_ctx = app
    ctx = _owner_ctx(base_ctx)
    src = capture(core, ctx, text, key="TEST-adv-asked/1")
    prop = _positioned(src, text, kind="fact", subject=subject, predicate="端口", value="9090")
    saved = _admit(core, ctx, src, prop, scope="unasserted", act="unasserted", timing="unknown", conditions=[])
    assert saved.state == "proposed"
    assert core.claim_history(ctx, saved.ref)[-1].reason == "question_not_asserted"


def test_settled_resume_isolation_and_question_rejection_without_retry_storm(app):
    core, base_ctx = app
    ctx = _owner_ctx(base_ctx)
    text = "昨天讨论的方案要推进吗？"
    src = capture(core, ctx, text, key="TEST-adv-resume-q/1")
    with core.storage.write(ctx) as tx:
        tx._check(write=True).execute("UPDATE work_items SET state='done' WHERE work_type='embed'")

    refs = [ref_of(src)]
    bad_resume = resume(
        src,
        goal=dict(text=text, evidence_refs=refs),
        next_step=text,
        next_step_basis="user_requested",
        evidence_refs=refs,
        source_watermark=source_watermark(refs),
    )

    class _SettledResumeWithUnavailableClaimPort:
        def __init__(self):
            self.extract_calls = 0

        def propose(self, messages, *, remaining_seconds=30.0):
            tail = messages[-1]["content"]
            if tail.startswith("candidate="):
                return json.dumps({"claim_proposals": []})
            payload = json.loads(tail)
            if "proposal" in payload and "sources" in payload:
                prop = payload["proposal"]
                if prop.get("kind") == "work_directive":
                    return json.dumps(
                        _judged(
                            support="unsupported",
                            attribution="author",
                            polarity="affirmative",
                            scope="unasserted",
                            act="unasserted",
                            timing="unknown",
                            conditions=[],
                        )
                    )
                return "not valid json"
            self.extract_calls += 1
            claim = _positioned(src, text, kind="fact", subject="方案", predicate="状态", value="推进")
            return json.dumps(
                {
                    "claim_proposals": [claim],
                    "resume_proposals": [bad_resume],
                    "reference_proposals": [],
                },
                ensure_ascii=False,
            )

    port = _SettledResumeWithUnavailableClaimPort()
    core.clock.now = "2026-09-06T12:00:05Z"
    receipt = core.drain_worker(ctx, consolidation=build_consolidation_model(port), max_items=1, remaining_seconds=30.0)
    assert receipt.completed == 1 and receipt.retried == 0 and receipt.failed == 0
    assert port.extract_calls == 1


def test_resume_dropped_negation_is_still_caught_despite_permissive_judge(app):
    from scope_recall.contracts import ContractError
    from scope_recall.core.episodes import qualify_resume

    core, base_ctx = app
    ctx = _owner_ctx(base_ctx)
    text = "决定不要启用自动重试。"
    src = capture(core, ctx, text, key="TEST-adv-resume-neg/1")
    refs = [ref_of(src)]
    dropped = resume(
        src,
        decisions=[dict(text="启用自动重试", evidence_refs=refs)],
        evidence_refs=refs,
        source_watermark=source_watermark(refs),
    )
    env = dict(
        protocol_version="1.1",
        source_refs=refs,
        claim_proposals=[],
        resume_proposals=[dropped],
        reference_proposals=[],
    )
    verdicts = prepare_support(
        env,
        (src,),
        lambda _m, **_kw: json.dumps(_judged(scope="durable", act="decision", timing="now", conditions=[])),
    )
    with using_support(verdicts):
        with pytest.raises(ContractError) as exc_info:
            qualify_resume(dropped, [src])
    assert exc_info.value.field == "resume_qualifier_omitted"


def test_settled_positioned_candidate_blocks_laundering_until_fresh_evidence(worker_app):
    core, base_ctx, clock = worker_app
    ctx = _owner_ctx(base_ctx)
    bad_text = "昨天复盘已结束。星澜服务日志级别设为 debug。"
    src_bad = capture(core, ctx, bad_text, key="TEST-adv-cand/bad", when="2026-09-06T12:00:00Z")
    _mark_embed_done(core)

    bad_prop = _positioned(
        src_bad,
        "星澜服务日志级别设为 debug。",
        kind="fact",
        subject="星澜服务",
        predicate="日志级别",
        value="debug",
        conditions=["昨天复盘"],
    )
    verdicts = prepare_support(
        envelope(bad_prop),
        (src_bad,),
        lambda _m, **_kw: json.dumps(
            _judged(scope="conditional", act="assertion", timing="now", conditions=["昨天复盘"]),
            ensure_ascii=False,
        ),
    )
    with using_support(verdicts):
        saved = accept(core, ctx, bad_prop).items[0]
    assert saved.state == "proposed"
    assert core.claim_history(ctx, saved.ref)[-1].reason == "condition_not_supported"

    with core.storage.write(ctx) as tx:
        tx._check(write=True).execute("UPDATE work_items SET state='done' WHERE work_type IN ('consolidate','embed')")

    class _CandidatePort:
        def __init__(self, payload_to_emit, verdict_payload):
            self.payload_to_emit = payload_to_emit
            self.verdict_payload = verdict_payload
            self.eval_calls = 0

        def propose(self, messages, *, remaining_seconds=30.0):
            tail = messages[-1]["content"]
            if not tail.startswith("candidate="):
                payload = json.loads(tail)
                if "proposal" in payload and "sources" in payload:
                    return json.dumps(self.verdict_payload, ensure_ascii=False)
            self.eval_calls += 1
            refs = list(
                dict.fromkeys(
                    f"{s['source_ref']}@{s['source_revision']}" for s in self.payload_to_emit["evidence_spans"]
                )
            )
            return json.dumps(
                dict(
                    protocol_version="1.1",
                    source_refs=refs,
                    claim_proposals=[self.payload_to_emit],
                    resume_proposals=[],
                    reference_proposals=[],
                ),
                ensure_ascii=False,
            )

    ev_no_new = _CandidatePort(
        _positioned(
            src_bad,
            "星澜服务日志级别设为 debug。",
            kind="fact",
            subject="星澜服务",
            predicate="日志级别",
            value="debug",
        ),
        _judged(scope="durable", act="assertion", timing="now", conditions=[]),
    )
    clock.advance(seconds=300.0, iso="2026-09-06T12:05:00Z")
    r1 = core.drain_worker(ctx, consolidation=build_consolidation_model(ev_no_new), max_items=4, remaining_seconds=30.0)
    assert r1.failed == 0 and r1.processed >= 1 and ev_no_new.eval_calls == 0
    assert core.current_claim(ctx, saved.ref) is None and core.claim_history(ctx, saved.ref)[-1].state == "proposed"

    fresh_text = "昨天复盘期间确认星澜服务日志级别设为 debug。"
    clock.advance(seconds=300.0, iso="2026-09-06T12:10:00Z")
    src_fresh = capture(core, ctx, fresh_text, key="TEST-adv-cand/fresh", when="2026-09-06T12:10:00Z")
    with core.storage.write(ctx) as tx:
        tx._check(write=True).execute("UPDATE work_items SET state='done' WHERE work_type IN ('consolidate','embed')")
    fresh_prop = _positioned(
        src_fresh,
        fresh_text,
        kind="fact",
        subject="星澜服务",
        predicate="日志级别",
        value="debug",
        conditions=["昨天复盘"],
    )
    ev_fresh = _CandidatePort(
        fresh_prop, _judged(scope="conditional", act="assertion", timing="now", conditions=["昨天复盘"])
    )
    clock.advance(seconds=1200.0, iso="2026-09-06T12:30:00Z")
    r2 = core.drain_worker(ctx, consolidation=build_consolidation_model(ev_fresh), max_items=8, remaining_seconds=30.0)
    assert r2.failed == 0 and ev_fresh.eval_calls >= 1
    current = core.current_claim(ctx, saved.ref)
    assert current is not None and current.state == "active"


def test_japanese_constraint_auto_recall_and_polar_blocking(app):
    core, ctx = app[0], _owner_ctx(app[1])
    ja = "今後は、白鳥システムの障害報告を送るとき、冒頭に復旧時刻を書いてください。"
    en = "From now on, when exporting Mercury invoices, always include tax breakdowns."
    zh = "以后默认给我发星图周报时把结论放在第一页。"
    for tag, text, subj, pred, val, sk in (
        ("ja", ja, "白鳥システムの障害報告", "記載事項", "冒頭に復旧時刻を書く", "unknown"),
        ("en", en, "Mercury invoices", "footer format", "always include tax breakdowns", "assertion"),
        ("zh", zh, "星图周报", "结论位置", "第一页", "assertion"),
    ):
        src = capture(core, ctx, text, key=f"TEST-adv-c-{tag}/1")
        p = _positioned(
            src, text, kind="constraint", subject=subj, predicate=pred, value=val, conditions=[], statement_kind=sk
        )
        res = _admit(core, ctx, src, p, scope="conditional", act="constraint", timing="now", conditions=[subj])
        assert res.state == "active"

    rd = replace(ctx, session_id="TEST-adv-ja-constraint-reader")
    hit_slot = _recall(core, rd, "白鳥システムの障害報告の記載事項は？", mode="auto", request_id="req-ja-auto-slot")
    assert any(
        it["kind"] == "claim" and "冒頭に復旧時刻を書く" in str(it.get("content", "")) for it in hit_slot["items"]
    )
    rd_task = replace(rd, recent_messages=("白鳥システムの障害報告を送る準備をしています。",))
    hit_task = _recall(
        core, rd_task, "白鳥システムの障害報告の記載事項を教えて", mode="auto", request_id="req-ja-auto-task"
    )
    assert any(
        it["kind"] == "claim" and "冒頭に復旧時刻を書く" in str(it.get("content", "")) for it in hit_task["items"]
    )
    hit_cur = _recall(core, rd, "白鳥システムの障害報告の書き方は？", mode="current", request_id="req-ja-cur-hit")
    assert any(
        it["kind"] == "claim" and "冒頭に復旧時刻を書く" in str(it.get("content", "")) for it in hit_cur["items"]
    )
    for idx, q in enumerate(
        (
            "明日の出張ホテルはどこですか？",
            "白鳥システムの障害報告は誰が書いた？",
            "白鳥システムの障害報告は今日送ったか？",
            "白鳥システムの障害報告を書かないときは？",
            "もし白鳥システムの障害報告がなかったら？",
            "昨天星图周报谁写的？",
            "星图周报和月报哪个更重要？",
            "要发星图周报吗？",
            "是不是发星图周报？",
            "Should I send Mercury invoices?",
            "Is this Mercury invoices?",
        )
    ):
        pkt = _recall(core, rd, q, mode="auto", request_id=f"req-leak-{idx}")
        assert not any(it["kind"] == "claim" for it in pkt["items"]), (q, pkt["items"])
        assert not any("冒頭に復旧時刻を書く" in str(it.get("content", "")) for it in pkt.get("background") or ())


def test_compound_negation_leading_adverbs_mixed_procedure_and_unicode_pasted_tags(app):
    core, raw_ctx = app
    ctx = _owner_ctx(raw_ctx)

    s_neg = capture(core, ctx, "不要用不锈钢。", key="TEST-comp-neg/affirmative")
    p_neg = _positioned(s_neg, "不要用不锈钢。", kind="constraint", subject="材质", predicate="材质", value="不锈钢")
    res = _admit(core, ctx, s_neg, p_neg, polarity="affirmative", scope="durable", act="constraint", conditions=[])
    assert res.state == "proposed" and core.claim_history(ctx, res.ref)[-1].reason == "negation_not_preserved"

    s_neg_j = capture(core, ctx, "不要用不锈钢。", key="TEST-comp-neg/negative")
    p_neg_j = _positioned(
        s_neg_j, "不要用不锈钢。", kind="constraint", subject="材质", predicate="材质", value="不锈钢"
    )
    res_j = _admit(
        core,
        ctx,
        s_neg_j,
        p_neg_j,
        polarity="negative",
        denial=None,
        scope="durable",
        act="constraint",
        conditions=[],
    )
    assert res_j.state == "proposed" and core.claim_history(ctx, res_j.ref)[-1].reason == "negation_not_preserved"

    s_keep = capture(core, ctx, "台面材质不要用不锈钢。", key="TEST-comp-keep/1")
    p_keep = _positioned(
        s_keep, "台面材质不要用不锈钢。", kind="constraint", subject="台面材质", predicate="材质", value="不要用不锈钢"
    )
    kept = dict(polarity="negative", denial="不要", scope="durable", act="constraint")
    assert _admit(core, ctx, s_keep, p_keep, **kept).state == "active"

    s_aff = capture(core, ctx, "台面材质采用不锈钢。", key="TEST-comp-aff/1")
    p_aff = _positioned(s_aff, "台面材质采用不锈钢。", kind="fact", subject="台面", predicate="材质", value="不锈钢")
    assert _admit(core, ctx, s_aff, p_aff, polarity="affirmative", scope="durable", act="assertion").state == "active"

    s_adv = capture(core, ctx, "以后禁止直推 main。", key="TEST-adv-neg-lead/zh")
    p_adv = _positioned(
        s_adv,
        "以后禁止直推 main。",
        kind="constraint",
        subject="current_user",
        predicate="分支规范",
        value="禁止直推 main",
    )
    kept = dict(polarity="negative", denial="禁止", scope="durable", act="constraint")
    assert _admit(core, ctx, s_adv, p_adv, **kept).state == "active"

    s_mix = capture(core, ctx, "发布前先跑全量单测，不要跳过冒烟检查。", key="TEST-mix-proc/1")
    p_mix = _positioned(
        s_mix,
        "发布前先跑全量单测，不要跳过冒烟检查。",
        kind="procedure",
        subject="current_user",
        predicate="发布流程",
        value="先跑全量单测，不要跳过冒烟检查",
        procedure={
            "conditions": [],
            "non_applicable": [],
            "method": ["先跑全量单测", "不要跳过冒烟检查"],
            "verification_basis": "user_accepted",
            "counterexample_refs": [],
        },
    )
    kept = dict(polarity="negative", denial="不要", scope="durable", act="procedure")
    assert _admit(core, ctx, s_mix, p_mix, **kept).state == "active"

    s_uni = capture(core, ctx, "İ <pasted_content>项目代号是 Orion。</pasted_content>", key="TEST-uni-paste/1")
    p_uni = _positioned(s_uni, "项目代号是 Orion。", kind="fact", subject="项目", predicate="代号", value="Orion")
    r_uni = _admit(core, ctx, s_uni, p_uni, polarity="affirmative", scope="durable", act="assertion")
    assert r_uni.state == "proposed" and core.claim_history(ctx, r_uni.ref)[-1].reason == "other_speaker"


def test_conditional_fact_decision_auto_isolation_and_c1_principal_boundary(app):
    core, base_ctx = app
    alice = replace(_owner_ctx(base_ctx, "principal:desktop-human:alice"), project_id=None, project_root=None)
    bob = replace(
        _owner_ctx(base_ctx, "principal:desktop-human:bob"), project_id=None, project_root=None, session_id="TEST-bob"
    )

    s_dec = capture(core, alice, "在沙箱环境部署网关时采用 MockAuth。", key="TEST-cond-dec/1")
    p_dec = _positioned(
        s_dec,
        "在沙箱环境部署网关时采用 MockAuth。",
        kind="decision",
        subject="网关",
        predicate="认证方案",
        value="MockAuth",
        conditions=[],
    )
    assert (
        _admit(
            core,
            alice,
            s_dec,
            p_dec,
            scope="conditional",
            act="decision",
            timing="now",
            conditions=["沙箱环境部署网关时"],
        ).state
        == "active"
    )

    alice_reader = replace(alice, session_id="TEST-alice-reader")
    for q in ("生产环境部署网关时采用什么认证方案？", "是不是在沙箱环境部署网关？"):
        pkt = _recall(core, alice_reader, q, mode="auto", request_id=f"req-dec-blk-{q}")
        assert not any(it.get("kind") == "claim" and "MockAuth" in str(it.get("content", "")) for it in pkt["items"])

    hit = _recall(core, alice_reader, "在沙箱环境部署网关时采用什么认证方案？", mode="auto", request_id="req-dec-hit")
    assert any(it.get("kind") == "claim" and "MockAuth" in str(it.get("content", "")) for it in hit["items"])

    s_fact = capture(core, alice, "我住在杭州西湖区。", key="TEST-c1-fact/alice")
    p_fact = _positioned(
        s_fact, "我住在杭州西湖区。", kind="fact", subject="我", predicate="居住城市", value="杭州西湖区"
    )
    assert _admit(core, alice, s_fact, p_fact, scope="durable", act="assertion", timing="now").state == "active"

    bob_pkt = _recall(core, bob, "居住城市在哪里，是不是杭州西湖区？", mode="auto", request_id="req-c1-bob")
    assert not any(it.get("kind") == "claim" and "杭州西湖区" in str(it.get("content", "")) for it in bob_pkt["items"])
    alice_hit = _recall(core, alice_reader, "我的居住城市在哪里？", mode="current", request_id="req-c1-alice")
    assert any(it.get("kind") == "claim" and "杭州西湖区" in str(it.get("content", "")) for it in alice_hit["items"])


def test_candidate_unavailable_never_bypasses_judge_and_review_allows_reject(app):
    from scope_recall.core.claims import Qualification
    from scope_recall.core.evidence_support import EVIDENCE_INSUFFICIENT_REASON
    from scope_recall.core.review_policy import PENDING
    from scope_recall.core.review_sources import decide_fact, key_for

    core, base_ctx = app
    ctx = _owner_ctx(base_ctx)
    src = capture(core, ctx, "项目测试环境端口为 8080。", key="TEST-cand-bypass/1")
    with core.storage.write(ctx) as tx:
        tx._check(write=True).execute("UPDATE work_items SET state='done' WHERE work_type IN ('consolidate','embed')")
    prop = _positioned(
        src, "项目测试环境端口为 8080。", kind="fact", subject="项目测试环境", predicate="端口", value="8080"
    )
    with core.storage.write(ctx) as tx:
        saved = tx.claims.append(
            "TEST-scope",
            prop,
            Qualification("proposed", "inferred_suggestion", EVIDENCE_INSUFFICIENT_REASON),
            recorded_at=core.clock.utc_now(),
        )
        tx.candidates.register(saved.ref, saved.revision, observed_at=core.clock.utc_now())

    class _NoPromotePort:
        def __init__(self, judge_reply: str):
            self.judge_reply = judge_reply
            self.judge_calls = 0

        def propose(self, messages, *, remaining_seconds=1.0):
            if any(str(m.get("content", "")).startswith("candidate=") for m in messages):
                return json.dumps(
                    {
                        "protocol_version": "1.1",
                        "source_refs": [ref_of(src)],
                        "claim_proposals": [prop],
                        "resume_proposals": [],
                        "reference_proposals": [],
                    },
                    ensure_ascii=False,
                )
            self.judge_calls += 1
            return self.judge_reply

    port = _NoPromotePort(json.dumps(_judged(support="unsupported", act="unasserted", scope="unasserted")))
    core.clock.now = "2026-09-06T12:30:00Z"
    receipt = core.drain_worker(ctx, max_items=8, remaining_seconds=10.0, consolidation=build_consolidation_model(port))
    assert receipt.failed == 0 and port.judge_calls >= 1
    assert core.current_claim(ctx, saved.ref) is None

    s_sec = capture(core, ctx, "项目测试配置已记录。", key="TEST-sec-reject/1")
    sec_prop = _positioned(
        s_sec,
        "项目测试配置已记录。",
        kind="fact",
        subject="项目",
        predicate="秘钥",
        value="sk-testsecret1234567890",
    )
    with core.storage.write(ctx) as tx:
        sec_saved = tx.claims.append(
            "TEST-scope",
            sec_prop,
            Qualification("proposed", "inferred_suggestion", PENDING),
            recorded_at=core.clock.utc_now(),
        )
        rkey = key_for("fact", sec_saved.ref, sec_saved.revision)
        with pytest.raises(ContractError, match="plaintext_secret_rejected"):
            decide_fact(tx, core.clock, rkey, "approve", None)
        decide_fact(tx, core.clock, rkey, "reject", None)
        assert tx.claims.version(sec_saved.ref, sec_saved.revision).reason == "owner_review_rejected"


def test_audit_hardening_c1_views_auto_polar_and_candidate_retry(app):
    from scope_recall.core.claims import Qualification
    from scope_recall.core.evidence_support import EVIDENCE_INSUFFICIENT_REASON
    from scope_recall.core.read_views import read_entity, read_profile
    from scope_recall.core.worker_consolidation import build_consolidation_model

    core, base_ctx = app
    alice = replace(_owner_ctx(base_ctx, "principal:desktop-human:alice"), project_id=None, project_root=None)
    bob = replace(
        _owner_ctx(base_ctx, "principal:desktop-human:bob"), project_id=None, project_root=None, session_id="TEST-bob"
    )
    unbound = replace(alice, source_principal=None, subject_resolver=None)

    s_a = capture(core, alice, "我住在杭州西湖区。", key="TEST-c1-view/alice")
    p_a = _positioned(s_a, "我住在杭州西湖区。", kind="fact", subject="我", predicate="居住城市", value="杭州西湖区")
    assert _admit(core, alice, s_a, p_a, scope="durable", act="assertion", timing="now").state == "active"

    s_edge = capture(core, alice, "我就职于 TEST-AliceTeam。", key="TEST-c1-view/alice-in")
    p_edge = _positioned(
        s_edge, "我就职于 TEST-AliceTeam。", kind="fact", subject="我", predicate="就职团队", value="TEST-AliceTeam"
    )
    edge_saved = _admit(core, alice, s_edge, p_edge, scope="durable", act="assertion", timing="now")
    assert edge_saved.state == "active"

    # Fullwidth/padded self-subjects bind cleanly to current human principal or reject unbound callers.
    fw_prof = read_profile(
        core.storage, core.clock, alice, {"protocol_version": "1.1", "subject": " ｕｓｅｒ ", "request_id": "r-fw-a"}
    )
    assert any(it.get("value_text") == "杭州西湖区" for it in fw_prof["sections"]["facts"])
    with pytest.raises(ContractError, match="IDENTITY_UNBOUND"):
        read_profile(
            core.storage, core.clock, unbound, {"protocol_version": "1.1", "subject": " Ｉ ", "request_id": "r-fw-u"}
        )

    # Cross-principal and unresolved reads in profile/entity are blocked.
    for target_subj in (
        "principal:desktop-human:alice",
        " ｐｒｉｎｃｉｐａｌ:desktop-human:alice ",
        "unresolved-source:fake",
    ):
        prof_bob = read_profile(
            core.storage,
            core.clock,
            bob,
            {"protocol_version": "1.1", "subject": target_subj, "request_id": f"rp-{target_subj}"},
        )
        assert not any(prof_bob["sections"].values()) and not prof_bob["disputed"], (target_subj, prof_bob)
        ent_bob = read_entity(
            core.storage,
            core.clock,
            bob,
            {
                "protocol_version": "1.1",
                "action": "probe",
                "subject": target_subj,
                "direction": "both",
                "request_id": f"re-{target_subj}",
            },
        )
        assert not ent_bob["statements"], (target_subj, ent_bob)
    ent_team = read_entity(
        core.storage,
        core.clock,
        bob,
        {
            "protocol_version": "1.1",
            "action": "probe",
            "subject": "TEST-AliceTeam",
            "direction": "both",
            "request_id": "re-team",
        },
    )
    assert not any("杭州" in str(st) or "principal:desktop-human:alice" in str(st) for st in ent_team["statements"])

    # A question about whether the condition itself holds gets no rule; once the condition holds, the rule answers
    # however the question is worded.
    s_pzh = capture(core, alice, "周末加班时我偏好静音模式。", key="TEST-polar-zh/1")
    p_pzh = _positioned(
        s_pzh,
        "周末加班时我偏好静音模式。",
        kind="preference",
        subject="我",
        predicate="办公模式",
        value="静音模式",
        conditions=["周末加班时"],
    )
    assert (
        _admit(
            core, alice, s_pzh, p_pzh, scope="conditional", act="preference", timing="now", conditions=["周末加班时"]
        ).state
        == "active"
    )

    s_pen = capture(core, alice, "When exporting Mercury invoices, include tax breakdowns.", key="TEST-polar-en/1")
    p_pen = _positioned(
        s_pen,
        "When exporting Mercury invoices, include tax breakdowns.",
        kind="constraint",
        subject="current_user",
        predicate="invoice rule",
        value="include tax breakdowns",
        conditions=["exporting Mercury invoices"],
    )
    assert (
        _admit(
            core,
            alice,
            s_pen,
            p_pen,
            scope="conditional",
            act="constraint",
            timing="now",
            conditions=["exporting Mercury invoices"],
        ).state
        == "active"
    )

    alice_q = replace(alice, session_id="TEST-alice-q")
    blk_zh = _recall(core, alice_q, "我在周末加班时是不是偏好静音模式？", mode="auto", request_id="r-pzh-blk")
    assert not any(
        it.get("kind") in {"claim", "procedure"} and "静音模式" in str(it.get("content", "")) for it in blk_zh["items"]
    )
    hit_zh = _recall(core, alice_q, "我在周末加班时有什么办公偏好？", mode="auto", request_id="r-pzh-hit")
    assert any(it.get("kind") == "claim" and "静音模式" in str(it.get("content", "")) for it in hit_zh["items"])

    for idx, (query, value) in enumerate(
        (
            ("When exporting Mercury invoices, should I include tax breakdowns?", "tax breakdowns"),
            ("When exporting Mercury invoices, could you check the file for me?", "tax breakdowns"),
            ("When exporting Mercury invoices, what rules apply?", "tax breakdowns"),
            ("周末加班时，要不要开静音模式？", "静音模式"),
        )
    ):
        hit = _recall(core, alice_q, query, mode="auto", request_id=f"r-pen-hit-{idx}")
        assert any(it.get("kind") == "claim" and value in str(it.get("content", "")) for it in hit["items"]), query

    # Candidate judge returning malformed JSON retries cleanly instead of settling as waiting_evidence.
    src_retry = capture(core, alice, "项目生产端口为 9090。", key="TEST-cand-badjson/1")
    with core.storage.write(alice) as tx:
        tx._check(write=True).execute("UPDATE work_items SET state='done' WHERE work_type IN ('consolidate','embed')")
    prop_retry = _positioned(
        src_retry, "项目生产端口为 9090。", kind="fact", subject="项目", predicate="端口", value="9090"
    )
    with core.storage.write(alice) as tx:
        sv_retry = tx.claims.append(
            next(iter(alice.allowed_scope_ids)),
            prop_retry,
            Qualification("proposed", "inferred_suggestion", EVIDENCE_INSUFFICIENT_REASON),
            recorded_at=core.clock.utc_now(),
        )
        ev_id = tx.candidates.register(sv_retry.ref, sv_retry.revision, observed_at=core.clock.utc_now()).evaluation_id
        assert ev_id is not None

    class _BadJudgeRetryPort:
        def propose(self, messages, *, remaining_seconds=1.0):
            if any(str(m.get("content", "")).startswith("candidate=") for m in messages):
                return json.dumps(
                    {
                        "protocol_version": "1.1",
                        "source_refs": [ref_of(src_retry)],
                        "claim_proposals": [prop_retry],
                        "resume_proposals": [],
                        "reference_proposals": [],
                    },
                    ensure_ascii=False,
                )
            return "{malformed-json"

    core.clock.now = "2026-09-06T12:35:00Z"
    retry_receipt = core.drain_worker(
        alice, max_items=8, remaining_seconds=10.0, consolidation=build_consolidation_model(_BadJudgeRetryPort())
    )
    assert retry_receipt.retried == 1 and retry_receipt.failed == 0
    with core.storage.read(alice) as tx:
        eval_row = (
            tx._check()
            .execute("SELECT state, reason FROM candidate_evaluations WHERE evaluation_id=?", (ev_id,))
            .fetchone()
        )
    assert eval_row[0] == "queued"

    unpos_src = capture(core, alice, "项目缓存方案为 Redis。", key="TEST-unpos-judge/1")
    unpos_prop = {
        "kind": "fact",
        "subject": "项目",
        "predicate": "缓存方案",
        "value_text": "Redis",
        "conditions": [],
        "statement_kind": "assertion",
        "valid_from": None,
        "valid_to": None,
        "evidence_spans": [
            {"source_ref": unpos_src.ref, "source_revision": unpos_src.revision, "quote": "项目缓存方案为 Redis。"}
        ],
    }
    with using_support((), judge_required=True):
        unpos_saved = accept(core, alice, unpos_prop).items[0]
    assert unpos_saved.state == "proposed"
