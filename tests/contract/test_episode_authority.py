"""Authority contracts for episode state and reference versions."""

from dataclasses import replace

import pytest
from scope_recall.contracts import ArtifactVersion, ContractError, DisplaySnapshot
from scope_recall.core.artifact_storage import artifact_identity
from scope_recall.core.episodes import source_watermark, state_from_sources
from test_claims import app, capture
from test_episodes import apply, artifact, ref, resume
from v11_support import stance_reply


def test_question_and_negated_failure_do_not_close_or_fail_episode(app):
    core, ctx = app
    capture(core, ctx, "TEST 整个任务完成了吗？")
    assert core.episodes(ctx)[0].state == "unknown"
    capture(core, ctx, "TEST 任务没有失败，仍在运行。")
    assert core.episodes(ctx)[0].state != "failed"


@pytest.mark.parametrize(
    "text,expected",
    [
        ("TEST 整个任务已经完成了吗", "open"),
        ("TEST 是否任务已经完成", "open"),
        ("TEST 并非任务已经完成", "open"),
        ("TEST 不要再取消整个任务", "open"),
        ("TEST 没有任何失败", "open"),
        ("TEST 要是周五前做完，整个任务完成", "open"),
        ("TEST 万一来不及的话，整个任务取消", "open"),
        ("TEST 整个任务已经完成", "completed"),
    ],
)
def test_terminal_state_requires_affirmative_assertion_in_actual_core(app, text, expected):
    core, ctx = app
    capture(core, ctx, "TEST 继续处理海报。")
    assert core.episodes(ctx)[0].state == "open"
    capture(core, ctx, text)
    assert core.episodes(ctx)[0].state == expected


@pytest.mark.parametrize(
    "origin,text",
    [
        # The exact shape of a failed episode version: the word is
        # an adjective on something else, deep inside a long tool transcript.
        (
            "tool_observation",
            "TEST 巡检报告："
            + "x" * 400
            + " legacy recall is verified; two prior failed questions remain in evidence.",
        ),
        # An English conditional. 如果/假如/假设 were covered; if / in case were not.
        ("human_direct", "TEST 记住 If a tool failed because of setup state, capture the fix."),
        ("human_direct", "TEST 注意 in case the upload failed, retry once."),
        # One sub-step reporting failure is not the episode reporting failure.
        ("tool_observation", "TEST 日志 sync_turn failed: adapter is not initialized"),
    ],
)
def test_incidental_mention_of_failure_does_not_close_a_live_episode(app, origin, text):
    core, ctx = app
    capture(core, ctx, "TEST 继续处理海报。")
    assert core.episodes(ctx)[0].state == "open"
    capture(core, ctx, text, origin=origin)
    # Still open, and so still eligible for resume injection, which admits only
    # open and interrupted.  A wrong 'failed' drops live work silently.
    assert core.episodes(ctx)[0].state == "open"


@pytest.mark.parametrize(
    "text,expected",
    [
        ("TEST 任务做完了。", "completed"),
        ("TEST 全部搞定。", "completed"),
        ("TEST the task is done.", "completed"),
        ("TEST 任务失败了。", "failed"),
        ("TEST the task has failed.", "failed"),
    ],
)
def test_terminal_markers_are_symmetric_and_each_names_what_reached_the_state(app, text, expected):
    core, ctx = app
    capture(core, ctx, "TEST 继续处理海报。")
    capture(core, ctx, text)
    assert core.episodes(ctx)[0].state == expected


def test_machine_exit_code_still_ends_the_episode_without_prose(app):
    core, ctx = app
    capture(core, ctx, "TEST 继续处理海报。")
    capture(core, ctx, "TEST build exit_code: 1", origin="tool_observation")
    assert core.episodes(ctx)[0].state == "failed"


def test_question_source_cannot_be_relabelled_verified_progress(app):
    core, ctx = app
    goal = capture(core, ctx, "TEST 请完成海报任务。")
    source = capture(core, ctx, "TEST 整个任务完成了吗？")
    refs = [ref(goal), ref(source)]
    proposal = resume(
        goal,
        evidence_refs=refs,
        source_watermark=source_watermark(refs),
        verified_progress=[{"text": "整个任务完成", "evidence_refs": [ref(source)]}],
    )
    with pytest.raises(ContractError, match="resume_authority"):
        apply(core, ctx, resumes=[proposal])


def test_trusted_task_anchor_does_not_turn_question_into_goal(app):
    core, ctx = app
    ctx = replace(ctx, task_anchor="TEST-existing-task")
    source = capture(core, ctx, "TEST 请确认是否改成蓝色？")
    with pytest.raises(ContractError, match="goal_authority"):
        apply(core, ctx, resumes=[resume(source)])


def test_question_source_cannot_be_relabelled_as_decision(app):
    core, ctx = app
    goal = capture(core, ctx, "TEST 请完成海报任务。")
    source = capture(core, ctx, "TEST 改成蓝色吗？")
    refs = [ref(goal), ref(source)]
    proposal = resume(
        goal,
        evidence_refs=refs,
        source_watermark=source_watermark(refs),
        decisions=[{"text": "改成蓝色", "evidence_refs": [ref(source)]}],
    )
    with pytest.raises(ContractError, match="resume_authority"):
        apply(core, ctx, resumes=[proposal])


def test_assistant_goal_cannot_create_work_authority(app):
    core, ctx = app
    source = capture(core, ctx, "TEST 整个任务已经完成。", origin="assistant_visible")
    with pytest.raises(ContractError, match="goal_authority"):
        apply(core, ctx, resumes=[resume(source)])


@pytest.mark.parametrize(
    "raw,text,field,basis",
    [
        ("TEST 我没有确认蓝色。", "确认蓝色", "decisions", None),
        ("TEST 蓝色已经确认了吗", "蓝色已经确认", "decisions", None),
        ("TEST 不要删除海报。", "删除海报", "next_step", "user_requested"),
        ("TEST 可以删除海报吗？", "删除海报", "next_step", "user_requested"),
        ("TEST 不要删除海报。", "删除海报", "next_step", "existing_plan"),
        ("TEST Can we delete the poster?", "delete the poster", "next_step", "existing_plan"),
        ("TEST Do not delete the poster.", "delete the poster", "next_step", "user_requested"),
        ("TEST 只调整蓝色。", "调整蓝色", "next_step", "user_requested"),
    ],
)
def test_trimmed_negation_or_question_cannot_authorize_resume(app, raw, text, field, basis):
    core, ctx = app
    goal = capture(core, ctx, "TEST 请完成海报任务。")
    source = capture(core, ctx, raw)
    refs = [ref(goal), ref(source)]
    kwargs = (
        {field: [dict(text=text, evidence_refs=[ref(source)])]}
        if field == "decisions"
        else dict(next_step=text, next_step_basis=basis)
    )
    proposal = resume(goal, evidence_refs=refs, source_watermark=source_watermark(refs), **kwargs)
    before = core.storage.path.read_bytes()
    with pytest.raises(ContractError):
        apply(core, ctx, resumes=[proposal])
    assert core.storage.path.read_bytes() == before and core.episodes(ctx)[0].resume is None


def test_negative_decision_keeps_its_prohibition_and_separate_next_step(app):
    core, ctx = app
    goal = capture(core, ctx, "TEST 请完成海报任务。")
    source = capture(core, ctx, "TEST 不要删除海报，下一步只调整蓝色。")
    refs = [ref(goal), ref(source)]
    proposal = resume(
        goal,
        evidence_refs=refs,
        source_watermark=source_watermark(refs),
        decisions=[dict(text="不要删除海报", evidence_refs=[ref(source)])],
        next_step="只调整蓝色",
        next_step_basis="user_requested",
    )
    apply(core, ctx, resumes=[proposal])
    assert core.episodes(ctx)[0].resume["decisions"][0]["text"] == "不要删除海报"
    assert core.episodes(ctx)[0].resume["next_step"] == "只调整蓝色"


def test_zero_ordinal_is_not_last_item():
    from scope_recall.core.reference_storage import ordinal

    assert ordinal("第0张", 3) is None


def test_resume_cannot_borrow_unmentioned_version_of_same_artifact(app, tmp_path):
    core, ctx = app
    goal = capture(core, ctx, "TEST 请调整海报。")
    one, source1, _ = artifact(core, ctx, tmp_path, version=1)
    two, source2, _ = artifact(core, ctx, tmp_path, version=2)
    refs = [ref(goal), ref(source1)]
    proposal = resume(goal, artifact_refs=[f"{two.ref}@2"], evidence_refs=refs, source_watermark=source_watermark(refs))
    before = core.storage.path.read_bytes()
    with pytest.raises(ContractError, match="artifact_version_evidence"):
        apply(core, ctx, resumes=[proposal])
    assert core.storage.path.read_bytes() == before and core.episodes(ctx)[0].resume is None
    refs.append(ref(source2))
    apply(core, ctx, resumes=[dict(proposal, evidence_refs=refs, source_watermark=source_watermark(refs))])
    assert core.episodes(ctx)[0].resume["artifact_refs"] == [f"{one.ref}@2"]


@pytest.mark.parametrize(
    "raw,mention",
    [
        ("入口海报有1个标题。", "入口海报"),
        ("入口海报旁边是封面 v1。", "入口海报"),
        ("如果第二张要改，就把它移到前面。", "第二张"),
        ("不是第二张。", "第二张"),
        ("入口海报 v1 是我要的吗？", "入口海报"),
        ("刚才那个是入口海报 v1 吗", "那个"),
        ("第二张就是要修改的吗", "第二张"),
        ("入口海报 v1.2。", "入口海报"),
    ],
)
def test_non_confirmation_does_not_resolve_observed_artifact(app, tmp_path, raw, mention):
    core, ctx = app
    one, _, _ = artifact(core, ctx, tmp_path, key="TEST-a", label="入口海报")
    two, _, _ = artifact(core, ctx, tmp_path, key="TEST-b", label="封面")
    display = DisplaySnapshot("observed", (ArtifactVersion(one.ref, 1), ArtifactVersion(two.ref, 1)))
    source = capture(
        core,
        replace(ctx, display_snapshot=display),
        raw,
        display_snapshot=display.to_payload(),
        artifact_refs=[one.ref, two.ref],
    )
    mutation = apply(
        core,
        ctx,
        references=[
            dict(
                mention=mention,
                candidate_refs=[f"{one.ref}@1", f"{two.ref}@1"],
                resolved_ref=None,
                resolution="ambiguous",
                evidence_refs=[ref(source)],
            )
        ],
    ).items[0]
    assert core.records.reference(ctx, mutation.ref).payload["resolved_ref"] is None


def test_exact_artifact_identity_disambiguates_same_label(app, tmp_path):
    core, ctx = app
    one, _, _ = artifact(core, ctx, tmp_path, key="TEST-a", label="入口海报")
    two, _, _ = artifact(core, ctx, tmp_path, key="TEST-b", label="入口海报")
    source = capture(core, ctx, f"刚才那个是 {two.ref}@1。")
    mutation = apply(
        core,
        ctx,
        references=[
            dict(
                mention="刚才那个",
                candidate_refs=[f"{one.ref}@1", f"{two.ref}@1"],
                resolved_ref=None,
                resolution="ambiguous",
                evidence_refs=[ref(source)],
            )
        ],
    ).items[0]
    assert core.records.reference(ctx, mutation.ref).payload["resolved_ref"] == f"{two.ref}@1"


def test_stale_reference_head_can_be_clarified_as_new_version(app, tmp_path):
    core, ctx = app
    first, _, _ = artifact(core, ctx, tmp_path, key="TEST-ref-a", label="TEST-v1")
    second, _, _ = artifact(core, ctx, tmp_path, version=1, key="TEST-ref-b", label="TEST-v2")
    display = DisplaySnapshot("unknown", (ArtifactVersion(first.ref, 1), ArtifactVersion(second.ref, 1)))
    source = capture(
        core,
        replace(ctx, display_snapshot=display),
        "TEST 那个颜色不行。",
        key="TEST-ref-mention",
        display_snapshot=display.to_payload(),
        artifact_refs=[first.ref, second.ref],
    )
    proposal = dict(
        mention="那个颜色",
        candidate_refs=[f"{first.ref}@1", f"{second.ref}@1"],
        resolved_ref=None,
        resolution="ambiguous",
        evidence_refs=[ref(source)],
    )
    original = apply(core, ctx, references=[proposal]).items[0]
    clarification = capture(
        core,
        replace(ctx, display_snapshot=display),
        f"刚才那个颜色说的是{second.ref}@1。",
        key="TEST-ref-mention",
        revision=2,
        display_snapshot=display.to_payload(),
        artifact_refs=[first.ref, second.ref],
    )
    latest = apply(core, ctx, references=[dict(proposal, evidence_refs=[ref(clarification)])]).items[0]
    assert latest.ref == original.ref and latest.revision == 2
    assert core.records.reference(ctx, original.ref, 1).payload["resolution"] == "ambiguous"
    assert core.records.reference(ctx, original.ref).payload["resolution"] == "resolved"


def test_hypothesis_and_negative_reference_texts_stay_unresolved(app, tmp_path):
    core, ctx = app
    one, _, _ = artifact(core, ctx, tmp_path, key="TEST-entrance-a", label="入口海报")
    two, _, _ = artifact(core, ctx, tmp_path, version=2, key="TEST-entrance-a", label="入口海报")
    display = DisplaySnapshot("observed", (ArtifactVersion(one.ref, 1), ArtifactVersion(two.ref, 2)))
    candidates = [f"{one.ref}@1", f"{two.ref}@2"]
    hypothetical = capture(
        core,
        replace(ctx, display_snapshot=display),
        "如果刚才那个是入口海报 v1，就继续。",
        key="TEST-hypothesis",
        display_snapshot=display.to_payload(),
        artifact_refs=[one.ref],
    )
    proposal = dict(
        mention="入口海报",
        candidate_refs=candidates,
        resolved_ref=None,
        resolution="ambiguous",
        evidence_refs=[ref(hypothetical)],
    )
    result = apply(core, ctx, references=[proposal]).items[0]
    assert result.state == "ambiguous"
    negative = capture(
        core,
        replace(ctx, display_snapshot=display),
        "刚才那个不是入口海报 v1，是入口海报 v2。",
        key="TEST-negative",
        display_snapshot=display.to_payload(),
        artifact_refs=[one.ref],
    )
    corrected = apply(core, ctx, references=[dict(proposal, evidence_refs=[ref(negative)])]).items[0]
    assert corrected.state == "resolved"


def test_omitted_same_label_version_prevents_candidate_uniqueness(app, tmp_path):
    core, ctx = app
    one, _, _ = artifact(core, ctx, tmp_path, key="TEST-same-label-a", label="入口海报")
    two, _, _ = artifact(core, ctx, tmp_path, key="TEST-same-label-b", label="入口海报")
    three, _, _ = artifact(core, ctx, tmp_path, key="TEST-same-label-c", label="入口海报")
    display = DisplaySnapshot(
        "observed", (ArtifactVersion(one.ref, 1), ArtifactVersion(two.ref, 1), ArtifactVersion(three.ref, 1))
    )
    source = capture(
        core,
        replace(ctx, display_snapshot=display),
        "入口海报 v1。",
        key="TEST-omitted",
        display_snapshot=display.to_payload(),
        artifact_refs=[one.ref, two.ref, three.ref],
    )
    result = apply(
        core,
        ctx,
        references=[
            dict(
                mention="入口海报",
                candidate_refs=[f"{one.ref}@1", f"{two.ref}@1"],
                resolved_ref=None,
                resolution="ambiguous",
                evidence_refs=[ref(source)],
            )
        ],
    ).items[0]
    assert result.state == "ambiguous"


def test_only_a_complete_tool_output_s_exit_code_ends_a_task():
    """The exit-code arm reads a tool output's own report of how it ended.  One stored partial -- a call that failed,
    was stopped or came back cut off, which Hermes keeps -- tells its own outcome, not the task's: a grep
    that finds nothing exits 1."""
    from types import SimpleNamespace

    def tool(content, state):
        return SimpleNamespace(
            ref="event-TEST-tool",
            revision=1,
            capture_gaps=(),
            import_provenance_sha256=None,
            event={
                "origin": "tool_observation",
                "content": content,
                "occurred_at": "2026-10-06T12:00:00Z",
                "capture_state": state,
            },
        )

    printed = '{"output": "", "exit_code": 1, "exit_code_meaning": "No matches found (not an error)"}'
    assert state_from_sources((tool(printed, "complete"),), previous="open") == "failed"
    said = tool("继续", "partial")
    said.event["origin"] = "human_direct"
    assert state_from_sources((said,), previous="failed") == "open", "a person's words still move the task"
    assert state_from_sources((tool(printed, "partial"),), previous="open") == "open"
    assert state_from_sources((tool('{"output": "^C", "exit_code": 130}', "partial"),), previous="open") == "open"


@pytest.mark.parametrize(
    "text,quote",
    [
        ("请检查青岚站的水箱有无漏水。", None),
        ("请整理青岚站的物资清单。", None),
        ("请核对青岚站的物资清单。", "请核对青岚站的物资清单。"),
        ("请核对青岚站的物资清单。明天有雨吗？", "请核对青岚站的物资清单。"),
        ("请整理巡检记录，重要的是保留时间戳。", None),
        ("继续盘点任务：请核对青岚站的物资清单。明天有雨吗？", "继续盘点任务：请核对青岚站的物资清单。"),
        ("Region: us-east-1\nPlease deploy the staging cluster.", "Please deploy the staging cluster."),
        ("1. Frontend: 请修改登录页配色。", None),
        ("ScopeRecall: 请帮我检查队列状态。", None),
        ("Phase1: 请核对青岚站的物资清单。", None),
        ("谢谢：请帮我核对青岚站的物资清单。", None),
        ("请把“旧标题”改成“新标题”。", "“旧标题”改成“新标题”"),
        ("请核对青岚站的物资清单。\n参考日志：\n```\n请核对青岚站的物资清单。\n```", "请核对青岚站的物资清单。"),
        ("Client: web-app\nPlease deploy the staging cluster.", "Please deploy the staging cluster."),
        ("From now on: please deploy the staging cluster.", None),
        ("By default: please deploy the staging cluster.", None),
        ("Details:\n请核对青岚站的物资清单。", "请核对青岚站的物资清单。"),
        ("First: 请核对青岚站的物资清单。", None),
        ("周刊：请核对青岚站的物资清单。", None),
        ("周例会：请核对青岚站的物资清单。", None),
        ("请核对青岚站的物资清单。顺便把旧模板里的表格复制过来。", "请核对青岚站的物资清单。"),
    ],
)
def test_offline_explicit_imperative_goals_without_embedded_whether_qualify(app, text, quote):
    from scope_recall.core.episodes import qualify_resume, supported_work_goal

    core, ctx = app
    source = capture(core, ctx, text)
    refs = [ref(source)]
    goal_text = text if quote is None else quote
    proposal = resume(
        source,
        goal=dict(text=goal_text, evidence_refs=refs),
        next_step=goal_text,
        next_step_basis="user_requested",
        evidence_refs=refs,
        source_watermark=source_watermark(refs),
    )
    qualify_resume(proposal, [source])
    assert supported_work_goal(proposal, [source]) is True


@pytest.mark.parametrize(
    "text,quote",
    [
        ("请检查青岚站的水箱是否漏水。", None),
        ("请整理青岚站的物资清单，主要是药箱和手电筒。", None),
        ("请整理计划，首要是保证线上稳定。", None),
        ("请核对两份清单的数量是否一致。", None),
        ("请比对两份清单的数量是否一致。", None),
        ("请核实两份清单的数量是否一致。", None),
        ("请清点库存。明天可能下雨。", "请清点库存。"),
        ("Please check whether the water tank at Qinglan Station is leaking.", None),
        ("Compare whether the two lists have the same count.", None),
        ("二つのリストの数量が一致しているか比較してください。", None),
        ("下一步：请检查青岚站的水箱是否漏水。", None),
        ("Task: please check whether the water tank at Qinglan Station is leaking.", None),
        ("转发配置：请检查邮件转发规则是否生效。", None),
        (
            "Project: ScopeRecall\nPlease check whether the staging cluster is ready.",
            "Please check whether the staging cluster is ready.",
        ),
        ("Branch: main\n请帮我检查部署脚本是否生效。", "请帮我检查部署脚本是否生效。"),
        ("请核对报告，摘要是英文版。", None),
        ("请核对简报是否齐全。", None),
        ("请核对摘要是否齐全。", None),
        ("Please check whether the summary is in English.", None),
        ("Please check if the summary is in English.", None),
    ],
)
def test_nine_key_judge_qualifies_synonym_multilingual_and_multi_sentence_directives(app, text, quote):
    import json

    from scope_recall.core.evidence_support import using_support
    from scope_recall.core.semantic_proposals import prepare_support

    core, ctx = app
    source = capture(core, ctx, text)
    refs = [ref(source)]
    goal_text = text if quote is None else quote
    proposal = resume(
        source,
        goal=dict(text=goal_text, evidence_refs=refs),
        next_step=goal_text,
        next_step_basis="user_requested",
        evidence_refs=refs,
        source_watermark=source_watermark(refs),
    )
    envelope = dict(
        protocol_version="1.1",
        source_refs=refs,
        claim_proposals=[],
        resume_proposals=[proposal],
        reference_proposals=[],
    )
    seen_windows = []

    def judge(messages, **kwargs):
        body = json.loads(messages[-1]["content"])
        seen_windows.append(body["sources"][0]["content"])
        return json.dumps(
            dict(
                support="supported",
                action="new",
                target_ref=None,
                target_revision=None,
                attribution="author",
                polarity="affirmative",
                scope="ephemeral_turn",
                act="request",
                timing="now",
            )
        )

    verdicts = prepare_support(envelope, (source,), judge)
    # Identical goal and next_step deduplicate to a single judge call.
    assert len(seen_windows) == 1
    if "明天可能下雨" in text:
        assert "明天可能下雨" in seen_windows[0]
    with using_support(verdicts):
        apply(core, ctx, resumes=[proposal])
    assert core.episodes(ctx)[0].resume["goal"]["text"] == goal_text


def test_nine_key_resume_judge_enforces_hard_structure_enum_and_fail_closed(app):
    import json

    from scope_recall.core.evidence_support import using_support
    from scope_recall.core.semantic_proposals import prepare_support
    from scope_recall.core.worker_consolidation import build_consolidation_model

    core, ctx = app
    lying_approve = lambda *_a, **_kw: json.dumps(  # noqa: E731
        dict(
            support="supported",
            action="new",
            target_ref=None,
            target_revision=None,
            attribution="author",
            polarity="affirmative",
            scope="ephemeral_turn",
            act="request",
            timing="now",
        )
    )

    # 1. Hard structure blocks non-human, fenced, blockquoted, and host-pasted sources even if judge lies.
    hard_blocked = (
        ("assistant_visible", "请比对两份清单的数量是否一致。", "请比对两份清单的数量是否一致。"),
        ("human_direct", "```\n请比对两份清单的数量是否一致。\n```", "请比对两份清单的数量是否一致。"),
        ("human_direct", "> 请比对两份清单的数量是否一致。", "请比对两份清单的数量是否一致。"),
        (
            "human_direct",
            "<pasted_content>请比对两份清单的数量是否一致。</pasted_content>",
            "请比对两份清单的数量是否一致。",
        ),
    )
    for idx, (origin, text, quote) in enumerate(hard_blocked):
        src = capture(core, ctx, text, origin=origin, key=f"TEST-resume-hard-{idx}")
        refs = [ref(src)]
        prop = resume(
            src, goal=dict(text=quote, evidence_refs=refs), evidence_refs=refs, source_watermark=source_watermark(refs)
        )
        env = dict(
            protocol_version="1.1",
            source_refs=refs,
            claim_proposals=[],
            resume_proposals=[prop],
            reference_proposals=[],
        )
        verdicts = prepare_support(env, (src,), lying_approve)
        with using_support(verdicts), pytest.raises(ContractError):
            apply(core, ctx, resumes=[prop])

    # 2. Nine-key enum guards reject conditional, third-party, plain-chat, and past verdicts even if supported.
    enum_blocked = (
        dict(attribution="third_party", polarity="affirmative", scope="ephemeral_turn", act="request", timing="now"),
        dict(attribution="author", polarity="affirmative", scope="conditional", act="request", timing="now"),
        dict(attribution="author", polarity="affirmative", scope="durable", act="assertion", timing="now"),
        dict(attribution="author", polarity="affirmative", scope="ephemeral_turn", act="request", timing="past"),
        dict(attribution="author", polarity="affirmative", scope="unasserted", act="unasserted", timing="unknown"),
    )
    valid_src = capture(core, ctx, "请核对青岚站的物资清单。", key="TEST-resume-enum")
    valid_refs = [ref(valid_src)]
    valid_prop = resume(valid_src, evidence_refs=valid_refs, source_watermark=source_watermark(valid_refs))
    valid_env = dict(
        protocol_version="1.1",
        source_refs=valid_refs,
        claim_proposals=[],
        resume_proposals=[valid_prop],
        reference_proposals=[],
    )
    for traits in enum_blocked:
        verdicts = prepare_support(
            valid_env,
            (valid_src,),
            lambda *_a, _t=traits, **_kw: json.dumps(
                dict(support="supported", action="new", target_ref=None, target_revision=None, **_t)
            ),
        )
        with using_support(verdicts), pytest.raises(ContractError, match="goal_authority"):
            apply(core, ctx, resumes=[valid_prop])

    # 3. Configured judge failure (malformed JSON or exception) fails closed without falling back to offline regex.
    for bad_judge in (
        lambda *_a, **_kw: "not-json",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("upstream_503")),
    ):
        verdicts = prepare_support(valid_env, (valid_src,), bad_judge)
        with using_support(verdicts), pytest.raises(ContractError, match="goal_authority"):
            apply(core, ctx, resumes=[valid_prop])

    # 4. Following meta-commentary sentence reaches the judge window so it can reject post-hoc hypotheticals.
    meta_src = capture(core, ctx, "请核对青岚站的物资清单。上面那句是假设。", key="TEST-resume-meta")
    meta_refs = [ref(meta_src)]
    meta_prop = resume(
        meta_src,
        goal=dict(text="请核对青岚站的物资清单。", evidence_refs=meta_refs),
        evidence_refs=meta_refs,
        source_watermark=source_watermark(meta_refs),
    )
    meta_env = dict(
        protocol_version="1.1",
        source_refs=meta_refs,
        claim_proposals=[],
        resume_proposals=[meta_prop],
        reference_proposals=[],
    )
    meta_windows = []

    def meta_judge(messages, **kwargs):
        body = json.loads(messages[-1]["content"])
        meta_windows.append(body["sources"][0]["content"])
        return json.dumps(
            dict(
                support="unsupported",
                action="new",
                target_ref=None,
                target_revision=None,
                attribution="author",
                polarity="affirmative",
                scope="unasserted",
                act="unasserted",
                timing="unknown",
            )
        )

    verdicts = prepare_support(meta_env, (meta_src,), meta_judge)
    assert len(meta_windows) == 1 and "上面那句是假设" in meta_windows[0]
    with using_support(verdicts), pytest.raises(ContractError, match="goal_authority"):
        apply(core, ctx, resumes=[meta_prop])

    # 5. End-to-end drain_worker routes resume_proposals through prepare_publication -> judge -> apply_resume.
    worker_ctx = replace(ctx, session_id="TEST-resume-worker-session")
    worker_src = capture(core, worker_ctx, "请比对两份清单的数量是否一致。", key="TEST-resume-worker")
    worker_refs = [ref(worker_src)]

    class _ResumePort:
        def __init__(self):
            self.judge_calls = 0

        def propose(self, messages, *, remaining_seconds=30.0):
            payload = json.loads(messages[-1]["content"])
            if "proposal" in payload and "sources" in payload:
                self.judge_calls += 1
                return lying_approve()
            return json.dumps(
                dict(
                    protocol_version="1.1",
                    source_refs=worker_refs,
                    claim_proposals=[],
                    resume_proposals=[
                        resume(
                            worker_src,
                            goal=dict(text="请比对两份清单的数量是否一致。", evidence_refs=worker_refs),
                            next_step="请比对两份清单的数量是否一致。",
                            next_step_basis="user_requested",
                            evidence_refs=worker_refs,
                            source_watermark=source_watermark(worker_refs),
                        )
                    ],
                    reference_proposals=[],
                ),
                ensure_ascii=False,
            )

    with core.storage.write(worker_ctx) as tx:
        tx._check(write=True).execute("UPDATE work_items SET state='done' WHERE work_type='embed'")
    port = _ResumePort()
    receipt = core.drain_worker(
        worker_ctx,
        consolidation=build_consolidation_model(port),
        max_items=8,
        remaining_seconds=30.0,
    )
    assert receipt.failed == 0 and port.judge_calls == 1
    ep = next(e for e in core.episodes(worker_ctx) if e.resume is not None)
    assert ep.resume["goal"]["text"] == "请比对两份清单的数量是否一致。"


@pytest.mark.parametrize(
    "origin,text,quote",
    [
        ("human_direct", "要不要检查青岚站的水箱是否漏水？", None),
        ("human_direct", "要不要检查青岚站的水箱是否漏水。", None),
        ("human_direct", "是否检查青岚站的水箱。", None),
        ("human_direct", "测试是否通过", None),
        ("human_direct", "测试结果是否通过", None),
        ("human_direct", "检查清单是否齐全", None),
        ("human_direct", "请问测试是否通过", None),
        ("human_direct", "麻烦问下测试是否通过", None),
        ("human_direct", "Did you check whether the water tank is leaking.", None),
        ("human_direct", "Can anyone check whether the water tank is leaking.", None),
        ("human_direct", "We did not check whether the tank is leaking.", None),
        ("human_direct", "如果水箱漏水，请检查是否需要维修。", None),
        ("human_direct", "要是周五前下雨，请整理青岚站的物资清单。", None),
        ("human_direct", "下次要是周五前下雨，请整理青岚站的物资清单。", None),
        ("human_direct", "如果周五前下雨，\n请整理青岚站的物资清单。", "请整理青岚站的物资清单。"),
        ("human_direct", "假设明天要迁移机房。请核对青岚站的物资清单。", "请核对青岚站的物资清单。"),
        ("human_direct", "他说，\n请核对青岚站的物资清单。", "请核对青岚站的物资清单。"),
        ("human_direct", "同事说：请核对青岚站的物资清单。", "请核对青岚站的物资清单。"),
        ("human_direct", "客户说：请检查青岚站的水箱是否漏水。", "请检查青岚站的水箱是否漏水。"),
        ("human_direct", "```\n请核对青岚站的物资清单。\n```", "请核对青岚站的物资清单。"),
        ("human_direct", "> 请核对青岚站的物资清单。", "请核对青岚站的物资清单。"),
        ("human_direct", "测试环境是否就绪。", None),
        ("human_direct", "监控告警是否恢复。", None),
        ("human_direct", "验证步骤是否正确。", None),
        ("human_direct", "刚才去查看了，不知道服务是否正常。", None),
        ("human_direct", "我不需要查日志，只是问服务是否挂了。", None),
        ("human_direct", "Test coverage whether it passes.", None),
        ("human_direct", "Audit log whether it recorded the event.", None),
        ("human_direct", "请核对青岚站的物资清单。上面那句是假设。", "请核对青岚站的物资清单"),
        ("human_direct", "请核对青岚站的物资清单。这是引用同事原文。", "请核对青岚站的物资清单。"),
        (
            "human_direct",
            "Please check whether the tank is leaking. That is hypothetical.",
            "Please check whether the tank is leaking.",
        ),
        (
            "human_direct",
            "Please check whether the tank is leaking. This is a quoted example.",
            "Please check whether the tank is leaking.",
        ),
        ("human_direct", "我先检查了日志，服务是否正常。", None),
        ("human_direct", "检查者是否到场。", None),
        ("human_direct", "核对人是否签字。", None),
        ("human_direct", "排查范围是否覆盖全部节点。", None),
        ("human_direct", "检查内容是否完整。", None),
        ("assistant_visible", "请核对青岚站的物资清单。", None),
    ],
)
def test_open_questions_conditionals_reported_speech_and_assistant_goals_stay_rejected(app, origin, text, quote):
    from scope_recall.core.episodes import qualify_resume, supported_work_goal

    core, ctx = app
    source = capture(core, ctx, text, origin=origin)
    refs = [ref(source)]
    goal_text = text if quote is None else quote
    proposal = resume(
        source,
        goal=dict(text=goal_text, evidence_refs=refs),
        evidence_refs=refs,
        source_watermark=source_watermark(refs),
    )
    with pytest.raises(ContractError, match="goal_authority"):
        qualify_resume(proposal, [source])
    assert supported_work_goal(proposal, [source]) is False


def test_unrelated_trailing_question_does_not_block_verified_decision_in_earlier_sentence(app):
    from scope_recall.core.episodes import qualify_resume

    core, ctx = app
    goal = capture(core, ctx, "TEST 请完成物资核对。")
    mixed = capture(core, ctx, "TEST 已确认清单无误。明天有雨吗？")
    refs = [ref(goal), ref(mixed)]
    proposal = resume(
        goal,
        decisions=[dict(text="已确认清单无误", evidence_refs=[ref(mixed)])],
        verified_progress=[dict(text="已确认清单无误", evidence_refs=[ref(mixed)])],
        evidence_refs=refs,
        source_watermark=source_watermark(refs),
    )
    qualify_resume(proposal, [goal, mixed])


@pytest.mark.parametrize(
    "text,decision",
    [
        ("Region: us-east-1\n已决定把生产库切到 PostgreSQL。", "已决定把生产库切到 PostgreSQL。"),
        ("Branch: main\nWe decided to use PostgreSQL.", "We decided to use PostgreSQL."),
        ("Environment: staging\n已确认使用深灰色。", "已确认使用深灰色。"),
    ],
)
def test_metadata_key_lines_do_not_block_authored_decisions(app, text, decision):
    from scope_recall.core.episodes import qualify_resume

    core, ctx = app
    goal = capture(core, ctx, "TEST 请完成环境配置。")
    src = capture(core, ctx, text)
    refs = [ref(goal), ref(src)]
    proposal = resume(
        goal,
        decisions=[dict(text=decision, evidence_refs=[ref(src)])],
        evidence_refs=refs,
        source_watermark=source_watermark(refs),
    )
    qualify_resume(proposal, [goal, src])


@pytest.mark.parametrize(
    "raw,goal_text,basis",
    [
        ("请清点库存。明天不下雨。", "请清点库存。", "user_requested"),
        ("请清点库存。明天不下雨。", "请清点库存。", "existing_plan"),
        ("Please count inventory. Tomorrow will not rain.", "Please count inventory.", "user_requested"),
        ("Please count inventory. Tomorrow will not rain.", "Please count inventory.", "existing_plan"),
    ],
)
def test_unrelated_trailing_sentence_negation_does_not_veto_explicit_directive(app, raw, goal_text, basis):
    import json

    from scope_recall.core.evidence_support import using_support
    from scope_recall.core.semantic_proposals import prepare_support

    core, ctx = app
    src = capture(core, ctx, raw)
    refs = [ref(src)]
    proposal = resume(
        src,
        goal=dict(text=goal_text, evidence_refs=refs),
        next_step=goal_text,
        next_step_basis=basis,
        evidence_refs=refs,
        source_watermark=source_watermark(refs),
    )
    env = dict(
        protocol_version="1.1",
        source_refs=refs,
        claim_proposals=[],
        resume_proposals=[proposal],
        reference_proposals=[],
    )
    verdicts = prepare_support(
        env,
        (src,),
        lambda *_a, **_kw: json.dumps(
            dict(
                support="supported",
                action="new",
                target_ref=None,
                target_revision=None,
                attribution="author",
                polarity="affirmative",
                scope="ephemeral_turn",
                act="request",
                timing="now",
            )
        ),
    )
    with using_support(verdicts, judge_required=True):
        apply(core, ctx, resumes=[proposal])
    assert core.episodes(ctx)[0].resume["goal"]["text"] == goal_text
    assert core.episodes(ctx)[0].resume["next_step"] == goal_text


def test_nine_key_resume_progress_requires_affirmative_and_decisions_reject_conditional(app):
    import json

    from scope_recall.core.evidence_support import using_support
    from scope_recall.core.semantic_proposals import prepare_support

    core, ctx = app
    goal_src = capture(core, ctx, "请核对青岚站的物资清单。", key="TEST-enum-goal")
    neg_zh = capture(core, ctx, "盘点尚未完成。", key="TEST-enum-neg-zh")
    neg_en = capture(core, ctx, "The review is not complete.", key="TEST-enum-neg-en")
    cond_src = capture(core, ctx, "如果下雨，改用室内场地。", key="TEST-enum-cond")

    def run_case(src, *, field: str, text: str, item_traits: dict, denial: str | None = None):
        refs = [ref(goal_src), ref(src)]
        proposal = resume(
            goal_src,
            evidence_refs=refs,
            source_watermark=source_watermark(refs),
            **{field: [dict(text=text, evidence_refs=[ref(src)])]},
        )
        env = dict(
            protocol_version="1.1",
            source_refs=refs,
            claim_proposals=[],
            resume_proposals=[proposal],
            reference_proposals=[],
        )

        def judge(messages, **_kw):
            if (alone := stance_reply(messages, denial)) is not None:
                return alone
            body = json.loads(messages[-1]["content"])
            if body["proposal"]["kind"] == "work_directive":
                return json.dumps(
                    dict(
                        support="supported",
                        action="new",
                        target_ref=None,
                        target_revision=None,
                        attribution="author",
                        polarity="affirmative",
                        scope="ephemeral_turn",
                        act="request",
                        timing="now",
                    )
                )
            return json.dumps(
                dict(support="supported", action="new", target_ref=None, target_revision=None, **item_traits)
            )

        verdicts = prepare_support(env, (goal_src, src), judge)
        with using_support(verdicts, judge_required=True), pytest.raises(ContractError, match="resume_authority"):
            apply(core, ctx, resumes=[proposal])

    neg_traits = dict(attribution="author", polarity="negative", scope="durable", act="assertion", timing="now")
    run_case(neg_zh, field="verified_progress", text="盘点尚未完成。", item_traits=neg_traits, denial="尚未完成")
    run_case(
        neg_en,
        field="verified_progress",
        text="The review is not complete.",
        item_traits=neg_traits,
        denial="not complete",
    )
    cond_traits = dict(attribution="author", polarity="affirmative", scope="conditional", act="decision", timing="now")
    run_case(cond_src, field="decisions", text="改用室内场地。", item_traits=cond_traits)

    # A decision cut out of its own prohibition reverses it, whatever words the prohibition uses.
    ban_src = capture(core, ctx, "生产库严禁开放公网访问。", key="TEST-enum-ban")
    cut_traits = dict(neg_traits, act="decision")
    run_case(ban_src, field="decisions", text="开放公网访问。", item_traits=cut_traits)

    # Missing verdict when judge_required=True must always fail closed without offline regex fallback.
    goal_prop = resume(goal_src, evidence_refs=[ref(goal_src)], source_watermark=source_watermark([ref(goal_src)]))
    with using_support((), judge_required=True), pytest.raises(ContractError, match="goal_authority"):
        apply(core, ctx, resumes=[goal_prop])


@pytest.mark.parametrize(
    "mode,goal_text,expect_saved",
    [
        ("unsupported", "请核对青岚站的物资清单。", False),
        ("bad_json", "请核对青岚站的物资清单。", False),
        ("timeout", "请核对青岚站的物资清单。", False),
        ("supported", "请比对两份清单的数量是否一致。", True),
        ("reject_decision", "请核对青岚站的物资清单。", False),
    ],
)
def test_paged_consolidation_judges_merged_resumes_and_fails_closed_across_restart(app, mode, goal_text, expect_saved):
    import json

    from scope_recall.core import CoreConfig, MemoryCore
    from scope_recall.core.worker_consolidation import build_consolidation_model

    core, ctx = app
    decision_text = "已确认采用深灰色方案。"
    filler = "补充背景记录。" * 420
    long_text = f"{goal_text}\n{decision_text}\n{filler}\n末尾确认记录。"
    src = capture(core, ctx, long_text, key=f"TEST-paged-{mode}")
    refs = [ref(src)]

    class _PagedPort:
        def __init__(self):
            self.extract_pages = 0
            self.judge_calls = 0

        def propose(self, messages, *, remaining_seconds=30.0):
            payload = json.loads(messages[-1]["content"])
            if "proposal" in payload and "sources" in payload:
                self.judge_calls += 1
                if mode == "bad_json":
                    return "not-json"
                if mode == "timeout":
                    raise TimeoutError("judge timed out")
                if mode == "unsupported":
                    return json.dumps(
                        dict(
                            support="unsupported",
                            action="new",
                            target_ref=None,
                            target_revision=None,
                            attribution="author",
                            polarity="affirmative",
                            scope="unasserted",
                            act="unasserted",
                            timing="unknown",
                        )
                    )
                if mode == "reject_decision" and payload["proposal"]["kind"] == "decision":
                    return json.dumps(
                        dict(
                            support="unsupported",
                            action="new",
                            target_ref=None,
                            target_revision=None,
                            attribution="author",
                            polarity="affirmative",
                            scope="unasserted",
                            act="unasserted",
                            timing="unknown",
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
                        scope="ephemeral_turn",
                        act="request" if payload["proposal"]["kind"] == "work_directive" else "decision",
                        timing="now",
                    )
                )
            self.extract_pages += 1
            if self.extract_pages == 1:
                decs = [dict(text=decision_text, evidence_refs=refs)] if mode == "reject_decision" else []
                res_list = [
                    resume(
                        src,
                        goal=dict(text=goal_text, evidence_refs=refs),
                        decisions=decs,
                        evidence_refs=refs,
                        source_watermark=source_watermark(refs),
                    )
                ]
            else:
                res_list = (
                    [
                        resume(
                            src,
                            goal=dict(text=goal_text, evidence_refs=refs),
                            evidence_refs=refs,
                            source_watermark=source_watermark(refs),
                        )
                    ]
                    if mode == "reject_decision"
                    else []
                )
            return json.dumps(
                dict(
                    protocol_version="1.1",
                    source_refs=refs,
                    claim_proposals=[],
                    resume_proposals=res_list,
                    reference_proposals=[],
                ),
                ensure_ascii=False,
            )

    with core.storage.write(ctx) as tx:
        tx._check(write=True).execute("UPDATE work_items SET state='done' WHERE work_type='embed'")

    port = _PagedPort()
    # Page 1: stages fragment without wasting judge calls or publishing resume.
    first = core.drain_worker(ctx, consolidation=build_consolidation_model(port), max_items=1, remaining_seconds=30.0)
    assert first.deferred == 1 and port.extract_pages == 1 and port.judge_calls == 0

    # Reconstruct MemoryCore to verify staged resume judgement survives restart through the final page.
    sec = 10
    restarted = MemoryCore(CoreConfig(ctx.binding), clock=core.clock)
    for _ in range(5):
        core.clock.now = f"2026-09-06T12:00:{sec:02d}Z"
        sec += 10
        step = restarted.drain_worker(
            ctx, consolidation=build_consolidation_model(port), max_items=1, remaining_seconds=30.0
        )
        if step.deferred == 0:
            break
    assert port.extract_pages >= 2 and port.judge_calls >= 1

    saved = [ep.resume for ep in restarted.episodes(ctx) if ep.resume is not None]
    if expect_saved:
        assert len(saved) == 1 and saved[0]["goal"]["text"] == goal_text
    else:
        assert saved == []


@pytest.mark.parametrize(
    "field,body_text,item_text,polarity,scope,paged",
    [
        ("verified_progress", "盘点并未全部完成。", "盘点并未全部完成。", "negative", "durable", False),
        ("verified_progress", "盘点并未全部完成。", "盘点并未全部完成。", "negative", "durable", True),
        (
            "verified_progress",
            "The review was never completed.",
            "The review was never completed.",
            "negative",
            "durable",
            False,
        ),
        ("decisions", "仅在下雨时，改用室内场地。", "改用室内场地。", "affirmative", "conditional", False),
        ("decisions", "仅在下雨时，改用室内场地。", "改用室内场地。", "affirmative", "conditional", True),
        ("decisions", "When it rains, move indoors.", "move indoors.", "affirmative", "conditional", False),
    ],
)
def test_seven_key_resume_verdicts_are_rejected_without_offline_regex_fallback(
    app, field, body_text, item_text, polarity, scope, paged
):
    import json
    import sqlite3

    from scope_recall.core import CoreConfig, MemoryCore
    from scope_recall.core.evidence_support import SupportVerdict, resume_support_fingerprint, using_support
    from scope_recall.core.worker_consolidation import build_consolidation_model

    core, ctx = app
    goal_text = "请核对青岚站的物资清单。"
    filler = ("\n" + "补充背景记录。" * 420) if paged else ""
    src = capture(core, ctx, f"{goal_text}\n{body_text}{filler}", key=f"TEST-7key-{field}-{paged}-{hash(body_text)}")
    refs = [ref(src)]
    slot_kind = "decision" if field == "decisions" else "verified_progress"

    # Direct unit fence: manually injected 7-key SupportVerdict must never fall back to offline regex.
    prop = resume(
        src,
        goal=dict(text=goal_text, evidence_refs=refs),
        evidence_refs=refs,
        source_watermark=source_watermark(refs),
        **{field: [dict(text=item_text, evidence_refs=refs)]},
    )
    direct_verdicts = (
        SupportVerdict(
            resume_support_fingerprint("work_directive", goal_text, src.ref, src.revision, src.event["content"]),
            "supported",
            attribution="author",
            polarity="affirmative",
            scope="ephemeral_turn",
            act="request",
            timing="now",
            judge_attempted=True,
        ),
        SupportVerdict(
            resume_support_fingerprint(slot_kind, item_text, src.ref, src.revision, src.event["content"]),
            "supported",
            attribution="author",
            polarity=polarity,
            scope=scope,
            judge_attempted=True,
        ),
    )
    with using_support(direct_verdicts, judge_required=True), pytest.raises(ContractError, match="resume_authority"):
        apply(core, ctx, resumes=[prop])

    class _SevenKeyPort:
        def __init__(self):
            self.extract_pages = 0
            self.judge_calls = 0

        def propose(self, messages, *, remaining_seconds=30.0):
            payload = json.loads(messages[-1]["content"])
            if "proposal" in payload and "sources" in payload:
                self.judge_calls += 1
                if payload["proposal"]["kind"] == "work_directive":
                    return json.dumps(
                        dict(
                            support="supported",
                            action="new",
                            target_ref=None,
                            target_revision=None,
                            attribution="author",
                            polarity="affirmative",
                            scope="ephemeral_turn",
                            act="request",
                            timing="now",
                        )
                    )
                return json.dumps(
                    dict(
                        support="supported",
                        action="new",
                        target_ref=None,
                        target_revision=None,
                        attribution="author",
                        polarity=polarity,
                        scope=scope,
                    )
                )
            self.extract_pages += 1
            resumes_out = [prop] if self.extract_pages == 1 else []
            return json.dumps(
                dict(
                    protocol_version="1.1",
                    source_refs=refs,
                    claim_proposals=[],
                    resume_proposals=resumes_out,
                    reference_proposals=[],
                ),
                ensure_ascii=False,
            )

    with core.storage.write(ctx) as tx:
        tx._check(write=True).execute("UPDATE work_items SET state='done' WHERE work_type='embed'")

    port = _SevenKeyPort()
    active_core = core
    sec = 10
    for turn in range(6):
        core.clock.now = f"2026-09-06T12:00:{sec:02d}Z"
        sec += 10
        step = active_core.drain_worker(
            ctx, consolidation=build_consolidation_model(port), max_items=1, remaining_seconds=30.0
        )
        if paged and turn == 0:
            active_core = MemoryCore(CoreConfig(ctx.binding), clock=core.clock)
        if step.deferred == 0:
            break

    assert port.judge_calls >= 1
    assert [ep.resume for ep in active_core.episodes(ctx) if ep.resume is not None] == []
    with sqlite3.connect(core.storage.path) as db:
        assert db.execute("SELECT COUNT(*) FROM episode_versions WHERE resume_json IS NOT NULL").fetchone()[0] == 0


def test_oversized_resume_sentence_isolates_budget_refusal_and_keeps_sibling_claims(app):
    import json
    import sqlite3

    from scope_recall.core import CoreConfig, MemoryCore
    from scope_recall.core.worker_consolidation import build_consolidation_model
    from test_claims import draft

    core, ctx = app
    goal_text = "请逐项核对以下库存"
    claim_sentence = "TEST-project 配色 蓝色。"
    # Build a >32,000 UTF-8 byte comma-separated single sentence followed by an independent fact sentence.
    long_list = "，".join(f"物料{i:04d}数量10" for i in range(1600))
    full_text = f"{goal_text}，{long_list}。\n{claim_sentence}"
    assert len(full_text.encode("utf-8")) > 32000
    src = capture(core, ctx, full_text, key="TEST-oversized-resume-sentence")
    refs = [ref(src)]

    class _OversizedPort:
        def __init__(self):
            self.extract_pages = 0
            self.judge_calls = 0

        def propose(self, messages, *, remaining_seconds=30.0):
            payload = json.loads(messages[-1]["content"])
            if "proposal" in payload and "sources" in payload:
                self.judge_calls += 1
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
            self.extract_pages += 1
            page_text = payload["sources"][0]["content"]
            claims_out = []
            if claim_sentence in page_text:
                claims_out.append(
                    draft(
                        src,
                        "蓝色",
                        predicate="配色",
                        evidence_spans=[dict(source_ref=src.ref, source_revision=src.revision, quote=claim_sentence)],
                    )
                )
            resumes_out = (
                [
                    resume(
                        src,
                        goal=dict(text=goal_text, evidence_refs=refs),
                        evidence_refs=refs,
                        source_watermark=source_watermark(refs),
                    )
                ]
                if self.extract_pages == 1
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

    with core.storage.write(ctx) as tx:
        tx._check(write=True).execute("UPDATE work_items SET state='done' WHERE work_type='embed'")

    port = _OversizedPort()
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
    assert [ep.resume for ep in active_core.episodes(ctx) if ep.resume is not None] == []
    with sqlite3.connect(core.storage.path) as db:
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
        outcomes = db.execute("SELECT disposition,detail FROM consolidation_outcomes").fetchall()
    assert errors == [("summary", "DERIVATION_INVALID", "resume_support_input_budget")]
    assert outcomes == [("partial", "resume_qualification_failed")]


def test_single_page_resume_message_budget_overrun_isolates_to_resume(app, monkeypatch):
    import json
    import sqlite3

    from scope_recall.core import semantic_proposals
    from scope_recall.core.worker_consolidation import build_consolidation_model
    from test_claims import draft

    core, ctx = app
    goal_text = "请核对青岚站的全部物料清单。"
    claim_sentence = "TEST-project 配色 蓝色。"
    src = capture(core, ctx, f"{goal_text}\n{claim_sentence}", key="TEST-single-page-budget")
    refs = [ref(src)]

    real_messages = semantic_proposals.support_request_messages

    def fail_only_resume(body, *, extra_rule, budget, memory_instruction=None, derived=False):
        if body["proposal"]["kind"] == "work_directive":
            raise ContractError("INPUT_INVALID", "support_input_budget")
        return real_messages(
            body, extra_rule=extra_rule, budget=budget, memory_instruction=memory_instruction, derived=derived
        )

    monkeypatch.setattr(semantic_proposals, "support_request_messages", fail_only_resume)

    class _SinglePagePort:
        def __init__(self):
            self.judge_calls = 0

        def propose(self, messages, *, remaining_seconds=30.0):
            payload = json.loads(messages[-1]["content"])
            if "proposal" in payload and "sources" in payload:
                self.judge_calls += 1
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
            return json.dumps(
                dict(
                    protocol_version="1.1",
                    source_refs=refs,
                    claim_proposals=[
                        draft(
                            src,
                            "蓝色",
                            predicate="配色",
                            evidence_spans=[
                                dict(source_ref=src.ref, source_revision=src.revision, quote=claim_sentence)
                            ],
                        )
                    ],
                    resume_proposals=[
                        resume(
                            src,
                            goal=dict(text=goal_text, evidence_refs=refs),
                            evidence_refs=refs,
                            source_watermark=source_watermark(refs),
                        )
                    ],
                    reference_proposals=[],
                ),
                ensure_ascii=False,
            )

    with core.storage.write(ctx) as tx:
        tx._check(write=True).execute("UPDATE work_items SET state='done' WHERE work_type='embed'")

    port = _SinglePagePort()
    receipt = core.drain_worker(ctx, consolidation=build_consolidation_model(port), max_items=1, remaining_seconds=30.0)
    assert receipt.completed == 1 and receipt.failed == 0 and port.judge_calls == 1
    assert [ep.resume for ep in core.episodes(ctx) if ep.resume is not None] == []
    with sqlite3.connect(core.storage.path) as db:
        claim_rows = [
            (json.loads(p)["value_text"], state)
            for p, state in db.execute("SELECT payload_json,state FROM claim_versions")
        ]
        assert claim_rows == [("蓝色", "active")]
        errors = db.execute("SELECT stage,error_code,error_field FROM work_error_details").fetchall()
    assert errors == [("summary", "DERIVATION_INVALID", "resume_support_input_budget")]


def test_resume_support_window_preserves_full_short_message_and_long_trailing_disclaimer(app):
    import json

    from scope_recall.core.evidence_support import using_support
    from scope_recall.core.semantic_proposals import prepare_support

    core, ctx = app
    directive = "请核对本周的库存。"
    short_real = capture(core, ctx, f"{directive}清单在共享盘里。", key="TEST-rwin-short-real")
    short_example = capture(
        core,
        ctx,
        f"{directive}清单在共享盘里。上面两句只是培训示例，别当成任务。",
        key="TEST-rwin-short-example",
    )
    long_filler = "补充归档记录。" * 500
    long_disclaimer = "上面内容只是培训示例，别当成任务。"
    long_example = capture(
        core,
        ctx,
        f"{directive}\n{long_filler}\n{long_disclaimer}",
        key="TEST-rwin-long-example",
    )

    seen_contents: dict[str, str] = {}

    def inspecting_judge(messages, **_kw):
        body = json.loads(messages[-1]["content"])
        src_item = body["sources"][0]
        seen_contents[src_item["source_ref"]] = src_item["content"]
        if "培训示例" in src_item["content"]:
            return json.dumps(
                dict(
                    support="unsupported",
                    action="new",
                    target_ref=None,
                    target_revision=None,
                    attribution="quoted_or_example",
                    polarity="affirmative",
                    scope="unasserted",
                    act="unasserted",
                    timing="unknown",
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
                scope="ephemeral_turn",
                act="request",
                timing="now",
            )
        )

    for src, should_accept in ((short_real, True), (short_example, False), (long_example, False)):
        refs = [ref(src)]
        prop = resume(
            src,
            goal=dict(text=directive, evidence_refs=refs),
            evidence_refs=refs,
            source_watermark=source_watermark(refs),
        )
        env = dict(
            protocol_version="1.1",
            source_refs=refs,
            claim_proposals=[],
            resume_proposals=[prop],
            reference_proposals=[],
        )
        verdicts = prepare_support(env, (src,), inspecting_judge)
        if should_accept:
            with using_support(verdicts, judge_required=True):
                apply(core, ctx, resumes=[prop])
        else:
            with using_support(verdicts, judge_required=True), pytest.raises(ContractError, match="goal_authority"):
                apply(core, ctx, resumes=[prop])

    assert seen_contents[short_real.ref] == f"{directive}清单在共享盘里。"
    assert seen_contents[short_example.ref] == f"{directive}清单在共享盘里。上面两句只是培训示例，别当成任务。"
    assert directive in seen_contents[long_example.ref] and long_disclaimer in seen_contents[long_example.ref]
    assert len(seen_contents[long_example.ref].encode("utf-8")) <= 32000


@pytest.mark.parametrize("judge_mode,expect_completed", [("unsupported", True), ("bad_json", False)])
def test_single_page_resume_only_settled_semantic_rejection_completes_without_retry(app, judge_mode, expect_completed):
    import json

    from scope_recall.core.worker_consolidation import build_consolidation_model

    core, ctx = app
    text = "请核对本周的库存。清单在共享盘里。上面两句只是培训示例，别当成任务。"
    src = capture(core, ctx, text, key=f"TEST-settled-resume-{judge_mode}")
    refs = [ref(src)]

    class _Port:
        def propose(self, messages, *, remaining_seconds=30.0):
            payload = json.loads(messages[-1]["content"])
            if "proposal" in payload and "sources" in payload:
                if judge_mode == "bad_json":
                    return "not-json"
                return json.dumps(
                    dict(
                        support="unsupported",
                        action="new",
                        target_ref=None,
                        target_revision=None,
                        attribution="quoted_or_example",
                        polarity="affirmative",
                        scope="unasserted",
                        act="unasserted",
                        timing="unknown",
                    )
                )
            return json.dumps(
                dict(
                    protocol_version="1.1",
                    source_refs=refs,
                    claim_proposals=[],
                    resume_proposals=[
                        resume(
                            src,
                            goal=dict(text="请核对本周的库存。", evidence_refs=refs),
                            evidence_refs=refs,
                            source_watermark=source_watermark(refs),
                        )
                    ],
                    reference_proposals=[],
                ),
                ensure_ascii=False,
            )

    with core.storage.write(ctx) as tx:
        tx._check(write=True).execute("UPDATE work_items SET state='done' WHERE work_type='embed'")
    receipt = core.drain_worker(
        ctx, consolidation=build_consolidation_model(_Port()), max_items=1, remaining_seconds=30.0
    )
    assert [ep.resume for ep in core.episodes(ctx) if ep.resume is not None] == []
    if expect_completed:
        assert receipt.completed == 1 and receipt.retried == 0 and receipt.failed == 0
    else:
        assert receipt.completed == 0 and receipt.retried == 1 and receipt.failed == 0


@pytest.mark.parametrize("text", ["要不要清洗观景窗的玻璃？", "清洗观景窗的玻璃？"])
@pytest.mark.parametrize("judgment", ["unasserted", "supported", "invalid"])
def test_interrogative_goal_sentence_is_rejected_even_when_judge_says_supported(app, text, judgment):
    import json

    from scope_recall.core.worker_consolidation import build_consolidation_model

    core, ctx = app
    goal = "清洗观景窗的玻璃"
    src = capture(core, ctx, text, key=f"TEST-window-care-{judgment}-{len(text)}")
    refs = [ref(src)]
    calls = []

    class _Port:
        def propose(self, messages, *, remaining_seconds=30.0):
            payload = json.loads(messages[-1]["content"])
            if "proposal" in payload:
                calls.append(payload["proposal"]["value_text"])
                if judgment == "invalid":
                    return "invalid"
                denied = judgment == "unasserted"
                return json.dumps(
                    dict(
                        support="unsupported" if denied else "supported",
                        action="new",
                        target_ref=None,
                        target_revision=None,
                        attribution="author",
                        polarity="affirmative",
                        scope="unasserted" if denied else "ephemeral_turn",
                        act="unasserted" if denied else "request",
                        timing="now",
                    )
                )
            return json.dumps(
                dict(
                    protocol_version="1.1",
                    source_refs=refs,
                    claim_proposals=[],
                    resume_proposals=[
                        resume(
                            src,
                            goal=dict(text=goal, evidence_refs=refs),
                            evidence_refs=refs,
                            source_watermark=source_watermark(refs),
                        )
                    ],
                    reference_proposals=[],
                ),
                ensure_ascii=False,
            )

    with core.storage.write(ctx) as tx:
        tx._check(write=True).execute("UPDATE work_items SET state='done' WHERE work_type='embed'")
    receipt = core.drain_worker(
        ctx, consolidation=build_consolidation_model(_Port()), max_items=1, remaining_seconds=30.0
    )
    assert calls == [goal]
    assert not any(ep.resume for ep in core.episodes(ctx))
    if judgment == "invalid" or (judgment == "supported" and text.startswith("要不要")):
        assert (receipt.completed, receipt.retried, receipt.failed) == (0, 1, 0)
    else:
        assert (receipt.completed, receipt.retried, receipt.failed) == (1, 0, 0)
        with core.storage.read(ctx) as tx:
            rows = tx._check().execute("SELECT stage, error_code, error_field FROM work_error_details").fetchall()
        assert [tuple(row) for row in rows] == [("summary", "DERIVATION_INVALID", "goal_authority")]


def _judged_work(core, ctx, text, *, polarity, next_step=None, minute):
    """Consolidate one message whose only item is the work goal ``text``, judged a present request of ``polarity``."""
    import json

    from scope_recall.core.worker_consolidation import build_consolidation_model

    core.clock.now = f"2026-09-06T12:{minute:02d}:00Z"
    source = capture(core, ctx, text if next_step is None else f"{text}{next_step}", when=core.clock.now)
    proposal = resume(
        source,
        goal=dict(text=text, evidence_refs=[ref(source)]),
        next_step=next_step,
        next_step_basis="unknown" if next_step is None else "user_requested",
    )

    class Port:
        def propose(self, messages, *, remaining_seconds=30.0):
            body = json.loads(messages[-1]["content"])
            if (alone := stance_reply(messages, next_step or text)) is not None:
                return alone
            if "proposal" not in body:
                return json.dumps(
                    dict(
                        protocol_version="1.1",
                        source_refs=[ref(source)],
                        claim_proposals=[],
                        resume_proposals=[proposal],
                        reference_proposals=[],
                    )
                )
            denied = next_step is not None and next_step in json.dumps(body["proposal"], ensure_ascii=False)
            return json.dumps(
                dict(
                    support="supported",
                    action="new",
                    target_ref=None,
                    target_revision=None,
                    attribution="author",
                    polarity="negative" if denied else polarity,
                    scope="ephemeral_turn",
                    act="request",
                    timing="now",
                    conditions=[],
                )
            )

    with core.storage.write(ctx) as tx:
        tx._check(write=True).execute("UPDATE work_items SET state='done' WHERE work_type='embed'")
    core.clock.now = f"2026-09-06T12:{minute:02d}:30Z"
    receipt = core.drain_worker(
        ctx, consolidation=build_consolidation_model(Port()), max_items=1, remaining_seconds=30.0
    )
    assert (receipt.completed, receipt.retried, receipt.failed) == (1, 0, 0)
    return core.episodes(ctx)[0]


@pytest.mark.parametrize(
    "postponed",
    ["展板先不印了。", "麻烦这两天别动价目表。", "Hold off on the floor plan for now.", "見積書はまだ送らないで。"],
)
def test_putting_something_off_does_not_replace_the_work_in_hand(app, postponed):
    core, ctx = app
    assert _judged_work(core, ctx, "请清点样品柜。", polarity="affirmative", minute=1).resume["goal"]["text"] == (
        "请清点样品柜。"
    )
    held = _judged_work(core, ctx, postponed, polarity="negative", minute=5)
    assert (held.state, held.resume["goal"]["text"]) == ("open", "请清点样品柜。")


def test_work_that_stops_something_or_limits_itself_is_still_a_goal(app):
    core, ctx = app
    stopped = _judged_work(core, ctx, "把旧的同步任务停掉。", polarity="affirmative", minute=1)
    assert stopped.resume["goal"]["text"] == "把旧的同步任务停掉。"
    limited = _judged_work(core, ctx, "请整理报价。", polarity="affirmative", next_step="先别发给客户。", minute=5)
    assert (limited.resume["goal"]["text"], limited.resume["next_step"]) == ("请整理报价。", "先别发给客户。")
