"""Compaction repairs only existing, visible full-text tool projections."""

import sqlite3
from contextlib import closing

import pytest
from scope_recall.core import lexical_index
from scope_recall.core.delete_storage import group_digest
from scope_recall.core.events import indexed_terms, lexical_terms
from scope_recall.core.storage import Transaction
from scope_recall.maintenance import compact_lexical
from scope_recall.maintenance.compact_store import compact_store
from test_claims import app, capture, initial
from test_deletion import authorize, request

LONG_OUTPUT = "headsignal\n" + "trace " * 120 + "staleunique sharedkeep " + "trace " * 120 + "\ntailsignal"


def test_compaction_rebuilds_existing_historical_tool_postings_without_changing_evidence(app, tmp_path):
    core, ctx = app
    old = capture(core, ctx, LONG_OUTPUT, origin="tool_observation", key="TEST-old")
    capture(core, ctx, "TEST newer revision", origin="tool_observation", key="TEST-old", revision=2)
    capture(core, ctx, "sharedkeep in an ordinary source")
    claim, _ = initial(core, ctx)
    active = capture(core, ctx, LONG_OUTPUT, origin="tool_observation")
    duplicate = capture(core, ctx, LONG_OUTPUT, origin="tool_observation")
    target = tmp_path / "compacted.sqlite3"
    path = core.storage.path
    with closing(sqlite3.connect(path)) as db, db:
        identity = lexical_index.source_id(db, old.ref, old.revision)
        lexical_index.index_terms(db, identity, lexical_terms(old.event["content"]))
        active_id = lexical_index.source_id(db, active.ref, active.revision)
        active_terms = lexical_index.terms_of(db, active_id)
        duplicate_id = lexical_index.source_id(db, duplicate.ref, duplicate.revision)
        lexical_index.index_terms(db, duplicate_id, lexical_terms(duplicate.event["content"]))
        projections = (
            ("claim_lexical_postings", "subject_terms", "headfact"),
            ("claim_version_postings", "subject_term", "versionfact"),
        )
        for table, marker, term in projections:
            term_id = db.execute("INSERT INTO lexical_terms(term) VALUES (?) RETURNING term_id", (term,)).fetchone()[0]
            db.execute(f"INSERT INTO {table}(term_id,claim_id,{marker}) VALUES (?,?,0)", (term_id, claim.ref))
            lexical_index.index_terms(db, identity, (term,))
        db.execute("INSERT INTO lexical_terms(term) VALUES ('preexistingorphan')")
        assert "staleunique" in lexical_index.terms_of(db, identity)

    preview = compact_store(path)
    receipt = compact_store(path, output=target)
    with closing(sqlite3.connect(target)) as db:
        assert lexical_index.terms_of(db, identity) == indexed_terms(old.event)
        assert lexical_index.terms_of(db, active_id) == active_terms
        assert lexical_index.terms_of(db, duplicate_id) == active_terms
        saved = db.execute("SELECT content FROM source_events WHERE source_id=?", (identity,)).fetchone()
        assert saved == (LONG_OUTPUT,)
        retained = db.execute(
            "SELECT term FROM lexical_terms WHERE term IN "
            "('staleunique','preexistingorphan','sharedkeep','headfact','versionfact') ORDER BY term"
        ).fetchall()
        assert retained == [("headfact",), ("sharedkeep",), ("versionfact",)]
    assert preview["tool_lexical"]["sources_rebuilt"] == 2
    assert preview["tool_lexical"]["sources_current"] == 1
    assert preview["tool_lexical"]["estimated_bytes"] == 6 * 16 + 2 * 8 + len("staleuniquepreexistingorphan")
    assert receipt["tool_lexical"] == preview["tool_lexical"]
    assert compact_store(target)["tool_lexical"]["estimated_bytes"] == 0


def test_compaction_never_adds_postings_to_ineligible_sources(app, tmp_path):
    core, ctx = app
    deleted = capture(core, ctx, "TEST delete generates a group block operation")
    authorize(core, ctx, deleted)
    assert core.forget(ctx, request(deleted), remaining_seconds=10)["read_blocked"]
    sources = {
        kind: capture(core, ctx, LONG_OUTPUT, origin="tool_observation")
        for kind in ("absent", "blocked", "group", "held", "object", "suppressed", "short")
    }
    path = core.storage.path
    with closing(sqlite3.connect(path)) as db, db:
        ids = {kind: lexical_index.source_id(db, item.ref, item.revision) for kind, item in sources.items()}
        for source_id in ids.values():
            lexical_index.unindex(db, (source_id,))
            lexical_index.index_terms(db, source_id, ("onlylegacy",))
        lexical_index.unindex(db, (ids["absent"],))
        db.execute("UPDATE source_events SET read_blocked=1 WHERE source_id=?", (ids["blocked"],))
        db.execute("UPDATE source_events SET suppressed=1 WHERE source_id=?", (ids["suppressed"],))
        db.execute(
            "INSERT INTO source_safety VALUES (?,?,'pending_review','[]','2000-01-01',NULL)",
            (sources["held"].ref, sources["held"].revision),
        )
        db.execute(
            "INSERT INTO object_blocks SELECT 'event',?,scope_id,project_id,branch_id,1,1,"
            "(SELECT operation_id FROM deletion_operations LIMIT 1) FROM source_events WHERE source_id=?",
            (sources["object"].ref, ids["object"]),
        )
        db.execute(
            "UPDATE source_events SET content=? WHERE source_id=?",
            ("ﬃ " * 200, ids["short"]),  # The text still fits the excerpt after normalization.
        )
        key, scope, project, branch = db.execute(
            "SELECT source_group_key,scope_id,project_id,branch_id FROM source_events WHERE source_id=?",
            (ids["group"],),
        ).fetchone()
        digest = group_digest(ctx.binding, scope, project, branch, key)
        db.execute(
            "INSERT INTO source_group_blocks SELECT ?,?,?,?,1,1,operation_id FROM deletion_operations LIMIT 1",
            (digest, scope, project, branch),
        )
    target = tmp_path / "compacted.sqlite3"
    result = compact_store(path, output=target)
    assert result["tool_lexical"]["sources_rebuilt"] == 0
    with closing(sqlite3.connect(target)) as db:
        for kind, source_id in ids.items():
            assert lexical_index.terms_of(db, source_id) == (() if kind == "absent" else ("onlylegacy",))


@pytest.mark.parametrize("output", ["shortoutput tail", LONG_OUTPUT], ids=["short", "long"])
def test_compaction_withdraws_unsafe_legacy_tool_matches(app, tmp_path, output):
    core, ctx = app
    private = "left<private>syntheticprivatecanary</private>right\npublicprivate " + output
    payload = "c3ludGhldGljVHJhbnNwb3J0Q2FuYXJ5"
    transport = f"publictransport data:image/png;base64,{payload}\n" + output
    credential = "api_key=SyntheticScopeRecallTestCanary123456789\n" + output
    legacy = [
        (capture(core, ctx, "TEST old private", origin="tool_observation"), private, "syntheticprivatecanary"),
        (capture(core, ctx, "TEST old transport", origin="tool_observation"), transport, payload.lower()),
        (
            capture(core, ctx, "TEST old credential", origin="tool_observation"),
            credential,
            "syntheticscoperecalltestcanary123456789",
        ),
    ]
    shared = capture(core, ctx, "syntheticprivatecanary belongs to a separate source")
    safe = capture(core, ctx, output, origin="tool_observation")
    path = core.storage.path
    with closing(sqlite3.connect(path)) as db, db:
        ids = [lexical_index.source_id(db, item.ref, item.revision) for item, _, _ in legacy]
        for source_id, (_, raw, _) in zip(ids, legacy, strict=True):
            db.execute("UPDATE source_events SET content=? WHERE source_id=?", (raw, source_id))
            lexical_index.unindex(db, (source_id,))
            lexical_index.index_terms(db, source_id, lexical_terms(raw))
        originals = db.execute("SELECT * FROM source_events ORDER BY source_id").fetchall()
        db.row_factory = sqlite3.Row
        tx = Transaction(db, ctx, writable=False)
        for source, _, canary in legacy:
            assert source.ref in {item.ref for item in tx.sources.search_sources(canary)}

    preview = compact_store(path)
    target = tmp_path / "safety-compacted.sqlite3"
    receipt = compact_store(path, output=target)
    assert preview["tool_lexical"]["sources_rebuilt"] == len(legacy)
    assert preview["tool_lexical"]["postings_added"] == 0
    assert receipt["tool_lexical"] == preview["tool_lexical"]
    with closing(sqlite3.connect(target)) as db:
        assert db.execute("SELECT * FROM source_events ORDER BY source_id").fetchall() == originals
        assert lexical_index.terms_of(db, ids[2]) == ()
        assert not set(lexical_index.terms_of(db, ids[0])).intersection({"leftright", "private"})
        db.row_factory = sqlite3.Row
        tx = Transaction(db, ctx, writable=False)
        assert [item.ref for item in tx.sources.search_sources("syntheticprivatecanary")] == [shared.ref]
        for _, _, canary in legacy[1:]:
            assert not tx.sources.search_sources(canary)
        assert [item.ref for item in tx.sources.search_sources("publicprivate")] == [legacy[0][0].ref]
        assert [item.ref for item in tx.sources.search_sources("publictransport")] == [legacy[1][0].ref]
        signal = "headsignal" if output == LONG_OUTPUT else "shortoutput"
        assert safe.ref in {item.ref for item in tx.sources.search_sources(signal)}

    # A queued projection can still run after the offline copy is put back into service.
    with closing(sqlite3.connect(target)) as db, db:
        db.row_factory = sqlite3.Row
        tx = Transaction(db, ctx, writable=True)
        for source, _, canary in legacy:
            tx.sources.index_source(source.ref, source.revision)
            assert source.ref not in {item.ref for item in tx.sources.search_sources(canary)}
            assert tx.sources.source_projection_status(source.ref, source.revision)[0] == "ready"
        assert not tx.sources.search_sources("leftright")
    # Both modes leave the original index in place for explicit rollback.
    with closing(sqlite3.connect(path)) as db:
        db.row_factory = sqlite3.Row
        tx = Transaction(db, ctx, writable=False)
        for source, _, canary in legacy:
            assert source.ref in {item.ref for item in tx.sources.search_sources(canary)}


def test_compaction_reads_postings_once_per_page(app, monkeypatch):
    core, ctx = app
    for _ in range(5):
        capture(core, ctx, LONG_OUTPUT, origin="tool_observation")
    monkeypatch.setattr(compact_lexical, "_PAGE_SIZE", 2)
    statements = []
    with closing(sqlite3.connect(core.storage.path)) as db:
        db.set_trace_callback(statements.append)
        assert compact_lexical.measure_tool_lexical(db)["sources_current"] == 5
    posting_reads = [sql for sql in statements if "json_group_array" in sql and "lexical_postings" in sql]
    assert len(posting_reads) == 3


def test_compaction_preserves_only_safe_error_terms_from_eligible_omission_summaries(app, tmp_path):
    core, ctx = app
    envelope = "Tool execution summary (terminal): protocolmarker="
    marker = "; output_preview=omitted"
    summaries = [
        (envelope + "wire " * 240 + "; error=visiblelongerror" + marker, ("visiblelongerror",)),
        (envelope + "wire; error=<private>hiddenerror</private> visibleshorterror" + marker, ("visibleshorterror",)),
        (envelope + "wire; error=untrusted; <private>output_preview=omitted", ()),
    ]
    short_clean = envelope + "wire; error=ordinaryerror" + marker
    summaries.append((short_clean, lexical_terms(short_clean)))
    sources = [capture(core, ctx, "TEST legacy omission summary", origin="tool_observation") for _ in summaries]
    path = core.storage.path
    with closing(sqlite3.connect(path)) as db, db:
        ids = [lexical_index.source_id(db, item.ref, item.revision) for item in sources]
        for source_id, (summary, _) in zip(ids, summaries, strict=True):
            db.execute("UPDATE source_events SET content=? WHERE source_id=?", (summary, source_id))
            lexical_index.unindex(db, (source_id,))
            lexical_index.index_terms(db, source_id, lexical_terms(summary))
    target = tmp_path / "placeholder-compacted.sqlite3"
    preview = compact_store(path)
    assert preview["tool_lexical"]["sources_rebuilt"] == 3
    assert compact_store(path, output=target)["tool_lexical"] == preview["tool_lexical"]
    with closing(sqlite3.connect(target)) as db:
        assert [lexical_index.terms_of(db, source_id) for source_id in ids] == [keep for _, keep in summaries]


@pytest.mark.parametrize(
    "raw",
    [LONG_OUTPUT.replace("\n", "\x00", 1), "ﬃ " * 175 + " staleuniquemiddle " + "ﬃ " * 175],
    ids=["embedded-nul", "normalized-length"],
)
def test_compaction_uses_the_runtime_excerpt_boundary(app, tmp_path, raw):
    core, ctx = app
    source = capture(core, ctx, raw, origin="tool_observation")
    path = core.storage.path
    with closing(sqlite3.connect(path)) as db, db:
        source_id = lexical_index.source_id(db, source.ref, source.revision)
        lexical_index.unindex(db, (source_id,))
        lexical_index.index_terms(db, source_id, lexical_terms(raw))
    target = tmp_path / "excerpt-compacted.sqlite3"
    receipt = compact_store(path, output=target)
    assert receipt["tool_lexical"]["sources_rebuilt"] == 1
    with closing(sqlite3.connect(target)) as db:
        assert lexical_index.terms_of(db, source_id) == indexed_terms(source.event)


def test_compaction_and_unindex_withheld_reclaim_orphan_term_id_postings(app, tmp_path, monkeypatch):
    from scope_recall.core.backup_primitives import BackupError

    core, ctx = app
    stale = capture(core, ctx, LONG_OUTPUT, origin="tool_observation", key="TEST-orphan-stale")
    current = capture(core, ctx, LONG_OUTPUT, origin="tool_observation", key="TEST-orphan-current")
    path = core.storage.path

    with closing(sqlite3.connect(path)) as db, db:
        stale_id = lexical_index.source_id(db, stale.ref, stale.revision)
        current_id = lexical_index.source_id(db, current.ref, current.revision)
        assert stale_id is not None and current_id is not None
        # Stale tool source has full historical body terms PLUS two orphan term_ids absent from lexical_terms.
        lexical_index.index_terms(db, stale_id, lexical_terms(stale.event["content"]))
        db.execute(
            "INSERT INTO lexical_postings(term_id,source_id) VALUES (99999901,?),(99999902,?)", (stale_id, stale_id)
        )
        # Current tool source already has compact terms PLUS one orphan term_id.
        db.execute("INSERT INTO lexical_postings(term_id,source_id) VALUES (99999903,?)", (current_id,))

    preview = compact_store(path)
    target = tmp_path / "orphan-compacted.sqlite3"
    receipt = compact_store(path, output=target)
    assert preview["tool_lexical"]["sources_rebuilt"] == 2
    assert receipt["tool_lexical"] == preview["tool_lexical"]

    with closing(sqlite3.connect(target)) as db:
        orphans = db.execute(
            "SELECT count(*) FROM lexical_postings p WHERE NOT EXISTS "
            "(SELECT 1 FROM lexical_terms t WHERE t.term_id=p.term_id)"
        ).fetchone()[0]
        assert orphans == 0
        assert lexical_index.terms_of(db, stale_id) == indexed_terms(stale.event)
        assert lexical_index.terms_of(db, current_id) == indexed_terms(current.event)

    # Idempotency after compaction: zero remaining work or reclaimable bytes.
    second = compact_store(target)
    assert second["tool_lexical"]["sources_rebuilt"] == 0
    assert second["tool_lexical"]["postings_removed"] == 0
    assert second["tool_lexical"]["estimated_bytes"] == 0

    # Sibling unindex_withheld path also counts and deletes orphan term_id postings consistently.
    summary = (
        "Tool execution summary (terminal): protocolmarker="
        + "wire " * 240
        + "; error=visibleerr; output_preview=omitted"
    )
    withheld = capture(core, ctx, "TEST withheld orphan", origin="tool_observation", key="TEST-orphan-withheld")
    with closing(sqlite3.connect(path)) as db, db:
        wid = lexical_index.source_id(db, withheld.ref, withheld.revision)
        assert wid is not None
        db.execute("UPDATE source_events SET content=? WHERE source_id=?", (summary, wid))
        lexical_index.unindex(db, (wid,))
        lexical_index.index_terms(db, wid, ("visibleerr", "extrajunk"))
        db.execute("INSERT INTO lexical_postings(term_id,source_id) VALUES (99999904,?)", (wid,))
        dry = lexical_index.unindex_withheld(db, ("TEST-scope",), after_id=wid - 1, limit=10, dry_run=True)
        applied = lexical_index.unindex_withheld(db, ("TEST-scope",), after_id=wid - 1, limit=10, dry_run=False)
        assert dry["postings"] == applied["postings"] == 2
        assert lexical_index.postings_for_sources(db, (wid,))[wid] == (("visibleerr",), 0)

    # Diagnostic floor: staging mismatch surfaces source_id, expected/actual counts, and orphan count.
    monkeypatch.setattr(lexical_index, "unindex_beyond", lambda *_a, **_kw: 999)
    with (
        closing(sqlite3.connect(path)) as db,
        pytest.raises(
            BackupError, match=r"tool posting selection changed on the staging copy \(source_id=.*orphan_term_postings="
        ),
    ):
        compact_lexical._refresh_postings(db, apply=True)


def test_compaction_never_recycles_max_plus_one_or_cross_source_orphan_term_ids(app, tmp_path, monkeypatch):
    core, ctx = app
    s1 = capture(core, ctx, LONG_OUTPUT, origin="tool_observation", key="TEST-reuse-s1")
    h_src = capture(core, ctx, "ordinary human note without tool signals", key="TEST-reuse-human")
    s2 = capture(core, ctx, LONG_OUTPUT, origin="tool_observation", key="TEST-reuse-s2")
    monkeypatch.setattr(compact_lexical, "_PAGE_SIZE", 1)
    path = core.storage.path

    with closing(sqlite3.connect(path)) as db, db:
        s1_id = lexical_index.source_id(db, s1.ref, s1.revision)
        h_id = lexical_index.source_id(db, h_src.ref, h_src.revision)
        s2_id = lexical_index.source_id(db, s2.ref, s2.revision)
        assert s1_id is not None and h_id is not None and s2_id is not None
        # Remove 'headsignal' from the dictionary completely so rebuilding s1/s2 must allocate a new term_id.
        hs_row = db.execute("SELECT term_id FROM lexical_terms WHERE term='headsignal'").fetchone()
        assert hs_row is not None
        db.execute("DELETE FROM lexical_postings WHERE term_id=?", (hs_row[0],))
        db.execute("DELETE FROM lexical_terms WHERE term_id=?", (hs_row[0],))
        max_tid = db.execute("SELECT coalesce(max(term_id), 0) FROM lexical_terms").fetchone()[0]
        # Place orphan term_ids at MAX+1 (same source), MAX+2 (human source), and MAX+3 (next page tool source).
        db.execute("INSERT INTO lexical_postings(term_id,source_id) VALUES (?,?)", (max_tid + 1, s1_id))
        db.execute("INSERT INTO lexical_postings(term_id,source_id) VALUES (?,?)", (max_tid + 2, h_id))
        db.execute("INSERT INTO lexical_postings(term_id,source_id) VALUES (?,?)", (max_tid + 3, s2_id))

    preview = compact_store(path)
    target = tmp_path / "reuse-safe-compacted.sqlite3"
    receipt = compact_store(path, output=target)
    assert preview["tool_lexical"]["sources_rebuilt"] == 2
    assert receipt["tool_lexical"] == preview["tool_lexical"]

    with closing(sqlite3.connect(target)) as db:
        assert lexical_index.terms_of(db, s1_id) == indexed_terms(s1.event)
        assert lexical_index.terms_of(db, s2_id) == indexed_terms(s2.event)
        assert "headsignal" not in lexical_index.terms_of(db, h_id)
        new_hs_tid = db.execute("SELECT term_id FROM lexical_terms WHERE term='headsignal'").fetchone()[0]
        assert new_hs_tid > max_tid + 3
        tool_orphans = db.execute(
            "SELECT count(*) FROM lexical_postings p WHERE p.source_id IN (?,?) "
            "AND NOT EXISTS (SELECT 1 FROM lexical_terms t WHERE t.term_id=p.term_id)",
            (s1_id, s2_id),
        ).fetchone()[0]
        assert tool_orphans == 0

    again = compact_store(target)
    assert again["tool_lexical"]["sources_rebuilt"] == 0
    assert again["tool_lexical"]["estimated_bytes"] == 0


def test_post_compaction_claim_writes_shared_import_and_int64_max_orphan_safety(app, tmp_path):
    import json
    import shutil

    from scope_recall.core.evidence_support import using_support
    from scope_recall.core.semantic_proposals import prepare_support
    from scope_recall.maintenance.shared_import import _copy_source_postings
    from test_claims import accept

    core, ctx = app
    human = capture(core, ctx, "ordinary human note without tool signals", key="TEST-claim-human")
    tool = capture(core, ctx, LONG_OUTPUT, origin="tool_observation", key="TEST-claim-tool")
    path = core.storage.path

    with closing(sqlite3.connect(path)) as db, db:
        t_id = lexical_index.source_id(db, tool.ref, tool.revision)
        assert t_id is not None
        lexical_index.index_terms(db, t_id, lexical_terms(tool.event["content"]))

    dec_text = "TEST-palette 选用鸢尾蓝。"
    dec_src = capture(core, ctx, dec_text, key="TEST-claim-before-compact")

    with closing(sqlite3.connect(path)) as db, db:
        h_id = lexical_index.source_id(db, human.ref, human.revision)
        assert h_id is not None
        max_tid = db.execute("SELECT coalesce(max(term_id), 0) FROM lexical_terms").fetchone()[0]
        db.execute("INSERT INTO lexical_postings(term_id,source_id) VALUES (?,?)", (max_tid + 1, h_id))
        db.execute("INSERT INTO lexical_postings(term_id,source_id) VALUES (?,?)", (max_tid + 2, t_id))

    compacted_path = tmp_path / "post-claim-compacted.sqlite3"
    assert compact_store(path, output=compacted_path)["tool_lexical"] == compact_store(path)["tool_lexical"]

    # 1. Putting the compacted copy back into live service at `path` and accepting an active decision
    # from a pre-existing source (no intervening capture/index_terms!) whose predicate ('color') is
    # absent from lexical_terms; claim/version projection must NEVER recycle the human orphan term_id.
    orig_backup = tmp_path / "orig.sqlite3"
    shutil.copy2(path, orig_backup)
    shutil.copy2(compacted_path, path)
    prop = {
        "kind": "decision",
        "subject": "TEST-palette",
        "predicate": "color",
        "value_text": "鸢尾蓝",
        "conditions": [],
        "statement_kind": "assertion",
        "valid_from": dec_src.event["occurred_at"],
        "valid_to": None,
        "evidence_spans": [
            {
                "source_ref": dec_src.ref,
                "source_revision": dec_src.revision,
                "quote": dec_text,
                "start": 0,
                "end": len(dec_text),
            }
        ],
    }
    verdicts = prepare_support(
        {"protocol_version": "1.1", "source_refs": [f"{dec_src.ref}@{dec_src.revision}"], "claim_proposals": [prop]},
        (dec_src,),
        lambda *_a, **_kw: json.dumps(
            {
                "support": "supported",
                "action": "new",
                "target_ref": None,
                "target_revision": None,
                "attribution": "author",
                "polarity": "affirmative",
                "scope": "durable",
                "act": "decision",
                "timing": "now",
            }
        ),
    )
    with using_support(verdicts):
        assert accept(core, ctx, prop).items[0].state == "active"

    with closing(sqlite3.connect(path)) as db:
        db.row_factory = sqlite3.Row
        tx = Transaction(db, ctx, writable=False)
        hits = [item.ref for item in tx.sources.search_sources("color")]
        assert human.ref not in hits
        assert "color" not in lexical_index.terms_of(db, h_id)

    shutil.copy2(orig_backup, path)

    # 2. Shared import dictionary merge must also skip orphan term_ids in destination store.
    src_db_path = tmp_path / "import_src.sqlite3"
    shutil.copy2(compacted_path, src_db_path)
    with closing(sqlite3.connect(src_db_path)) as sdb, sdb:
        lexical_index.ensure_terms(sdb, ("sharedimportbrandnew",))
    with closing(sqlite3.connect(compacted_path)) as ddb, ddb, closing(sqlite3.connect(src_db_path)) as sdb:
        ddb.row_factory = sqlite3.Row
        sdb.row_factory = sqlite3.Row
        _copy_source_postings(ddb, sdb, source_offset=100_000)
        assert "sharedimportbrandnew" not in lexical_index.terms_of(ddb, h_id)
        imported_tid = ddb.execute("SELECT term_id FROM lexical_terms WHERE term='sharedimportbrandnew'").fetchone()[0]
        assert imported_tid > max_tid + 1


def test_int64_max_orphan_term_id_compaction_and_live_capture_safety(app, tmp_path):
    core, ctx = app
    human = capture(core, ctx, "ordinary human note without tool signals", key="TEST-int64-human")
    tool = capture(core, ctx, LONG_OUTPUT, origin="tool_observation", key="TEST-int64-tool")
    path = core.storage.path
    int64_max = (1 << 63) - 1
    with closing(sqlite3.connect(path)) as db, db:
        h_id = lexical_index.source_id(db, human.ref, human.revision)
        t_id = lexical_index.source_id(db, tool.ref, tool.revision)
        assert h_id is not None and t_id is not None
        lexical_index.index_terms(db, t_id, lexical_terms(tool.event["content"]))
        hs_row = db.execute("SELECT term_id FROM lexical_terms WHERE term='headsignal'").fetchone()
        if hs_row is not None:
            db.execute("DELETE FROM lexical_postings WHERE term_id=?", (hs_row[0],))
            db.execute("DELETE FROM lexical_terms WHERE term_id=?", (hs_row[0],))
        db.execute("INSERT OR IGNORE INTO lexical_postings(term_id,source_id) VALUES (?,?)", (int64_max, h_id))

    max_target = tmp_path / "int64max-compacted.sqlite3"
    max_preview = compact_store(path)
    max_receipt = compact_store(path, output=max_target)
    assert max_receipt["tool_lexical"] == max_preview["tool_lexical"]
    capture(core, ctx, "freshliveword after int64max orphan", key="TEST-after-int64max")
