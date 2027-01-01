"""Time-stratified macro overview retrieval over summaries, episodes, and high-salience claims.

Read-only, zero-schema-migration path for ``mode="overview"`` and broad multi-month
explicit fallbacks. Avoids full-index lexical scans, vector HTTP, and ONNX reranking
by sampling existing high-signal derived layers per calendar bucket and passing every
item through the canonical hydration, visibility, secret, and release fences.
"""

from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, tzinfo
from typing import Any

from ..contracts import ContractError
from .claims import canonical_time
from .events import lexical_terms
from .injection_guard import blocked_refs
from .recall_budget import estimate_tokens
from .recall_channels import candidate_sql_interrupted
from .recall_needs import _question_names
from .recall_policy import _asked_text, asked_terms, meaningful_query_terms, shares_enough
from .recall_scope import query_time
from .retrieval import CandidateRef, RetrievedObject, SearchContext
from .retrieval_storage import _NEWER_SOURCE, _coarse_to_fine, _marks, cached_document_frequency
from .summary_validity import CONVERSATION_SUMMARY_REASONS

_BROAD_SPAN_DAYS = 35
_DEFAULT_OVERVIEW_DAYS = 365
_MAX_BUCKETS = 12
_SUMMARY_PER_BUCKET = 8
_EPISODE_PER_BUCKET = 6
_CLAIM_PER_BUCKET = 12
_FALLBACK_EVENT_PER_BUCKET = 2
_FALLBACK_EVENT_INNER_LIMIT = 64


@dataclass(frozen=True)
class OverviewOptions:
    """Parameters controlling macro overview collection and admission."""

    limit: int
    base_score: float = 1.0
    require_affinity: bool = False
    admit: Callable[[CandidateRef], RetrievedObject | None] | None = None


_SQL_MAX_UPPER = "9999-12-31T23:59:60"


def _parse_utc(stamp: str) -> datetime:
    return datetime.fromisoformat(stamp.replace("Z", "+00:00")).astimezone(UTC)


def _safe_add_seconds(moment: datetime, seconds: int) -> datetime:
    try:
        return moment + timedelta(seconds=seconds)
    except OverflowError:
        return datetime.max.replace(tzinfo=UTC)


def _safe_sub_days(moment: datetime, days: int) -> datetime:
    try:
        return moment - timedelta(days=days)
    except OverflowError:
        return datetime.min.replace(tzinfo=UTC)


def _iso_sql_bound(moment: datetime) -> str:
    """UTC timestamp prefix compatible with both '+00:00' and 'Z' ISO-8601 rows in SQLite range scans."""
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S")


def _iso_sql_upper(moment: datetime) -> str:
    """Exclusive upper second-precision SQL bound that never overflows at ``datetime.max``."""
    try:
        return _iso_sql_bound(moment + timedelta(seconds=1))
    except OverflowError:
        return _SQL_MAX_UPPER


def _upper_bound(context: SearchContext) -> datetime:
    now_dt = _parse_utc(context.now)
    return min(_parse_utc(context.as_of), now_dt) if context.as_of is not None else now_dt


def _effective_now_iso(context: SearchContext) -> str:
    return _upper_bound(context).isoformat().replace("+00:00", "Z")


def _resolved_query_windows(context: SearchContext) -> tuple[bool, tuple[tuple[datetime, datetime], ...]]:
    """Return (explicitly_bounded, discrete non-empty UTC [start, end) windows)."""
    upper_dt = _upper_bound(context)
    upper_excl = _safe_add_seconds(upper_dt, 1)
    if context.since is not None or context.until is not None:
        end_dt = min(_parse_utc(context.until), upper_dt) if context.until is not None else upper_dt
        start_dt = (
            _parse_utc(context.since) if context.since is not None else _safe_sub_days(end_dt, _DEFAULT_OVERVIEW_DAYS)
        )
        if start_dt > end_dt:
            return True, ()
        return True, ((start_dt, _safe_add_seconds(end_dt, 1)),)
    qt = context.time
    if qt is None:
        qt = query_time(context.query, now=_effective_now_iso(context), zone=context.zone, include_broad=True)
    if qt is None or not qt.windows:
        return False, ()
    windows: list[tuple[datetime, datetime]] = []
    for raw_start, raw_end in qt.windows:
        w_start = _parse_utc(raw_start)
        w_end = min(_parse_utc(raw_end), upper_excl)
        if w_start < w_end:
            windows.append((w_start, w_end))
    return True, tuple(windows)


def _resolved_query_window(context: SearchContext) -> tuple[bool, tuple[datetime, datetime] | None]:
    """Return (explicitly_bounded, UTC [start, end) or None when empty/absent)."""
    explicit, windows = _resolved_query_windows(context)
    if not explicit:
        return False, None
    if not windows:
        return True, None
    return True, (min(s for s, _ in windows), max(e for _, e in windows))


def overview_window(context: SearchContext) -> tuple[datetime, datetime] | None:
    """Return UTC [start, end) bounds for macro overview, None if an explicit bound is empty, else trailing 365d."""
    explicit, resolved = _resolved_query_window(context)
    if explicit:
        return resolved
    upper_dt = _upper_bound(context)
    return _safe_sub_days(upper_dt, _DEFAULT_OVERVIEW_DAYS), _safe_add_seconds(upper_dt, 1)


def is_broad_horizon_query(context: SearchContext) -> bool:
    """Whether an explicit query asks across a multi-month horizon (> 35 calendar days)."""
    _explicit, resolved = _resolved_query_window(context)
    if resolved is None:
        return False
    start_dt, end_dt = resolved
    return (end_dt - start_dt) > timedelta(days=_BROAD_SPAN_DAYS)


def broad_horizon_min_months(context: SearchContext) -> int:
    """Minimum distinct months expected before treating a broad horizon recall as non-skewed."""
    _explicit, resolved = _resolved_query_window(context)
    if resolved is None:
        return 2
    start_dt, end_dt = resolved
    return 4 if (end_dt - start_dt) >= timedelta(days=150) else 2


def _calendar_buckets(
    start_dt: datetime, end_dt: datetime, *, zone: tzinfo | None = None
) -> list[tuple[str, str, str]]:
    """Build up to 12 contiguous [start_iso, end_iso) calendar buckets in caller's local timezone."""
    span = end_dt - start_dt
    if span <= timedelta(0):
        return []
    tz = zone if zone is not None else UTC
    if span > timedelta(days=45):
        local_start = start_dt.astimezone(tz)
        local_end = end_dt.astimezone(tz)
        months: list[tuple[str, datetime, datetime]] = []
        cursor = datetime(local_start.year, local_start.month, 1, tzinfo=tz)
        while cursor < local_end:
            next_year = cursor.year + (1 if cursor.month == 12 else 0)
            next_month = 1 if cursor.month == 12 else cursor.month + 1
            nxt = datetime(next_year, next_month, 1, tzinfo=tz)
            b_start = max(cursor, local_start)
            b_end = min(nxt, local_end)
            if b_start < b_end:
                months.append((cursor.strftime("%Y-%m"), b_start.astimezone(UTC), b_end.astimezone(UTC)))
            cursor = nxt
        if len(months) <= _MAX_BUCKETS:
            return [(label, _iso_sql_bound(b_start), _iso_sql_bound(b_end)) for label, b_start, b_end in months]
        buckets: list[tuple[str, str, str]] = []
        for idx in range(_MAX_BUCKETS):
            lo = (idx * len(months)) // _MAX_BUCKETS
            hi = ((idx + 1) * len(months)) // _MAX_BUCKETS
            if lo < hi:
                label, b_start, b_end = months[lo][0], months[lo][1], months[hi - 1][2]
                buckets.append((label, _iso_sql_bound(b_start), _iso_sql_bound(b_end)))
        return buckets
    count = max(1, min(6, max(1, span.days // 5)))
    step = span / count
    buckets = []
    for idx in range(count):
        b_start = start_dt + step * idx
        b_end = end_dt if idx + 1 == count else start_dt + step * (idx + 1)
        if b_start < b_end:
            buckets.append((f"b{idx:02d}", _iso_sql_bound(b_start), _iso_sql_bound(b_end)))
    return buckets


def _bucket_for(stamp: str | None, buckets: list[tuple[str, str, str]]) -> str | None:
    if not stamp:
        return None
    try:
        canon = canonical_time(stamp)
    except ContractError:
        return None
    if canon is None:
        return None
    norm = canon[:19]
    for label, b_start, b_end in buckets:
        if b_start <= norm < b_end:
            return label
    return None


_CJK_RUN_RE = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]{2,}")
_EDGE_PARTICLE_DE = re.compile(
    r"(?:^|(?<=[\sA-Za-z0-9,，:：;；、。！？!?]))的+|的+(?=$|[\sA-Za-z0-9,，:：;；、。！？!?])"
)
_COMMON_DF_FLOOR = 16


@dataclass(frozen=True)
class _AffinitySpec:
    """Query affinity rules: gentle boost in overview mode, strict topic match in broad current/history fallback."""

    terms: frozenset[str]
    anchor_terms: frozenset[str]
    required_names: tuple[frozenset[str], ...]
    strict: bool
    all_common: bool = False


def _clean_affinity_text(rest_query: str) -> str:
    """NFKC-normalize, strip framing phrases, and trim orphaned boundary possessive '的' particles."""
    normalized = unicodedata.normalize("NFKC", rest_query)
    asked = _asked_text(normalized)
    stripped = _EDGE_PARTICLE_DE.sub(" ", asked)
    return " ".join(stripped.split())


def _is_cjk_seam(run: str, idx: int, df: dict[str, int]) -> bool:
    """Detect statistical cross-word CJK bigrams flanked by much more frequent neighboring bigrams."""
    cur = df.get(run[idx : idx + 2], 0)
    left = df.get(run[idx - 1 : idx + 1], 0) if idx >= 1 else 0
    right = df.get(run[idx + 1 : idx + 3], 0) if idx + 3 <= len(run) else 0
    if idx == 0:
        return right >= _COMMON_DF_FLOOR and (cur == 0 or right >= cur * 8)
    if idx == len(run) - 2:
        return left >= _COMMON_DF_FLOOR and (cur == 0 or left >= cur * 8)
    threshold = 2 if cur == 0 else max(3, cur * 3)
    if min(left, right) >= threshold and cur < min(left, right):
        return True
    next_word = df.get(run[idx + 2 : idx + 4], 0) if idx + 4 <= len(run) else 0
    if min(left, next_word) >= threshold and cur < min(left, next_word):
        return True
    prev_word = df.get(run[idx - 2 : idx], 0) if idx >= 2 else 0
    return min(prev_word, right) >= threshold and cur < min(prev_word, right)


def _strip_cjk_cross_word_seams(rest_query: str, terms: frozenset[str], df: dict[str, int]) -> frozenset[str]:
    """Drop CJK boundary bigrams bridging adjacent real words while keeping low-DF domain terms intact."""
    if not df or len(terms) < 2:
        return terms
    seams: set[str] = set()
    for match in _CJK_RUN_RE.finditer(unicodedata.normalize("NFKC", rest_query).casefold()):
        run = match.group(0)
        if len(run) < 3:
            continue
        for idx in range(0, len(run) - 1):
            bigram = run[idx : idx + 2]
            if bigram in terms and _is_cjk_seam(run, idx, df):
                seams.add(bigram)
    cleaned = terms - seams
    return cleaned if cleaned else terms


def _alias_name_groups(tx, entity_fence: tuple[tuple[str, int], ...]) -> list[set[str]]:
    """Collect casefolded equivalence classes of entity aliases from ``entity_fence``."""
    groups: list[set[str]] = []
    if not entity_fence or not hasattr(tx, "claims"):
        return groups
    for ref, rev in entity_fence:
        version = tx.claims.version(ref, rev)
        if version is None:
            continue
        subj = str(version.payload.get("subject") or "").strip().casefold()
        val = str(version.payload.get("value_text") or "").strip().casefold()
        pair = {n for n in (subj, val) if n}
        if len(pair) < 2:
            continue
        merged = [g for g in groups if g & pair]
        if merged:
            target = merged[0]
            target.update(pair)
            for other in merged[1:]:
                target.update(other)
                groups.remove(other)
        else:
            groups.append(pair)
    return groups


def _required_name_groups(tx, rest_query: str, entity_fence: tuple[tuple[str, int], ...]) -> tuple[frozenset[str], ...]:
    """Group required proper names so entity aliases match disjunctively (OR) rather than conjunctively (AND)."""
    names = tuple(name.casefold() for name in _question_names(rest_query))
    if not names:
        return ()
    alias_groups = _alias_name_groups(tx, entity_fence)
    result: list[frozenset[str]] = []
    seen_groups: set[int] = set()
    for name in names:
        matched_idx = next((idx for idx, grp in enumerate(alias_groups) if name in grp), None)
        if matched_idx is not None:
            if matched_idx not in seen_groups:
                seen_groups.add(matched_idx)
                result.append(frozenset(alias_groups[matched_idx]))
        else:
            singleton = frozenset((name,))
            if singleton not in result:
                result.append(singleton)
    return tuple(result)


def _build_affinity_spec(
    tx,
    rest_query: str,
    *,
    require_affinity: bool,
    entity_fence: tuple[tuple[str, int], ...] = (),
) -> _AffinitySpec:
    cleaned_text = _clean_affinity_text(rest_query)
    if not require_affinity:
        return _AffinitySpec(frozenset(meaningful_query_terms(cleaned_text or rest_query)), frozenset(), (), False)
    terms = frozenset(asked_terms(cleaned_text) or meaningful_query_terms(cleaned_text))
    try:
        required_names = _required_name_groups(tx, cleaned_text or rest_query, entity_fence)
        if not terms:
            return _AffinitySpec(terms, frozenset(), required_names, True)
        df = cached_document_frequency(tx, terms, limit=64) if hasattr(tx, "_check") else {}
    except sqlite3.OperationalError as exc:
        if not candidate_sql_interrupted(exc):
            raise
        # Fail closed unconditionally on strict topic matching if deadline expired before affinity resolved.
        return _AffinitySpec(frozenset(), frozenset(), (frozenset(),), True)
    terms = _strip_cjk_cross_word_seams(cleaned_text, terms, df)
    # Drop zero-DF alias terms when a sibling alias in the same entity group is present in the corpus.
    for group in required_names:
        if len(group) > 1 and any(df.get(name, 0) > 0 for name in group):
            reduced = frozenset(t for t in terms if t not in group or df.get(t, 0) > 0)
            if reduced:
                terms = reduced
    counts = [df.get(term, 0) for term in terms]
    min_df, max_df = min(counts), max(counts)
    all_common = bool(df) and min_df >= _COMMON_DF_FLOOR
    if all_common:
        anchors = frozenset()
    elif min_df < max_df:
        anchor_cap = 0 if min_df == 0 else max(min_df * 2, min_df + 1)
        anchors = frozenset(term for term in terms if df.get(term, 0) <= anchor_cap and df.get(term, 0) < max_df)
    else:
        anchors = terms
    return _AffinitySpec(terms, anchors, required_names, True, all_common=all_common)


def _match_affinity(text: str, spec: _AffinitySpec) -> int | None:
    """Return affinity hit count, or None when strict topic matching rejects the candidate."""
    if not spec.terms and not spec.required_names:
        return None if spec.strict else 0
    if not text:
        return None if spec.strict else 0
    if spec.strict and spec.required_names:
        folded = text.casefold()
        if any(not any(name in folded for name in group) for group in spec.required_names):
            return None
    tokens = lexical_terms(text) if spec.terms else frozenset()
    hits = len(spec.terms.intersection(tokens))
    if not spec.strict:
        return hits
    if spec.anchor_terms and not spec.anchor_terms.intersection(tokens):
        return None
    if spec.terms:
        if spec.all_common:
            if hits < 1:
                return None
        elif not shares_enough(hits, len(spec.terms)):
            return None
    return hits


def _bucket_case_sql(expr: str, buckets: list[tuple[str, str, str]]) -> tuple[str, tuple[str, ...]]:
    """Build a single SQL CASE expression partitioning ``expr`` across ``buckets``."""
    if len(buckets) <= 1:
        return "0", ()
    contiguous = all(buckets[idx][2] == buckets[idx + 1][1] for idx in range(len(buckets) - 1))
    if contiguous:
        whens = " ".join(f"WHEN {expr}<? THEN {idx}" for idx in range(len(buckets) - 1))
        return f"CASE {whens} ELSE {len(buckets) - 1} END", tuple(b_end for _label, _b_start, b_end in buckets[:-1])
    whens = " ".join(f"WHEN {expr}>=? AND {expr}<? THEN {idx}" for idx in range(len(buckets)))
    params = tuple(bound for _label, b_start, b_end in buckets for bound in (b_start, b_end))
    return f"CASE {whens} ELSE -1 END", params


def _bucket_where_sql(expr: str, buckets: list[tuple[str, str, str]]) -> tuple[str, tuple[str, ...]]:
    """Restrict ``expr`` to active bucket ranges before ROW_NUMBER so gap periods never steal bucket quota."""
    contiguous = len(buckets) <= 1 or all(buckets[idx][2] == buckets[idx + 1][1] for idx in range(len(buckets) - 1))
    if contiguous:
        return f"{expr}>=? AND {expr}<?", (buckets[0][1], buckets[-1][2])
    clauses = " OR ".join(f"({expr}>=? AND {expr}<?)" for _ in buckets)
    params = tuple(bound for _label, b_start, b_end in buckets for bound in (b_start, b_end))
    return f"({clauses})", params


def _affinity_term_ids(conn, affinity: _AffinitySpec) -> tuple[int, ...]:
    """Resolve indexed lexical term_ids for SQL-side bucket affinity boost before ROW_NUMBER truncation."""
    terms = tuple(sorted(affinity.anchor_terms or affinity.terms))[:32]
    if not terms:
        return ()
    return tuple(
        int(row[0]) for row in conn.execute(f"SELECT term_id FROM lexical_terms WHERE term IN ({_marks(terms)})", terms)
    )


def _layer_bucket_params(
    context: SearchContext, buckets: list[tuple[str, str, str]], affinity: _AffinitySpec, per_bucket: int
) -> tuple[tuple[str, ...], str, str, str, tuple[str, ...], str, tuple[str, ...], int]:
    """Shared scope, SQL bucket partition, and per-bucket over-fetch inputs for overview layer queries."""
    scopes = tuple(sorted(context.trusted_context.allowed_scope_ids))
    bucket_case, bucket_params = _bucket_case_sql("occ", buckets)
    occ_where, occ_where_params = _bucket_where_sql("occ", buckets)
    mult = 6 if affinity.strict else (4 if affinity.terms else 1)
    return (
        scopes,
        _marks(scopes),
        buckets[0][1],
        bucket_case,
        bucket_params,
        occ_where,
        occ_where_params,
        per_bucket * mult,
    )


def _rank_layer_rows(
    rows,
    buckets: list[tuple[str, str, str]],
    affinity: _AffinitySpec,
    *,
    per_bucket: int,
    parse_row: Callable[[Any], tuple[str, str, tuple[Any, ...], CandidateRef]],
) -> dict[str, list[CandidateRef]]:
    """Filter raw overview rows by bucket and affinity, then keep top ``per_bucket`` per bucket."""
    by_bucket: dict[str, list[tuple[tuple[Any, ...], CandidateRef]]] = {}
    for row in rows:
        stamp, text, tie_key, cand = parse_row(row)
        label = _bucket_for(stamp, buckets)
        if label is None:
            continue
        aff = _match_affinity(text, affinity)
        if aff is None:
            continue
        by_bucket.setdefault(label, []).append(((aff, *tie_key), cand))
    return {
        label: [cand for _key, cand in sorted(entries, key=lambda item: item[0], reverse=True)[:per_bucket]]
        for label, entries in by_bucket.items()
    }


def _query_summaries(
    tx,
    context: SearchContext,
    buckets: list[tuple[str, str, str]],
    affinity: _AffinitySpec,
) -> dict[str, list[CandidateRef]]:
    """Query completed summaries in one pass, bucketed by real evidence occurred_at with last_activity fallback."""
    conn = tx._check()
    trusted = context.trusted_context
    scopes, scope_marks, start_iso, bucket_case, bucket_params, occ_where, occ_where_params, row_cap = (
        _layer_bucket_params(context, buckets, affinity, _SUMMARY_PER_BUCKET)
    )
    as_of_upper = _iso_sql_upper(_upper_bound(context)) if context.as_of is not None else None
    aff_ids = _affinity_term_ids(conn, affinity)
    id_csv = ",".join(map(str, aff_ids))
    aff_expr = (
        f"(SELECT COUNT(*) FROM claim_lexical_postings p WHERE p.claim_id=c.claim_id AND p.term_id IN ({id_csv}))"
        if aff_ids
        else "0"
    )
    ev_fence = "AND se.occurred_at<?" if as_of_upper is not None else ""
    rec_fence = "AND v.recorded_from<?" if as_of_upper is not None else ""
    fence_params: tuple[object, ...] = (as_of_upper,) if as_of_upper is not None else ()
    rows = conn.execute(
        f"""WITH sum_occ AS MATERIALIZED (
            SELECT p.claim_ref, p.claim_revision, g.total_units, p.ordinal, {aff_expr} AS aff_hits,
                   COALESCE(
                       (SELECT MAX(se.occurred_at) FROM evidence_links el
                        JOIN source_events se ON se.event_id=el.source_ref AND se.source_revision=el.source_revision
                        WHERE el.object_kind='claim' AND el.object_ref=p.claim_ref
                          AND el.object_revision=p.claim_revision {ev_fence}),
                       g.last_activity
                   ) AS occ
            FROM summary_groups g
            JOIN summary_parts p ON p.group_key=g.group_key AND p.generation=g.generation
            JOIN claims c ON c.claim_id=p.claim_ref AND c.current_revision=p.claim_revision
            JOIN claim_versions v ON v.claim_id=c.claim_id AND v.revision=p.claim_revision
            WHERE g.state='complete' AND g.covered_units=g.total_units
              AND g.last_activity>=?
              AND g.scope_id IN ({scope_marks})
              AND g.project_id IS ? AND g.branch_id IS ?
              AND p.coverage_json!='[]'
              AND p.ordinal=(SELECT MIN(p2.ordinal) FROM summary_parts p2
                  WHERE p2.group_key=g.group_key AND p2.generation=g.generation AND p2.coverage_json!='[]')
              AND c.read_blocked=0 AND c.suppressed=0 AND v.state='active' {rec_fence}
              AND NOT EXISTS(SELECT 1 FROM object_blocks b
                  WHERE b.object_kind='claim' AND b.object_ref=c.claim_id
                    AND (b.read_blocked=1 OR b.suppressed=1))
              AND NOT EXISTS(SELECT 1 FROM restored_absence_blocks a
                  WHERE a.object_kind='claim' AND a.object_ref=c.claim_id)
        ), ranked AS (
            SELECT claim_ref, claim_revision, total_units, occ,
                   ROW_NUMBER() OVER (
                       PARTITION BY {bucket_case}
                       ORDER BY aff_hits DESC, total_units DESC, occ DESC, ordinal ASC
                   ) AS rn
            FROM sum_occ
            WHERE {occ_where}
        )
        SELECT r.claim_ref, r.claim_revision, r.total_units, r.occ,
               json_extract(v2.payload_json, '$.value_text') AS body
        FROM ranked r
        JOIN claim_versions v2 ON v2.claim_id=r.claim_ref AND v2.revision=r.claim_revision
        WHERE r.rn<=?""",
        (
            *fence_params,
            start_iso,
            *scopes,
            trusted.project_id,
            trusted.branch_id,
            *fence_params,
            *bucket_params,
            *occ_where_params,
            row_cap,
        ),
    ).fetchall()
    return _rank_layer_rows(
        rows,
        buckets,
        affinity,
        per_bucket=_SUMMARY_PER_BUCKET,
        parse_row=lambda r: (
            str(r[3] or ""),
            str(r[4] or ""),
            (int(r[2] or 0), str(r[3] or "")),
            CandidateRef("claim", str(r[0]), int(r[1]), "overview", rank=1),
        ),
    )


def _query_episodes(
    tx,
    context: SearchContext,
    buckets: list[tuple[str, str, str]],
    affinity: _AffinitySpec,
) -> dict[str, list[CandidateRef]]:
    """Query episodes with resumes in one pass, bucketed by real event occurred_at without blob temp sorts."""
    conn = tx._check()
    trusted = context.trusted_context
    scopes, scope_marks, start_iso, bucket_case, bucket_params, occ_where, occ_where_params, row_cap = (
        _layer_bucket_params(context, buckets, affinity, _EPISODE_PER_BUCKET)
    )
    as_of_upper = _iso_sql_upper(_upper_bound(context)) if context.as_of is not None else None
    if as_of_upper is not None:
        ep_rev_join = (
            "JOIN episode_versions v ON v.episode_id=e.episode_id AND v.revision=("
            "SELECT MAX(v0.revision) FROM episode_versions v0 "
            "WHERE v0.episode_id=e.episode_id AND v0.recorded_at<?)"
        )
        ep_fence = "AND se.occurred_at<?"
        ep_prefix_params: tuple[object, ...] = (as_of_upper, as_of_upper, as_of_upper)
    else:
        ep_rev_join = "JOIN episode_versions v ON v.episode_id=e.episode_id AND v.revision=e.current_revision"
        ep_fence = ""
        ep_prefix_params = ()
    rows = conn.execute(
        f"""WITH ep_occ AS MATERIALIZED (
            SELECT e.episode_id, v.revision, v.state, length(v.resume_json) AS resume_len,
                   COALESCE(
                       (SELECT se.occurred_at FROM episode_events ee
                        JOIN source_events se ON se.event_id=ee.source_ref AND se.source_revision=ee.source_revision
                        WHERE ee.episode_id=e.episode_id {ep_fence} ORDER BY ee.sequence DESC LIMIT 1),
                       (SELECT MAX(se.occurred_at) FROM evidence_links el
                        JOIN source_events se ON se.event_id=el.source_ref AND se.source_revision=el.source_revision
                        WHERE el.object_kind='episode' AND el.object_ref=e.episode_id
                          AND el.object_revision=v.revision {ep_fence}),
                       v.recorded_at
                   ) AS occ
            FROM episodes e
            {ep_rev_join}
            WHERE e.scope_id IN ({scope_marks})
              AND (e.project_id IS NULL OR e.project_id=?) AND (e.branch_id IS NULL OR e.branch_id=?)
              AND e.read_blocked=0 AND e.suppressed=0 AND v.resume_json IS NOT NULL
              AND v.recorded_at>=?
              AND NOT EXISTS(SELECT 1 FROM object_blocks b
                  WHERE b.object_kind='episode' AND b.object_ref=e.episode_id
                    AND (b.read_blocked=1 OR b.suppressed=1))
              AND NOT EXISTS(SELECT 1 FROM restored_absence_blocks a
                  WHERE a.object_kind='episode' AND a.object_ref=e.episode_id)
        ), ranked AS (
            SELECT episode_id, revision, state, occ, resume_len,
                   ROW_NUMBER() OVER (
                       PARTITION BY {bucket_case}
                       ORDER BY (state='completed') DESC, resume_len DESC, occ DESC, episode_id DESC
                   ) AS rn
            FROM ep_occ
            WHERE {occ_where}
        )
        SELECT r.episode_id, r.revision, r.state, r.occ, r.resume_len, v2.resume_json
        FROM ranked r
        JOIN episode_versions v2 ON v2.episode_id=r.episode_id AND v2.revision=r.revision
        WHERE r.rn<=?""",
        (
            *ep_prefix_params,
            *scopes,
            trusted.project_id,
            trusted.branch_id,
            start_iso,
            *bucket_params,
            *occ_where_params,
            row_cap,
        ),
    ).fetchall()
    return _rank_layer_rows(
        rows,
        buckets,
        affinity,
        per_bucket=_EPISODE_PER_BUCKET,
        parse_row=lambda r: (
            str(r[3] or ""),
            str(r[5] or ""),
            (1 if r[2] == "completed" else 0, int(r[4] or 0), str(r[3] or "")),
            CandidateRef("episode", str(r[0]), int(r[1]), "overview", rank=1),
        ),
    )


def _query_claims(
    tx,
    context: SearchContext,
    buckets: list[tuple[str, str, str]],
    affinity: _AffinitySpec,
) -> dict[str, list[CandidateRef]]:
    """Query high-salience claims in one pass, bucketed by real evidence occurred_at (handles delayed consolidation)."""
    conn = tx._check()
    trusted = context.trusted_context
    scopes, scope_marks, start_iso, bucket_case, bucket_params, occ_where, occ_where_params, row_cap = (
        _layer_bucket_params(context, buckets, affinity, _CLAIM_PER_BUCKET)
    )
    summary_marks = _marks(CONVERSATION_SUMMARY_REASONS)
    instant_dt = _upper_bound(context)
    now_iso = _iso_sql_bound(instant_dt)
    now_upper = _iso_sql_upper(instant_dt)
    recorded_fence = "AND va.recorded_from<?" if context.as_of is not None else ""
    not_retracted = (
        ""
        if context.as_of is not None
        else "AND NOT EXISTS(SELECT 1 FROM claim_versions ch "
        "WHERE ch.claim_id=c.claim_id AND ch.revision=c.current_revision "
        "AND ch.state='retracted' AND (ch.valid_from IS NULL OR ch.valid_from<?))"
    )
    aff_ids = _affinity_term_ids(conn, affinity)
    aff_table = "claim_version_postings" if context.as_of is not None else "claim_lexical_postings"
    id_csv = ",".join(map(str, aff_ids))
    aff_expr = (
        f"(SELECT COUNT(*) FROM {aff_table} p WHERE p.claim_id=c.claim_id AND p.term_id IN ({id_csv}))"
        if aff_ids
        else "0"
    )
    query_params: list[object] = [now_upper, now_iso]
    if context.as_of is not None:
        query_params.append(now_upper)
    query_params.extend((*scopes, trusted.project_id, trusted.branch_id))
    if context.as_of is None:
        query_params.append(now_iso)
    query_params.extend((*CONVERSATION_SUMMARY_REASONS, start_iso, *bucket_params, *occ_where_params, row_cap))
    rows = conn.execute(
        f"""WITH cl_occ AS MATERIALIZED (
            SELECT c.claim_id, v.revision, c.pinned, c.importance, c.kind, c.subject, c.predicate,
                   {aff_expr} AS aff_hits,
                   COALESCE(
                       (SELECT MAX(se.occurred_at) FROM evidence_links el
                        JOIN source_events se ON se.event_id=el.source_ref AND se.source_revision=el.source_revision
                        WHERE el.object_kind='claim' AND el.object_ref=c.claim_id AND el.object_revision=v.revision),
                       v.recorded_from
                   ) AS occ
            FROM claims c
            JOIN claim_versions v ON v.claim_id=c.claim_id AND v.revision=(
                SELECT MAX(va.revision) FROM claim_versions va
                WHERE va.claim_id=c.claim_id AND va.state IN ('active','disputed')
                  AND (va.valid_from IS NULL OR va.valid_from<?)
                  AND (va.valid_to IS NULL OR va.valid_to>=?)
                  {recorded_fence}
            )
            WHERE c.scope_id IN ({scope_marks})
              AND (c.project_id IS NULL OR c.project_id=?) AND (c.branch_id IS NULL OR c.branch_id=?)
              AND c.read_blocked=0 AND c.suppressed=0
              {not_retracted}
              AND c.kind IN ('decision','preference','constraint','fact','procedure','observation')
              AND v.qualification_reason NOT IN ({summary_marks})
              AND v.recorded_from>=?
              AND NOT EXISTS(SELECT 1 FROM object_blocks b
                  WHERE b.object_kind='claim' AND b.object_ref=c.claim_id
                    AND (b.read_blocked=1 OR b.suppressed=1))
              AND NOT EXISTS(SELECT 1 FROM restored_absence_blocks a
                  WHERE a.object_kind='claim' AND a.object_ref=c.claim_id)
        ), ranked AS (
            SELECT claim_id, revision, pinned, importance, kind, subject, predicate, occ,
                   ROW_NUMBER() OVER (
                       PARTITION BY {bucket_case}
                       ORDER BY aff_hits DESC, pinned DESC, importance DESC,
                                (kind IN ('decision','constraint','preference','observation')) DESC,
                                occ DESC, claim_id DESC
                   ) AS rn
            FROM cl_occ
            WHERE {occ_where}
        )
        SELECT r.claim_id, r.revision, r.pinned, r.importance, r.kind, r.occ,
               (r.subject || ' ' || r.predicate || ' ' ||
                coalesce(json_extract(v2.payload_json, '$.value_text'), '')) AS text_view
        FROM ranked r
        JOIN claim_versions v2 ON v2.claim_id=r.claim_id AND v2.revision=r.revision
        WHERE r.rn<=?""",
        tuple(query_params),
    ).fetchall()
    return _rank_layer_rows(
        rows,
        buckets,
        affinity,
        per_bucket=_CLAIM_PER_BUCKET,
        parse_row=lambda r: (
            str(r[5] or ""),
            str(r[6] or ""),
            (
                int(bool(r[2])),
                int(r[3] or 0),
                1 if r[4] in {"decision", "constraint", "preference", "observation"} else 0,
                str(r[5] or ""),
            ),
            CandidateRef("claim", str(r[0]), int(r[1]), "overview", rank=1),
        ),
    )


def _query_fallback_events(
    tx,
    context: SearchContext,
    buckets: list[tuple[str, str, str]],
) -> dict[str, list[CandidateRef]]:
    """Minimal bounded stratified human-direct fallback used only when a store has no consolidated derived layers."""
    conn = tx._check()
    trusted = context.trusted_context
    scopes = tuple(sorted(trusted.allowed_scope_ids))
    scope_marks = _marks(scopes)
    result: dict[str, list[CandidateRef]] = {}
    as_of_upper = _iso_sql_upper(_upper_bound(context)) if context.as_of is not None else None
    newer_clause = (
        f"{_NEWER_SOURCE} AND (newer.occurred_at IS NULL OR newer.occurred_at<?)"
        if as_of_upper is not None
        else _NEWER_SOURCE
    )
    newer_params = (as_of_upper,) if as_of_upper is not None else ()
    for label, b_start, b_end in buckets:
        rows = conn.execute(
            f"""SELECT event_id, source_revision FROM (
                SELECT e.event_id, e.source_revision, e.occurred_at, length(e.content) AS body_len
                FROM source_events e
                WHERE e.scope_id IN ({scope_marks})
                  AND e.occurred_at>=? AND e.occurred_at<?
                  AND e.role='user'
                  AND (e.origin='human_direct' OR (e.origin='imported'
                       AND e.import_provenance_sha256 IS NOT NULL
                       AND e.source_original_origin='human_direct'))
                  AND e.read_blocked=0 AND e.suppressed=0
                  AND (e.project_id IS NULL OR e.project_id=?) AND (e.branch_id IS NULL OR e.branch_id=?)
                  AND length(e.content)>=16
                  AND NOT EXISTS ({newer_clause})
                  AND NOT EXISTS(SELECT 1 FROM object_blocks b
                      WHERE b.object_kind='event' AND b.object_ref=e.event_id
                        AND (b.read_blocked=1 OR b.suppressed=1))
                  AND NOT EXISTS(SELECT 1 FROM restored_absence_blocks a
                      WHERE a.object_kind='event' AND a.object_ref=e.event_id)
                ORDER BY e.occurred_at DESC
                LIMIT ?
            ) ORDER BY body_len DESC, occurred_at DESC LIMIT ?""",
            (
                *scopes,
                b_start,
                b_end,
                trusted.project_id,
                trusted.branch_id,
                *newer_params,
                _FALLBACK_EVENT_INNER_LIMIT,
                _FALLBACK_EVENT_PER_BUCKET,
            ),
        ).fetchall()
        if rows:
            result[label] = [
                CandidateRef("event", str(row[0]), int(row[1]), "overview", rank=idx) for idx, row in enumerate(rows, 1)
            ]
    return result


def _run_layer_query(
    loader: Callable[[], dict[str, list[CandidateRef]]], gaps: list[str]
) -> dict[str, list[CandidateRef]]:
    """Run one overview SQL layer while retaining already-collected layers if SQLite interrupts on deadline."""
    try:
        return loader()
    except sqlite3.OperationalError as exc:
        if not candidate_sql_interrupted(exc):
            raise
        if "deadline_exceeded_collect" not in gaps:
            gaps.append("deadline_exceeded_collect")
        return {}


def _interleave_bucket_layers(
    summaries: list[CandidateRef], episodes: list[CandidateRef], claims: list[CandidateRef]
) -> list[CandidateRef]:
    """Rotate across available derived layers within a single time bucket."""
    queues = [list(layer) for layer in (summaries, episodes, claims) if layer]
    ordered: list[CandidateRef] = []
    seen: set[tuple[str, str, int]] = set()
    while queues:
        next_queues = []
        for queue in queues:
            cand = queue.pop(0)
            if cand.key not in seen:
                seen.add(cand.key)
                ordered.append(cand)
            if queue:
                next_queues.append(queue)
        queues = next_queues
    return ordered


def _filter_held(tx, bucket_map: dict[str, list[CandidateRef]]) -> dict[str, list[CandidateRef]]:
    """Remove any source-safety held claims/episodes/events in one batched check per kind."""
    by_kind: dict[str, set[str]] = {}
    for items in bucket_map.values():
        for cand in items:
            by_kind.setdefault(cand.kind, set()).add(cand.ref)
    blocked: set[tuple[str, str]] = set()
    for kind, refs in by_kind.items():
        if kind in {"claim", "episode", "event"}:
            for ref in blocked_refs(tx, kind, tuple(refs)):
                blocked.add((kind, ref))
    if not blocked:
        return bucket_map
    return {
        label: [cand for cand in items if (cand.kind, cand.ref) not in blocked] for label, items in bucket_map.items()
    }


def _is_bare_episode_state(obj: RetrievedObject) -> bool:
    if obj.kind != "episode":
        return False
    try:
        parsed = json.loads(obj.content)
    except ValueError:
        return False
    return isinstance(parsed, dict) and set(parsed) <= {"state"}


def _next_bucket_hit(
    tx,
    context: SearchContext,
    storage_reader,
    items: list[CandidateRef],
    pos: int,
    state: tuple[
        set[tuple[str, str, int]], set[str], Any, list[str], Callable[[CandidateRef], RetrievedObject | None] | None
    ],
) -> tuple[tuple[CandidateRef, RetrievedObject] | None, int, bool]:
    """Advance one bucket's cursor to its next deliverable hydrated object, returning (pair, next_pos, expired)."""
    seen_keys, excluded, clock, gaps, admit = state
    while pos < len(items):
        cand = items[pos]
        pos += 1
        if cand.key in seen_keys or (cand.kind == "event" and f"{cand.ref}@{cand.revision}" in excluded):
            continue
        seen_keys.add(cand.key)
        if context.deadline - clock.monotonic() <= 0:
            if "deadline_exceeded_hydrate" not in gaps:
                gaps.append("deadline_exceeded_hydrate")
            return None, pos, True
        try:
            obj = admit(cand) if admit is not None else storage_reader.hydrate(tx, cand, context)
        except sqlite3.OperationalError as exc:
            if not candidate_sql_interrupted(exc):
                raise
            if "deadline_exceeded_hydrate" not in gaps:
                gaps.append("deadline_exceeded_hydrate")
            return None, pos, True
        if obj is None or _is_bare_episode_state(obj):
            continue
        return (cand, obj), pos, False
    return None, pos, False


def overview_item_budget_tokens(obj: RetrievedObject) -> int:
    """Estimate serialized packet tokens including applicability, evidence refs, and JSON envelope overhead."""
    return estimate_tokens(obj.content) + estimate_tokens(obj.applicability) + len(obj.evidence_refs) * 28 + 180


def _pick_first_pass_hit(
    tx,
    context: SearchContext,
    storage_reader,
    items: list[CandidateRef],
    pos: int,
    *,
    state,
    fair_tokens: int | None,
    deferred: list[tuple[CandidateRef, RetrievedObject]],
) -> tuple[tuple[CandidateRef, RetrievedObject] | None, int, bool]:
    """Select one bucket's lead milestone, deferring oversized summaries so every active month fits the budget."""
    probes = 0
    while True:
        hit, pos, expired = _next_bucket_hit(tx, context, storage_reader, items, pos, state)
        if expired:
            return (deferred.pop(0) if deferred else None), pos, True
        if hit is None:
            return (deferred.pop(0) if deferred else None), pos, False
        if fair_tokens is None or overview_item_budget_tokens(hit[1]) <= fair_tokens:
            return hit, pos, False
        deferred.append(hit)
        probes += 1
        if probes >= 8:
            return deferred.pop(0), pos, False


def _hydrate_stratified(
    tx,
    context: SearchContext,
    storage_reader,
    bucket_plan: tuple[dict[str, list[CandidateRef]], list[str], int],
    *,
    clock,
    gaps: list[str],
    options: OverviewOptions,
) -> list[tuple[CandidateRef, RetrievedObject]]:
    """Round-robin across buckets so every active period gets a fair-share milestone before large summaries repeat."""
    per_bucket, spread_labels, target_hydrated = bucket_plan
    excluded = set(context.current_source_refs)
    prefetch = getattr(storage_reader, "prefetch", None)
    if callable(prefetch) and context.deadline - clock.monotonic() > 0:
        per_slice = max(8, (target_hydrated // max(1, len(spread_labels))) + 2)
        initial_slice = [
            cand
            for label in spread_labels
            for cand in per_bucket[label][:per_slice]
            if cand.kind != "event" or f"{cand.ref}@{cand.revision}" not in excluded
        ]
        if initial_slice:
            try:
                prefetch(tx, tuple(initial_slice), context)
            except sqlite3.OperationalError as exc:
                if not candidate_sql_interrupted(exc):
                    raise
                if "deadline_exceeded_hydrate" not in gaps:
                    gaps.append("deadline_exceeded_hydrate")
                return []

    hydrated: list[tuple[CandidateRef, RetrievedObject]] = []
    bucket_pos = dict.fromkeys(spread_labels, 0)
    deferred: dict[str, list[tuple[CandidateRef, RetrievedObject]]] = {label: [] for label in spread_labels}
    seen_keys: set[tuple[str, str, int]] = set()
    state = (seen_keys, excluded, clock, gaps, options.admit)
    slots = min(options.limit, len(spread_labels))
    budget_ceil = max(128, context.limits.budget_tokens - 160)
    fair_tokens = (
        max(1, min(budget_ceil, max(360, (context.limits.budget_tokens - 256) // slots))) if slots >= 2 else None
    )
    rank = 0
    round_idx = 0
    progressed = True
    while progressed and len(hydrated) < target_hydrated:
        progressed = False
        for label in spread_labels:
            if len(hydrated) >= target_hydrated:
                break
            if round_idx == 0:
                hit, bucket_pos[label], expired = _pick_first_pass_hit(
                    tx,
                    context,
                    storage_reader,
                    per_bucket[label],
                    bucket_pos[label],
                    state=state,
                    fair_tokens=fair_tokens,
                    deferred=deferred[label],
                )
            elif deferred[label]:
                hit, expired = deferred[label].pop(0), False
            else:
                hit, bucket_pos[label], expired = _next_bucket_hit(
                    tx, context, storage_reader, per_bucket[label], bucket_pos[label], state
                )
            if hit is not None:
                cand, obj = hit
                rank += 1
                scored = CandidateRef(
                    cand.kind,
                    cand.ref,
                    cand.revision,
                    "overview",
                    rank=rank,
                    fusion_score=options.base_score * (0.995 ** (rank - 1)),
                )
                hydrated.append((scored, obj))
                progressed = True
            if expired:
                return hydrated
        round_idx += 1
    return hydrated


def _merge_discrete_windows(
    windows: tuple[tuple[datetime, datetime], ...],
) -> list[tuple[datetime, datetime]]:
    """Sort and merge overlapping or adjacent discrete windows without bridging gaps."""
    merged: list[tuple[datetime, datetime]] = []
    for start_dt, end_dt in sorted(windows):
        if start_dt >= end_dt:
            continue
        if merged and start_dt <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end_dt))
        else:
            merged.append((start_dt, end_dt))
    return merged


def _discrete_window_buckets(
    windows: tuple[tuple[datetime, datetime], ...], *, zone: tzinfo | None
) -> list[tuple[str, str, str]]:
    """Build strictly in-window calendar buckets for multiple discrete windows without leaking gap periods."""
    merged = _merge_discrete_windows(windows)
    if not merged:
        return []
    per_window: list[list[tuple[str, str, str]]] = []
    for w_start, w_end in merged:
        w_start_iso, w_end_iso = _iso_sql_bound(w_start), _iso_sql_bound(w_end)
        clamped: list[tuple[str, str, str]] = []
        for label, b_start, b_end in _calendar_buckets(w_start, w_end, zone=zone):
            c_start, c_end = max(b_start, w_start_iso), min(b_end, w_end_iso)
            if c_start < c_end:
                clamped.append((label, c_start, c_end))
        if clamped:
            per_window.append(clamped)
    while sum(len(group) for group in per_window) > _MAX_BUCKETS:
        widest_idx = max(range(len(per_window)), key=lambda idx: len(per_window[idx]))
        group = per_window[widest_idx]
        if len(group) <= 1:
            per_window = per_window[:_MAX_BUCKETS]
            break
        merged_group: list[tuple[str, str, str]] = []
        for idx in range(0, len(group), 2):
            if idx + 1 < len(group):
                first, second = group[idx], group[idx + 1]
                merged_group.append((f"{first[0]}..{second[0]}", first[1], second[2]))
            else:
                merged_group.append(group[idx])
        per_window[widest_idx] = merged_group
    flattened = [bucket for group in per_window for bucket in group]
    return [(f"b{idx:02d}", b_start, b_end) for idx, (_label, b_start, b_end) in enumerate(flattened)]


def _resolve_overview_buckets(context: SearchContext, limit: int) -> list[tuple[str, str, str]]:
    """Compute filtered calendar buckets for explicit (possibly discrete) or broad overview windows."""
    if limit <= 0:
        return []
    explicit, discrete_windows = _resolved_query_windows(context)
    if explicit:
        windows = list(discrete_windows)
        if not windows:
            return []
        if len(windows) > 1:
            return _discrete_window_buckets(tuple(windows), zone=context.zone)
        start_dt, end_dt = windows[0]
        return _calendar_buckets(start_dt, end_dt, zone=context.zone)
    window = overview_window(context)
    if window is None:
        return []
    return _calendar_buckets(window[0], window[1], zone=context.zone)


def collect_overview(
    tx,
    context: SearchContext,
    storage_reader,
    *,
    clock,
    gaps: list[str],
    options: OverviewOptions,
) -> tuple[list[tuple[CandidateRef, RetrievedObject]], int]:
    """Collect, stratify, and hydrate time-balanced macro overview candidates."""
    buckets = _resolve_overview_buckets(context, options.limit)
    if not buckets:
        return [], 0
    qt = context.time or query_time(
        context.query, now=_effective_now_iso(context), zone=context.zone, include_broad=True
    )
    rest_query = qt.rest if qt is not None and qt.rest.strip() else context.query
    affinity = _build_affinity_spec(
        tx,
        rest_query,
        require_affinity=options.require_affinity,
        entity_fence=getattr(context, "entity_fence", ()),
    )
    if affinity.strict and affinity.required_names == (frozenset(),):
        if "deadline_exceeded_collect" not in gaps:
            gaps.append("deadline_exceeded_collect")
        return [], 0

    def _expired() -> bool:
        return clock.monotonic() >= context.deadline or "deadline_exceeded_collect" in gaps

    summaries = {} if _expired() else _run_layer_query(lambda: _query_summaries(tx, context, buckets, affinity), gaps)
    episodes = {} if _expired() else _run_layer_query(lambda: _query_episodes(tx, context, buckets, affinity), gaps)
    claims = {} if _expired() else _run_layer_query(lambda: _query_claims(tx, context, buckets, affinity), gaps)

    per_bucket: dict[str, list[CandidateRef]] = {}
    for label, _b_start, _b_end in buckets:
        mixed = _interleave_bucket_layers(summaries.get(label, []), episodes.get(label, []), claims.get(label, []))
        if mixed:
            per_bucket[label] = mixed
    per_bucket = {label: items for label, items in _filter_held(tx, per_bucket).items() if items}
    used_fallback = False
    if not per_bucket and not options.require_affinity and not _expired():
        used_fallback = True
        per_bucket = _run_layer_query(lambda: _query_fallback_events(tx, context, buckets), gaps)
        per_bucket = {label: items for label, items in _filter_held(tx, per_bucket).items() if items}
    if not per_bucket:
        return [], 0

    target_hydrated = min(max(options.limit * 2, 16), 48)

    def _hydrate_buckets(
        bucket_map: dict[str, list[CandidateRef]],
    ) -> tuple[list[tuple[CandidateRef, RetrievedObject]], int]:
        active_labels = [label for label, _, _ in buckets if label in bucket_map]
        spread_labels = _coarse_to_fine(active_labels)
        seeds = sum(len(items) for items in bucket_map.values())
        return (
            _hydrate_stratified(
                tx,
                context,
                storage_reader,
                (bucket_map, spread_labels, target_hydrated),
                clock=clock,
                gaps=gaps,
                options=options,
            ),
            seeds,
        )

    hydrated, seed_count = _hydrate_buckets(per_bucket)
    if not hydrated and not used_fallback and not options.require_affinity and not _expired():
        fallback_map = _run_layer_query(lambda: _query_fallback_events(tx, context, buckets), gaps)
        fallback_map = {label: items for label, items in _filter_held(tx, fallback_map).items() if items}
        if fallback_map:
            hydrated, seed_count = _hydrate_buckets(fallback_map)
    return hydrated, seed_count


def _month_label(stamp: str, zone: tzinfo | None) -> str | None:
    if len(stamp) < 7 or stamp[4:5] != "-":
        return None
    if zone is not None:
        try:
            dt = _parse_utc(stamp)
            return dt.astimezone(zone).strftime("%Y-%m")
        except (ValueError, TypeError, OverflowError):
            pass
    return stamp[:7]


def covered_months(
    pairs: list[tuple[CandidateRef, RetrievedObject]],
    *,
    window: tuple[datetime, datetime] | None = None,
    zone: tzinfo | None = None,
) -> set[str]:
    """Distinct YYYY-MM months represented in hydrated items' occurred_at metadata within ``window``."""
    start_iso = _iso_sql_bound(window[0]) if window is not None else None
    end_iso = _iso_sql_bound(window[1]) if window is not None else None
    months: set[str] = set()
    for _cand, obj in pairs:
        stamp = dict(obj.metadata).get("occurred_at")
        if not isinstance(stamp, str) or len(stamp) < 7 or stamp[4:5] != "-":
            continue
        if start_iso is not None and end_iso is not None:
            try:
                canon = canonical_time(stamp)
            except ContractError:
                continue
            if canon is None or not (start_iso <= canon[:19] < end_iso):
                continue
        label = _month_label(stamp, zone)
        if label is not None:
            months.add(label)
    return months


__all__ = [
    "OverviewOptions",
    "broad_horizon_min_months",
    "collect_overview",
    "covered_months",
    "is_broad_horizon_query",
    "overview_item_budget_tokens",
    "overview_window",
]
