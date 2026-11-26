"""Pure-Python helpers shared by the sync and async stores.

Nothing in this module talks to Redis. `UpstashStore` and `AsyncUpstashStore`
build commands and parse responses using these functions so the key schema,
encoding, and matching semantics can't drift between the two implementations.
See DESIGN.md for the schema this implements.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, TypedDict
from urllib.parse import quote, unquote

from langgraph.store.base import (
    Item,
    ListNamespacesOp,
    MatchCondition,
    Op,
    PutOp,
    SearchItem,
    SearchOp,
    get_text_at_path,
)

ITEM_PREFIX = "store:item:"
ITEM_INDEX_KEY = "store:item_index"
NAMESPACES_KEY = "store:namespaces"

# Redis Search index used for semantic `search(query=...)`. See DESIGN.md.
DEFAULT_SEARCH_INDEX_NAME = "langgraph_store"
SEARCH_TEXT_FIELD = "search_text"
SEARCH_NS_FIELD = "ns_prefixes"
# `SEARCH.QUERY` accepts LIMIT 1..1000.
MAX_SEARCH_LIMIT = 1000
# With a `filter`, more semantic matches are fetched than requested, since
# the filter is applied client-side after the `$ann` query.
FILTER_OVERFETCH = 10


class UpstashIndexConfig(TypedDict, total=False):
    """Enables semantic `search(query=...)` through Upstash Redis Search.

    Unlike LangGraph's `IndexConfig`, there is no `embed` or `dims`: Redis
    Search creates the embeddings server-side from the indexed text. Call the
    store's `setup()` once to create the index; `search(query=...)` raises
    until it exists.
    """

    fields: list[str] | None
    """JSON paths in each item's value to index. Defaults to `["$"]`, the whole value.

    The texts at all listed paths are embedded together as one document per
    item, unlike LangGraph's `IndexConfig`, which embeds each path separately.
    """

    name: str
    """Name of the Redis Search index. Defaults to `"langgraph_store"`."""


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def ns_to_text(namespace: tuple[str, ...]) -> str:
    return ".".join(namespace)


def text_to_ns(text: str) -> tuple[str, ...]:
    return tuple(text.split("."))


def item_redis_key(namespace: tuple[str, ...], key: str) -> str:
    return f"{ITEM_PREFIX}{ns_to_text(namespace)}:{quote(key, safe='')}"


def parse_item_redis_key(redis_key: str) -> tuple[str, str]:
    """Inverse of `item_redis_key`: (namespace_text, key).

    Safe because the key portion is percent-encoded before being appended,
    so it never contains a raw ':' -- the *last* ':' in the string is always
    the true namespace/key boundary, even if a namespace label itself
    contains ':' (only '.' is forbidden in labels, see DESIGN.md).
    """
    rest = redis_key[len(ITEM_PREFIX) :]
    ns_text, key_enc = rest.rsplit(":", 1)
    return ns_text, unquote(key_enc)


def dumps_item(
    namespace: tuple[str, ...],
    key: str,
    value: dict[str, Any],
    created_at: datetime,
    updated_at: datetime,
    ttl_seconds: float | None,
    search_text: list[str] | None = None,
) -> str:
    envelope: dict[str, Any] = {
        "namespace": list(namespace),
        "key": key,
        "value": value,
        "created_at": created_at.isoformat(),
        "updated_at": updated_at.isoformat(),
        "ttl_seconds": ttl_seconds,
    }
    if search_text:
        # Only read by the Redis Search index, never by `item_from_envelope`.
        envelope[SEARCH_TEXT_FIELD] = search_text
        envelope[SEARCH_NS_FIELD] = ns_prefixes(namespace)
    return json.dumps(envelope)


def ns_prefixes(namespace: tuple[str, ...]) -> list[str]:
    """Every prefix of `namespace` as text, e.g. ["docs", "docs.u1"].

    Stored as a multi-value KEYWORD field so a single `$eq` filter restricts
    a semantic search to a namespace prefix.
    """
    return [ns_to_text(namespace[: i + 1]) for i in range(len(namespace))]


def search_index_schema() -> dict[str, str]:
    return {SEARCH_TEXT_FIELD: "HYBRID", SEARCH_NS_FIELD: "KEYWORD"}


def search_text_for_put(op: PutOp, index_config: UpstashIndexConfig | None) -> list[str] | None:
    """Texts to index for semantic search, or None if this item isn't indexed."""
    if index_config is None or op.value is None or op.index is False:
        return None
    paths = op.index if op.index is not None else (index_config.get("fields") or ["$"])
    texts: list[str] = []
    for path in paths:
        texts.extend(t for t in get_text_at_path(op.value, path) if t)
    return texts or None


def semantic_query_args(op: SearchOp) -> tuple[dict[str, Any], int]:
    """`SEARCH.QUERY` filter and limit for a SearchOp with a `query`."""
    ann: dict[str, Any] = {"field": SEARCH_TEXT_FIELD, "query": op.query}
    if op.namespace_prefix:
        ann["filter"] = {SEARCH_NS_FIELD: {"$eq": ns_to_text(op.namespace_prefix)}}
    wanted = op.offset + op.limit
    if op.filter:
        wanted *= FILTER_OVERFETCH
    return {"$ann": ann}, max(1, min(MAX_SEARCH_LIMIT, wanted))


def resolve_semantic_search_items(
    scores: list[float], raws: list[str | None], op: SearchOp
) -> list[SearchItem]:
    """Build results in the similarity order returned by Redis Search."""
    items: list[SearchItem] = []
    for score, raw in zip(scores, raws, strict=True):
        if raw is None:
            continue  # deleted or expired since it was indexed
        env = json.loads(raw)
        if not matches_filter(env["value"], op.filter):
            continue
        items.append(search_item_from_envelope(env, score))
    return items[op.offset : op.offset + op.limit]


def search_item_from_envelope(env: dict[str, Any], score: float | None) -> SearchItem:
    return SearchItem(
        namespace=tuple(env["namespace"]),
        key=env["key"],
        value=env["value"],
        created_at=env["created_at"],
        updated_at=env["updated_at"],
        score=score,
    )


def missing_search_index_error(name: str) -> RuntimeError:
    return RuntimeError(
        f"Redis Search index {name!r} does not exist. Call `store.setup()` once "
        "before using `search(query=...)` on a store with an `index` config."
    )


def item_from_envelope(raw: str) -> Item:
    env = json.loads(raw)
    return Item(
        namespace=tuple(env["namespace"]),
        key=env["key"],
        value=env["value"],
        created_at=env["created_at"],
        updated_at=env["updated_at"],
    )


def envelope_ttl_seconds(raw: str) -> float | None:
    return json.loads(raw).get("ttl_seconds")


def lex_bounds(prefix: str) -> tuple[str, str]:
    """ZRANGEBYLEX bounds matching `prefix` and everything under it.

    This is a pre-filter, not the final answer -- it can also match a
    sibling like "documents2" when prefix is "documents". Callers must
    still apply an exact check (tuple-prefix compare, or the ':'-boundary
    parse in `parse_item_redis_key`) to the results.
    """
    return f"[{prefix}", f"[{prefix}\xff"


def narrowing_ns_prefix(match_conditions: tuple[MatchCondition, ...] | None) -> str | None:
    """First literal (pre-wildcard) prefix segment usable to narrow a scan.

    Only narrows the Redis-side ZRANGEBYLEX call for performance; the
    correctness of the final match still comes from `matches_condition`.
    Returns None if no condition can narrow the scan (suffix-only, or a
    prefix condition whose first path segment is already a wildcard) --
    callers should fall back to a full "-"/"+"  range in that case.
    """
    for condition in match_conditions or ():
        if condition.match_type != "prefix":
            continue
        literal: list[str] = []
        for segment in condition.path:
            if segment == "*":
                break
            literal.append(segment)
        if literal:
            return ".".join(literal)
    return None


def segments_match(namespace: tuple[str, ...], pattern: tuple[str, ...], *, from_end: bool) -> bool:
    if len(namespace) < len(pattern):
        return False
    window = namespace[len(namespace) - len(pattern) :] if from_end else namespace[: len(pattern)]
    return all(p == "*" or p == n for p, n in zip(pattern, window, strict=True))


def matches_condition(namespace: tuple[str, ...], condition: MatchCondition) -> bool:
    return segments_match(namespace, condition.path, from_end=condition.match_type == "suffix")


def matches_all_conditions(
    namespace: tuple[str, ...], match_conditions: tuple[MatchCondition, ...] | None
) -> bool:
    return all(matches_condition(namespace, c) for c in (match_conditions or ()))


_FILTER_OPS = {
    "$eq": lambda actual, expected: actual == expected,
    "$ne": lambda actual, expected: actual != expected,
    "$gt": lambda actual, expected: actual > expected,
    "$gte": lambda actual, expected: actual >= expected,
    "$lt": lambda actual, expected: actual < expected,
    "$lte": lambda actual, expected: actual <= expected,
}


def matches_filter(value: dict[str, Any], filter: dict[str, Any] | None) -> bool:
    """One operator per field, per the `SearchOp.filter` docstring examples."""
    if not filter:
        return True
    for field, expected in filter.items():
        actual = value.get(field)
        if isinstance(expected, dict) and len(expected) == 1 and next(iter(expected)) in _FILTER_OPS:
            ((op, operand),) = expected.items()
            try:
                if not _FILTER_OPS[op](actual, operand):
                    return False
            except TypeError:
                # e.g. comparing None or mismatched types with $gt/$lt
                return False
        elif actual != expected:
            return False
    return True


def group_ops(ops: list[Op]) -> tuple[dict[type, list[tuple[int, Op]]], int]:
    grouped: dict[type, list[tuple[int, Op]]] = defaultdict(list)
    n = 0
    for idx, op in enumerate(ops):
        grouped[type(op)].append((idx, op))
        n += 1
    return grouped, n


def resolve_list_namespaces(
    candidate_texts: list[str], op: ListNamespacesOp
) -> list[tuple[str, ...]]:
    seen: set[tuple[str, ...]] = set()
    ordered: list[tuple[str, ...]] = []
    for text in candidate_texts:
        namespace = text_to_ns(text)
        if not matches_all_conditions(namespace, op.match_conditions):
            continue
        if op.max_depth is not None:
            namespace = namespace[: op.max_depth]
        if namespace not in seen:
            seen.add(namespace)
            ordered.append(namespace)
    ordered.sort()
    return ordered[op.offset : op.offset + op.limit]


def resolve_search_items(raws: list[str | None], op: SearchOp) -> list[SearchItem]:
    prefix = tuple(op.namespace_prefix)
    plen = len(prefix)
    candidates: list[dict[str, Any]] = []
    for raw in raws:
        if raw is None:
            continue
        env = json.loads(raw)
        namespace = tuple(env["namespace"])
        if plen and namespace[:plen] != prefix:
            continue
        if not matches_filter(env["value"], op.filter):
            continue
        candidates.append(env)
    candidates.sort(key=lambda e: (e["created_at"], e["namespace"], e["key"]))
    page = candidates[op.offset : op.offset + op.limit]
    return [search_item_from_envelope(e, None) for e in page]
