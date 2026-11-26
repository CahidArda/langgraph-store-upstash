"""Sync `BaseStore` implementation backed by Upstash Redis (REST client).

See DESIGN.md for the key schema and the rationale behind the batch()
dispatcher's multi-phase pipeline execution.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from typing import Any, cast

from langgraph.store.base import (
    BaseStore,
    GetOp,
    ListNamespacesOp,
    Op,
    PutOp,
    Result,
    SearchOp,
)
from upstash_redis import Redis

from langgraph_store_upstash._shared import (
    DEFAULT_SEARCH_INDEX_NAME,
    ITEM_INDEX_KEY,
    ITEM_PREFIX,
    NAMESPACES_KEY,
    UpstashIndexConfig,
    dumps_item,
    envelope_ttl_seconds,
    group_ops,
    item_from_envelope,
    item_redis_key,
    lex_bounds,
    missing_search_index_error,
    narrowing_ns_prefix,
    ns_to_text,
    parse_item_redis_key,
    resolve_list_namespaces,
    resolve_search_items,
    resolve_semantic_search_items,
    search_index_schema,
    search_text_for_put,
    semantic_query_args,
    text_to_ns,
    utcnow,
)

__version__ = "0.1.0"

__all__ = ["UpstashStore", "UpstashIndexConfig"]


class UpstashStore(BaseStore):
    """`BaseStore` backed by Upstash Redis's blocking REST client.

    Only `batch()` is implemented directly; `get`/`put`/`delete`/`search`/
    `list_namespaces` all come from `BaseStore` and reduce to `batch()`
    calls with a single op.
    """

    supports_ttl = True

    def __init__(
        self,
        client: Redis | None = None,
        *,
        url: str | None = None,
        token: str | None = None,
        index: UpstashIndexConfig | None = None,
    ) -> None:
        if client is not None:
            self._redis = client
        elif url is not None and token is not None:
            self._redis = Redis(url=url, token=token)
        else:
            raise ValueError("Provide either `client`, or both `url` and `token`.")
        self.index_config = index
        self._search_index_name = (index or {}).get("name") or DEFAULT_SEARCH_INDEX_NAME

    @classmethod
    def from_env(cls, *, index: UpstashIndexConfig | None = None) -> UpstashStore:
        return cls(client=Redis.from_env(), index=index)

    def setup(self) -> None:
        """Create the Redis Search index used by `search(query=...)`.

        Required before `search(query=...)` when the store has an `index`
        config; until then it raises. Run once, e.g. from a deploy script.
        Safe to re-run: an identical existing index is kept. A no-op when the
        store has no `index` config.
        """
        if self.index_config is None:
            return
        self._redis.search.create_index(
            name=self._search_index_name,
            data_type="STRING",
            prefixes=ITEM_PREFIX,
            schema=search_index_schema(),
            exists_ok=True,
        )

    def batch(self, ops: Iterable[Op]) -> list[Result]:
        op_list = list(ops)
        grouped, num_ops = group_ops(op_list)
        results: list[Result] = [None] * num_ops

        get_ops = cast("list[tuple[int, GetOp]]", grouped.get(GetOp, []))
        put_ops = cast("list[tuple[int, PutOp]]", grouped.get(PutOp, []))
        search_ops = cast("list[tuple[int, SearchOp]]", grouped.get(SearchOp, []))
        list_ops = cast("list[tuple[int, ListNamespacesOp]]", grouped.get(ListNamespacesOp, []))

        # --- Phase A: one pipeline for GET, PUT/DELETE, and the candidate
        # resolution queries for SEARCH and LIST_NAMESPACES. Everything here
        # is either independent writes or reads that don't depend on any
        # other command's *result* -- only their relative order matters
        # (a delete's ZREM must be queued, but nothing needs to branch on
        # what it returns), so it all fits in one round trip.
        pipe = self._redis.pipeline()
        plan: list[tuple[str, Any]] = []

        if get_ops:
            pipe.mget(*(item_redis_key(op.namespace, op.key) for _, op in get_ops))
            plan.append(("get", None))

        deleted_namespaces: set[str] = set()
        for _, op in put_ops:
            item_key = item_redis_key(op.namespace, op.key)
            if op.value is None:
                pipe.delete(item_key)
                plan.append(("noop", None))
                pipe.zrem(ITEM_INDEX_KEY, item_key)
                plan.append(("noop", None))
                deleted_namespaces.add(ns_to_text(op.namespace))
            else:
                now = utcnow()
                ttl_seconds = op.ttl * 60 if op.ttl is not None else None
                envelope = dumps_item(
                    op.namespace,
                    op.key,
                    op.value,
                    now,
                    now,
                    ttl_seconds,
                    search_text_for_put(op, self.index_config),
                )
                if ttl_seconds is not None:
                    pipe.set(item_key, envelope, ex=int(ttl_seconds))
                else:
                    pipe.set(item_key, envelope)
                plan.append(("noop", None))
                pipe.zadd(ITEM_INDEX_KEY, {item_key: 0})
                plan.append(("noop", None))
                pipe.zadd(NAMESPACES_KEY, {ns_to_text(op.namespace): 0})
                plan.append(("noop", None))

        semantic_ops = [
            (idx, op) for idx, op in search_ops if op.query and self.index_config is not None
        ]
        semantic_idx = {idx for idx, _ in semantic_ops}
        for idx, op in search_ops:
            if idx in semantic_idx:
                continue  # resolved through Redis Search in Phase B
            if op.namespace_prefix:
                lo, hi = lex_bounds(f"{ITEM_PREFIX}{ns_to_text(op.namespace_prefix)}")
            else:
                lo, hi = "-", "+"
            pipe.zrange(ITEM_INDEX_KEY, lo, hi, sortby="BYLEX")
            plan.append(("search_candidates", idx))

        for idx, op in list_ops:
            narrow = narrowing_ns_prefix(op.match_conditions)
            lo, hi = lex_bounds(narrow) if narrow is not None else ("-", "+")
            pipe.zrange(NAMESPACES_KEY, lo, hi, sortby="BYLEX")
            plan.append(("list_candidates", idx))

        responses = pipe.exec() if plan else []

        search_candidate_keys: dict[int, list[str]] = {}
        ttl_refresh: list[tuple[str, int]] = []
        # store:namespaces can contain ghost entries: a native Redis TTL
        # expiring an item's string key never notifies our ZSET indices, so
        # a namespace whose only item expired that way lingers forever
        # unless something later verifies it against store:item_index. We
        # do that verification for every namespace list_namespaces() is
        # about to return (not proactively for the whole index -- see
        # DESIGN.md's namespace-cardinality tradeoff), in Phase C below.
        list_pages: dict[int, list[tuple[str, ...]]] = {}
        namespaces_to_verify: set[str] = set()
        for (kind, ref), response in zip(plan, responses, strict=True):
            if kind == "get":
                for (idx, op), raw in zip(get_ops, response, strict=True):
                    if raw is None:
                        results[idx] = None
                        continue
                    results[idx] = item_from_envelope(raw)
                    if op.refresh_ttl:
                        ttl_seconds = envelope_ttl_seconds(raw)
                        if ttl_seconds is not None:
                            ttl_refresh.append((item_redis_key(op.namespace, op.key), int(ttl_seconds)))
            elif kind == "search_candidates":
                search_candidate_keys[ref] = response
            elif kind == "list_candidates":
                op = next(o for i, o in list_ops if i == ref)
                page = resolve_list_namespaces(response, op)
                list_pages[ref] = page
                namespaces_to_verify.update(ns_to_text(ns) for ns in page)

        # --- Phase B: run semantic SEARCH ops against the Redis Search
        # index (keys and similarity scores only), then fetch every SEARCH
        # op's candidate items in one MGET.
        semantic_scores: dict[int, list[float]] = {}
        if semantic_ops:
            search_index = self._redis.search.index(self._search_index_name)
            for idx, op in semantic_ops:
                query_filter, limit = semantic_query_args(op)
                hits = search_index.query(filter=query_filter, limit=limit, select={}) or []
                # The client returns [] both for zero hits and for a missing
                # index; only the latter has no description.
                if not hits and search_index.describe() is None:
                    raise missing_search_index_error(self._search_index_name)
                search_candidate_keys[idx] = [hit.key for hit in hits]
                semantic_scores[idx] = [hit.score for hit in hits]

        if search_ops:
            all_keys: list[str] = []
            key_ranges: dict[int, tuple[int, int]] = {}
            for idx, _op in search_ops:
                keys = search_candidate_keys.get(idx, [])
                start = len(all_keys)
                all_keys.extend(keys)
                key_ranges[idx] = (start, len(all_keys))

            raws = self._redis.mget(*all_keys) if all_keys else []
            for idx, op in search_ops:
                start, end = key_ranges[idx]
                if idx in semantic_scores:
                    results[idx] = resolve_semantic_search_items(
                        semantic_scores[idx], raws[start:end], op
                    )
                else:
                    results[idx] = resolve_search_items(raws[start:end], op)

        # --- Phase C: refresh TTLs for GetOp hits that asked for it, and
        # fetch store:item_index's candidate item keys for every namespace
        # this batch's deletes touched *and* every namespace
        # list_namespaces() is about to return.
        touched = list(deleted_namespaces | namespaces_to_verify)
        now_empty: set[str] = set()
        namespace_has_live_descendant: set[str] = set()
        if ttl_refresh or touched:
            phase_c = self._redis.pipeline()
            for item_key, ttl_seconds in ttl_refresh:
                phase_c.expire(item_key, ttl_seconds)
            for ns_text in touched:
                lo, hi = lex_bounds(f"{ITEM_PREFIX}{ns_text}")
                phase_c.zrange(ITEM_INDEX_KEY, lo, hi, sortby="BYLEX")
            phase_c_responses = phase_c.exec()

            # zrange's lex bound is a pre-filter, not an exact match -- it
            # can also return a sibling like "docs2" when checking "docs"
            # (same over-match as search's candidate resolution, see
            # DESIGN.md). Re-bucket every candidate by its *true* parsed
            # namespace, split into two groups per target:
            #   - exact: true namespace == target (a real, direct item)
            #   - descendant: true namespace starts with target as a
            #     prefix (includes exact as the zero-extra-segments case)
            # These answer two different questions. "exact" tells us
            # whether target itself still directly holds an item -- the
            # only thing that determines whether target's literal entry in
            # store:namespaces should be reaped (a sibling's item, or a
            # deeper item under a *different* namespace, must not save it
            # from reaping just because it happens to share a prefix).
            # "descendant" tells us whether target should still appear in
            # list_namespaces() results -- necessary because max_depth
            # truncation can turn e.g. ("root","a","b","c") into a
            # returned row of ("root","a"), which was never itself a
            # literal store:namespaces member and will never have an
            # "exact" match, but is legitimately alive via its descendant.
            exact_candidates_by_ns: dict[str, list[str]] = {ns: [] for ns in touched}
            descendant_candidates_by_ns: dict[str, list[str]] = {ns: [] for ns in touched}
            for ns_text, broad_keys in zip(
                touched, phase_c_responses[len(ttl_refresh) :], strict=True
            ):
                target = text_to_ns(ns_text)
                for k in broad_keys:
                    true_ns_text, _ = parse_item_redis_key(k)
                    true_tuple = text_to_ns(true_ns_text)
                    if true_tuple[: len(target)] == target:
                        descendant_candidates_by_ns[ns_text].append(k)
                        if len(true_tuple) == len(target):
                            exact_candidates_by_ns[ns_text].append(k)

            # --- Phase C.5: store:item_index entries can themselves be
            # stale -- a native Redis TTL expiring an item's string key
            # never removes its ZSET entries (in either store:item_index or
            # store:namespaces), so "an index entry exists for this
            # namespace" does NOT mean "this namespace has a live item".
            # The only way to know is to check the actual string keys.
            # (exact candidates are always a subset of descendant
            # candidates, so the descendant union covers both.)
            all_candidates = list(
                {k for keys in descendant_candidates_by_ns.values() for k in keys}
            )
            liveness = (
                dict(zip(all_candidates, self._redis.mget(*all_candidates), strict=True))
                if all_candidates
                else {}
            )

            now_empty = {
                ns_text
                for ns_text, keys in exact_candidates_by_ns.items()
                if not any(liveness.get(k) is not None for k in keys)
            }
            namespace_has_live_descendant = {
                ns_text
                for ns_text, keys in descendant_candidates_by_ns.items()
                if any(liveness.get(k) is not None for k in keys)
            }
            stale_item_keys = [k for k, raw in liveness.items() if raw is None]

            # --- Phase D: reap what Phase C.5 found dead -- ghost
            # namespaces (emptied by this batch's deletes, or discovered
            # stale via TTL expiry) from store:namespaces, and the stale
            # item_index entries themselves so they don't keep costing a
            # wasted MGET on every future check. Reaping a namespace text
            # that was never a literal store:namespaces member (e.g. a
            # max_depth-truncated ancestor) is a harmless no-op. Rare in
            # practice, see DESIGN.md.
            if now_empty or stale_item_keys:
                cleanup_pipe = self._redis.pipeline()
                for ns_text in now_empty:
                    cleanup_pipe.zrem(NAMESPACES_KEY, ns_text)
                if stale_item_keys:
                    cleanup_pipe.zrem(ITEM_INDEX_KEY, *stale_item_keys)
                cleanup_pipe.exec()

        for idx, page in list_pages.items():
            results[idx] = [ns for ns in page if ns_to_text(ns) in namespace_has_live_descendant]

        return results

    async def abatch(self, ops: Iterable[Op]) -> list[Result]:
        """Runs `batch()` in a thread; prefer `AsyncUpstashStore` for real async I/O.

        The underlying `Redis` client here is the blocking REST client, so
        there's no native coroutine to await -- this just keeps `UpstashStore`
        usable from async code without blocking the event loop. For
        genuinely concurrent async I/O, use `AsyncUpstashStore` instead.
        """
        return await asyncio.get_running_loop().run_in_executor(None, self.batch, list(ops))
