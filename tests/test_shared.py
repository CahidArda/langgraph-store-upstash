"""Unit tests for the framework-independent logic: `_shared.py`'s pure
helpers, and the `batch()`/`abatch()` Op-to-command dispatch in
`__init__.py`/`aio.py`.

These run with no network access and no live Upstash database. The first
half covers the key-encoding collision proof, wildcard/suffix namespace
matching, filter operators, and search/list-namespaces resolution, which is
where a subtly wrong implementation would most likely hide a bug (see
DESIGN.md for why each of these needed to be provably correct, not just
"seems fine"). The second half (`FakeRedis`) drives `UpstashStore`/
`AsyncUpstashStore` against a tiny in-memory stand-in for the Upstash client
to confirm each `Op` type is translated into the right sequence of Redis
commands and that `batch()` results line up with the input op order.

`FakeRedis` is simplistic (Python string comparison for ZRANGEBYLEX, no
real REST semantics) -- it exists to catch wiring bugs in the dispatcher
(wrong command args, plan/response misalignment across the batch() phases),
not to validate real Redis behavior. That's what `test_live_integration.py`
is for, which is skipped unless UPSTASH_REDIS_REST_URL /
UPSTASH_REDIS_REST_TOKEN are set — see the README for how to run it.
"""

from __future__ import annotations

import json

import pytest
from langgraph.store.base import (
    GetOp,
    ListNamespacesOp,
    MatchCondition,
    PutOp,
    SearchOp,
)
from upstash_redis.search import QueryResult

from langgraph_store_upstash import UpstashStore
from langgraph_store_upstash._shared import (
    ITEM_PREFIX,
    NAMESPACES_KEY,
    SEARCH_NS_FIELD,
    SEARCH_TEXT_FIELD,
    dumps_item,
    group_ops,
    item_redis_key,
    matches_filter,
    narrowing_ns_prefix,
    ns_prefixes,
    parse_item_redis_key,
    resolve_list_namespaces,
    resolve_search_items,
    resolve_semantic_search_items,
    search_text_for_put,
    segments_match,
    semantic_query_args,
    text_to_ns,
    utcnow,
)
from langgraph_store_upstash.aio import AsyncUpstashStore


def test_item_redis_key_roundtrips_through_parse() -> None:
    key = item_redis_key(("documents", "user123"), "report1")
    assert parse_item_redis_key(key) == ("documents.user123", "report1")


def test_item_redis_key_no_collision_when_key_contains_separator() -> None:
    # namespace=("a","b") key="c" vs namespace=("a",) key="b:c" would collide
    # under naive "ns_joined + ':' + key" concatenation. Percent-encoding the
    # key is what prevents it -- see DESIGN.md's injectivity argument.
    key_a = item_redis_key(("a", "b"), "c")
    key_b = item_redis_key(("a",), "b:c")
    assert key_a != key_b
    assert parse_item_redis_key(key_a) == ("a.b", "c")
    assert parse_item_redis_key(key_b) == ("a", "b:c")


def test_item_redis_key_no_collision_when_label_contains_colon() -> None:
    # A namespace label containing ':' must not be confusable with the
    # ns/key boundary either.
    key_a = item_redis_key(("a:b",), "c")
    key_b = item_redis_key(("a",), "b:c")
    assert key_a != key_b


def test_segments_match_prefix_with_wildcard() -> None:
    pattern = ("cache", "*", "v1")
    assert segments_match(("cache", "us", "v1"), pattern, from_end=False)
    assert segments_match(("cache", "us", "v1", "extra"), pattern, from_end=False)
    assert not segments_match(("cache", "us", "v2"), pattern, from_end=False)
    assert not segments_match(("cache",), pattern, from_end=False)


def test_segments_match_suffix() -> None:
    pattern = ("draft",)
    assert segments_match(("docs", "2024", "draft"), pattern, from_end=True)
    assert not segments_match(("docs", "draft", "2024"), pattern, from_end=True)


def test_narrowing_ns_prefix_stops_at_first_wildcard() -> None:
    conditions = (MatchCondition(match_type="prefix", path=("cache", "*", "v1")),)
    assert narrowing_ns_prefix(conditions) == "cache"


def test_narrowing_ns_prefix_none_for_suffix_only() -> None:
    conditions = (MatchCondition(match_type="suffix", path=("draft",)),)
    assert narrowing_ns_prefix(conditions) is None


def test_matches_filter_operators() -> None:
    value = {"score": 4.5, "status": "active"}
    assert matches_filter(value, None)
    assert matches_filter(value, {"status": "active"})
    assert not matches_filter(value, {"status": "archived"})
    assert matches_filter(value, {"score": {"$gt": 4.0}})
    assert not matches_filter(value, {"score": {"$gt": 5.0}})
    assert matches_filter(value, {"score": {"$gte": 4.5}, "status": {"$ne": "archived"}})


def test_matches_filter_handles_uncomparable_types() -> None:
    # actual is missing (None) -- $gt against None must not raise.
    assert not matches_filter({}, {"score": {"$gt": 1}})


def test_resolve_list_namespaces_dedups_truncates_sorts_paginates() -> None:
    texts = ["a.b.c", "a.b.d.e", "a.b.d.i", "a.b.f", "a.c.f"]
    op = ListNamespacesOp(
        match_conditions=(MatchCondition(match_type="prefix", path=("a", "b")),),
        max_depth=3,
        limit=100,
        offset=0,
    )
    assert resolve_list_namespaces(texts, op) == [
        ("a", "b", "c"),
        ("a", "b", "d"),
        ("a", "b", "f"),
    ]


def test_resolve_list_namespaces_pagination() -> None:
    texts = [f"ns{i}" for i in range(5)]
    op = ListNamespacesOp(match_conditions=None, max_depth=None, limit=2, offset=1)
    assert resolve_list_namespaces(texts, op) == [text_to_ns("ns1"), text_to_ns("ns2")]


def test_resolve_search_items_filters_by_true_prefix_and_filter() -> None:
    now = utcnow()
    matching = dumps_item(("docs", "a"), "k1", {"status": "active"}, now, now, None)
    wrong_status = dumps_item(("docs", "a"), "k2", {"status": "archived"}, now, now, None)
    sibling_ns = dumps_item(("docs2", "a"), "k3", {"status": "active"}, now, now, None)

    op = SearchOp(namespace_prefix=("docs",), filter={"status": "active"}, limit=10, offset=0)
    results = resolve_search_items([matching, wrong_status, sibling_ns, None], op)

    assert [item.key for item in results] == ["k1"]


def test_resolve_search_items_sorts_deterministically_and_paginates() -> None:
    t0 = utcnow()
    items = [
        dumps_item(("docs",), f"k{i}", {"i": i}, t0, t0, None) for i in reversed(range(5))
    ]
    op = SearchOp(namespace_prefix=(), filter=None, limit=2, offset=1)
    results = resolve_search_items(items, op)
    # created_at is identical for all -- next sort key is (namespace, key),
    # so keys come back in lexicographic order: k0, k1, k2, k3, k4.
    assert [item.key for item in results] == ["k1", "k2"]


def test_dumps_item_round_trips_via_json() -> None:
    now = utcnow()
    raw = dumps_item(("a", "b"), "k", {"x": 1}, now, now, 60.0)
    env = json.loads(raw)
    assert env["namespace"] == ["a", "b"]
    assert env["ttl_seconds"] == 60.0


def test_dumps_item_omits_search_fields_unless_indexed() -> None:
    now = utcnow()
    plain = json.loads(dumps_item(("a", "b"), "k", {"x": 1}, now, now, None))
    assert SEARCH_TEXT_FIELD not in plain and SEARCH_NS_FIELD not in plain

    indexed = json.loads(dumps_item(("a", "b"), "k", {"x": 1}, now, now, None, ["hello"]))
    assert indexed[SEARCH_TEXT_FIELD] == ["hello"]
    assert indexed[SEARCH_NS_FIELD] == ["a", "a.b"]


def test_ns_prefixes_lists_every_ancestor() -> None:
    assert ns_prefixes(("docs", "u1", "notes")) == ["docs", "docs.u1", "docs.u1.notes"]


def test_search_text_for_put_honors_config_and_per_put_override() -> None:
    value = {"memory": "likes ai", "meta": {"tag": "x"}}
    op = PutOp(("docs",), "k", value)
    assert search_text_for_put(op, None) is None
    assert search_text_for_put(op, {"fields": ["memory"]}) == ["likes ai"]
    # Default field "$" indexes the whole value.
    assert search_text_for_put(op, {}) == [json.dumps(value, sort_keys=True)]
    # PutOp.index overrides the configured fields, and False opts out.
    override = PutOp(("docs",), "k", value, index=["meta.tag"])
    assert search_text_for_put(override, {"fields": ["memory"]}) == ["x"]
    opt_out = PutOp(("docs",), "k", value, index=False)
    assert search_text_for_put(opt_out, {"fields": ["memory"]}) is None


def test_semantic_query_args_filters_by_namespace_prefix() -> None:
    op = SearchOp(namespace_prefix=("docs", "u1"), query="ai", limit=5, offset=2)
    query_filter, limit = semantic_query_args(op)
    assert query_filter == {
        "$ann": {
            "field": SEARCH_TEXT_FIELD,
            "query": "ai",
            "filter": {SEARCH_NS_FIELD: {"$eq": "docs.u1"}},
        }
    }
    assert limit == 7  # offset + limit, sliced client-side

    whole_store = SearchOp(namespace_prefix=(), query="ai", filter={"v": 1}, limit=200)
    query_filter, limit = semantic_query_args(whole_store)
    assert "filter" not in query_filter["$ann"]
    assert limit == 1000  # over-fetch for the client-side filter, capped


def test_resolve_semantic_search_items_keeps_rank_order_and_scores() -> None:
    now = utcnow()
    raws = [
        dumps_item(("docs",), "best", {"status": "active"}, now, now, None),
        None,  # deleted after it was indexed
        dumps_item(("docs",), "archived", {"status": "archived"}, now, now, None),
        dumps_item(("docs",), "third", {"status": "active"}, now, now, None),
    ]
    op = SearchOp(namespace_prefix=("docs",), query="q", filter={"status": "active"})
    items = resolve_semantic_search_items([0.9, 0.8, 0.7, 0.6], raws, op)
    assert [(i.key, i.score) for i in items] == [("best", 0.9), ("third", 0.6)]


def test_group_ops_preserves_original_index() -> None:
    ops = [GetOp(("a",), "k1"), PutOp(("a",), "k2", {"v": 1}), GetOp(("a",), "k3")]
    grouped, n = group_ops(ops)
    assert n == 3
    assert [idx for idx, _ in grouped[GetOp]] == [0, 2]
    assert [idx for idx, _ in grouped[PutOp]] == [1]


# --- Op-to-command mapping: batch()/abatch() against a fake in-memory client ---


class _FakeBackend:
    """Shared state + command dispatch for the fake sync/async clients below."""

    def __init__(self) -> None:
        self.strings: dict[str, str] = {}
        self.zsets: dict[str, dict[str, float]] = {}
        self.search_indexes: set[str] = set()

    def dispatch(self, cmd: str, args: tuple) -> object:
        if cmd == "mget":
            (keys,) = args
            return [self.strings.get(k) for k in keys]
        if cmd == "set":
            key, value = args[0], args[1]
            self.strings[key] = value
            return "OK"
        if cmd == "delete":
            (key,) = args
            return 1 if self.strings.pop(key, None) is not None else 0
        if cmd == "zadd":
            key, scores = args
            zset = self.zsets.setdefault(key, {})
            added = sum(1 for m in scores if m not in zset)
            zset.update(scores)
            return added
        if cmd == "zrem":
            key, members = args
            zset = self.zsets.setdefault(key, {})
            removed = sum(1 for m in members if zset.pop(m, None) is not None)
            return removed
        if cmd == "zrange":
            key, lo, hi = args
            members = sorted(self.zsets.get(key, {}))
            if lo == "-" and hi == "+":
                return members
            assert lo.startswith("[") and hi.startswith("[")
            lo_v, hi_v = lo[1:], hi[1:]
            return [m for m in members if lo_v <= m <= hi_v]
        if cmd == "expire":
            return 1
        raise AssertionError(f"unexpected command: {cmd}")


class _FakePipeline:
    def __init__(self, backend: _FakeBackend) -> None:
        self._backend = backend
        self._queue: list[tuple[str, tuple]] = []

    def mget(self, *keys: str) -> _FakePipeline:
        self._queue.append(("mget", (keys,)))
        return self

    def set(self, key: str, value: str, ex: int | None = None) -> _FakePipeline:
        self._queue.append(("set", (key, value)))
        return self

    def delete(self, key: str) -> _FakePipeline:
        self._queue.append(("delete", (key,)))
        return self

    def zadd(self, key: str, scores: dict) -> _FakePipeline:
        self._queue.append(("zadd", (key, scores)))
        return self

    def zrem(self, key: str, *members: str) -> _FakePipeline:
        self._queue.append(("zrem", (key, members)))
        return self

    def zrange(self, key: str, lo: str, hi: str, sortby: str | None = None) -> _FakePipeline:
        self._queue.append(("zrange", (key, lo, hi)))
        return self

    def expire(self, key: str, seconds: int) -> _FakePipeline:
        self._queue.append(("expire", (key, seconds)))
        return self

    def exec(self) -> list[object]:
        results = [self._backend.dispatch(cmd, args) for cmd, args in self._queue]
        self._queue = []
        return results


class _FakeSearch:
    """Stands in for `redis.search`. "Similarity" is the share of query words
    found in an item's indexed text -- enough to check the wiring, not a
    model of real embeddings."""

    def __init__(self, backend: _FakeBackend) -> None:
        self._backend = backend
        self.created: list[dict] = []

    def create_index(self, **kwargs: object) -> _FakeSearchIndex:
        self.created.append(kwargs)
        self._backend.search_indexes.add(str(kwargs["name"]))
        return self.index(str(kwargs["name"]))

    def index(self, name: str) -> _FakeSearchIndex:
        return _FakeSearchIndex(self._backend, name)


class _FakeSearchIndex:
    def __init__(self, backend: _FakeBackend, name: str) -> None:
        self._backend = backend
        self._name = name

    def describe(self) -> dict | None:
        # Like upstash-redis: None for a missing index.
        return {"name": self._name} if self._name in self._backend.search_indexes else None

    def query(self, *, filter: dict, limit: int, select: dict) -> list[QueryResult]:
        assert select == {}  # keys and scores only
        if self._name not in self._backend.search_indexes:
            return []  # upstash-redis formats the missing index's null as []
        ann = filter["$ann"]
        ns_filter = ann.get("filter", {}).get(SEARCH_NS_FIELD, {}).get("$eq")
        words = set(ann["query"].lower().split())
        hits = []
        for key, raw in self._backend.strings.items():
            env = json.loads(raw)
            if not key.startswith(ITEM_PREFIX) or SEARCH_TEXT_FIELD not in env:
                continue
            if ns_filter is not None and ns_filter not in env[SEARCH_NS_FIELD]:
                continue
            text = set(" ".join(env[SEARCH_TEXT_FIELD]).lower().split())
            hits.append(QueryResult(key=key, score=len(words & text) / len(words)))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:limit]


class _FakeAsyncSearch(_FakeSearch):
    async def create_index(self, **kwargs: object) -> _FakeSearchIndex:  # type: ignore[override]
        return super().create_index(**kwargs)

    def index(self, name: str) -> _FakeAsyncSearchIndex:
        return _FakeAsyncSearchIndex(self._backend, name)


class _FakeAsyncSearchIndex(_FakeSearchIndex):
    async def describe(self) -> dict | None:  # type: ignore[override]
        return super().describe()

    async def query(self, **kwargs: object) -> list[QueryResult]:  # type: ignore[override]
        return super().query(**kwargs)


class FakeRedis:
    """Stands in for `upstash_redis.Redis` -- see module docstring."""

    def __init__(self) -> None:
        self._backend = _FakeBackend()
        self.search = _FakeSearch(self._backend)

    def mget(self, *keys: str) -> list[object]:
        return self._backend.dispatch("mget", (keys,))

    def pipeline(self) -> _FakePipeline:
        return _FakePipeline(self._backend)


class _FakeAsyncPipeline(_FakePipeline):
    async def exec(self) -> list[object]:  # type: ignore[override]
        return super().exec()


class FakeAsyncRedis:
    """Stands in for `upstash_redis.asyncio.Redis`."""

    def __init__(self) -> None:
        self._backend = _FakeBackend()
        self.search = _FakeAsyncSearch(self._backend)

    async def mget(self, *keys: str) -> list[object]:
        return self._backend.dispatch("mget", (keys,))

    def pipeline(self) -> _FakeAsyncPipeline:
        return _FakeAsyncPipeline(self._backend)


def test_put_then_get_maps_to_set_and_mget() -> None:
    store = UpstashStore(client=FakeRedis())
    store.put(("docs", "u1"), "k1", {"status": "active"})

    item = store.get(("docs", "u1"), "k1")
    assert item is not None
    assert item.value == {"status": "active"}
    assert store.get(("docs", "u1"), "missing") is None


def test_delete_removes_item_and_reaps_empty_namespace() -> None:
    store = UpstashStore(client=FakeRedis())
    store.put(("docs", "u1"), "only", {"v": 1})
    assert ("docs", "u1") in store.list_namespaces()

    store.delete(("docs", "u1"), "only")
    assert store.get(("docs", "u1"), "only") is None
    assert ("docs", "u1") not in store.list_namespaces()


def test_delete_does_not_reap_namespace_with_remaining_items() -> None:
    store = UpstashStore(client=FakeRedis())
    store.put(("docs", "u1"), "a", {"v": 1})
    store.put(("docs", "u1"), "b", {"v": 2})

    store.delete(("docs", "u1"), "a")
    assert ("docs", "u1") in store.list_namespaces()
    assert store.get(("docs", "u1"), "b") is not None


def test_delete_reaps_namespace_even_with_live_sibling_namespace() -> None:
    # Regression test: the emptiness check's ZRANGEBYLEX bound for "docs"
    # also matches "docs2" (same lex pre-filter over-match as search's
    # candidate resolution -- see DESIGN.md). A live item in the sibling
    # namespace must not make "docs" look non-empty and block its reap.
    store = UpstashStore(client=FakeRedis())
    store.put(("docs", "u1"), "a", {"v": 1})
    store.put(("docs2", "u1"), "b", {"v": 2})

    store.delete(("docs", "u1"), "a")

    assert ("docs", "u1") not in store.list_namespaces()
    assert ("docs2", "u1") in store.list_namespaces()  # sibling untouched
    assert store.get(("docs2", "u1"), "b") is not None


def test_search_excludes_sibling_namespace_sharing_string_prefix() -> None:
    store = UpstashStore(client=FakeRedis())
    store.put(("docs", "u1"), "a", {"status": "active"})
    store.put(("docs2", "u1"), "b", {"status": "active"})

    results = store.search(("docs",))
    assert [item.key for item in results] == ["a"]


def test_list_namespaces_reflects_puts_and_prefix_filter() -> None:
    store = UpstashStore(client=FakeRedis())
    store.put(("a", "b", "c"), "k", {"v": 1})
    store.put(("a", "e"), "k", {"v": 1})

    assert set(store.list_namespaces(prefix=("a", "b"))) == {("a", "b", "c")}
    assert set(store.list_namespaces()) == {("a", "b", "c"), ("a", "e")}


def test_list_namespaces_self_heals_after_native_ttl_expiry() -> None:
    # Regression test: a native Redis TTL expiring an item's string key
    # never notifies store:namespaces / store:item_index -- nothing calls
    # delete(), so the batch()-side reap logic never runs on its own.
    # list_namespaces() must independently verify liveness of whatever it's
    # about to return, or a namespace whose only item expired this way
    # would be reported forever. Simulated here by deleting the string key
    # directly (bypassing store.delete()), exactly like Redis's own TTL
    # sweep would.
    fake = FakeRedis()
    store = UpstashStore(client=fake)
    store.put(("docs", "u1"), "k1", {"v": 1})
    assert ("docs", "u1") in store.list_namespaces()

    item_key = item_redis_key(("docs", "u1"), "k1")
    del fake._backend.strings[item_key]  # simulate native TTL expiry

    assert ("docs", "u1") not in store.list_namespaces()
    # and it should have self-healed the index, not just filtered the page:
    assert "docs.u1" not in fake._backend.zsets.get(NAMESPACES_KEY, {})


def test_list_namespaces_max_depth_ancestor_survives_liveness_check() -> None:
    # Regression test: max_depth truncates ("root","a","b","c") down to a
    # returned row of ("root","a") -- a namespace text that was never
    # itself a literal store:namespaces member (only the full-depth leaf
    # namespaces are). The liveness check must recognize "root.a" as alive
    # via its *descendant* holding a live item, not require an exact match
    # against "root.a" itself, or every max_depth query would wrongly come
    # back empty.
    store = UpstashStore(client=FakeRedis())
    store.put(("root", "a", "b", "c"), "k", {"v": 1})
    store.put(("root", "a", "e"), "k", {"v": 1})

    truncated = store.list_namespaces(prefix=("root",), max_depth=2)
    assert set(truncated) == {("root", "a")}


def test_batch_mixes_op_types_and_preserves_result_order() -> None:
    store = UpstashStore(client=FakeRedis())
    store.put(("docs", "u1"), "k1", {"status": "active"})

    results = store.batch(
        [
            GetOp(("docs", "u1"), "k1"),
            PutOp(("docs", "u1"), "k2", {"status": "active"}),
            SearchOp(namespace_prefix=("docs",), filter=None, limit=10, offset=0),
            ListNamespacesOp(
                match_conditions=(MatchCondition(match_type="prefix", path=("docs",)),)
            ),
        ]
    )

    assert results[0].value == {"status": "active"}  # GetOp
    assert results[1] is None  # PutOp has no return value
    assert {item.key for item in results[2]} == {"k1", "k2"}  # SearchOp
    assert results[3] == [("docs", "u1")]  # ListNamespacesOp


async def test_abatch_mixes_op_types_and_preserves_result_order() -> None:
    store = AsyncUpstashStore(client=FakeAsyncRedis())
    await store.aput(("docs", "u1"), "k1", {"status": "active"})

    results = await store.abatch(
        [
            GetOp(("docs", "u1"), "k1"),
            PutOp(("docs", "u1"), "k2", {"status": "active"}),
            SearchOp(namespace_prefix=("docs",), filter=None, limit=10, offset=0),
            ListNamespacesOp(
                match_conditions=(MatchCondition(match_type="prefix", path=("docs",)),)
            ),
        ]
    )

    assert results[0].value == {"status": "active"}
    assert results[1] is None
    assert {item.key for item in results[2]} == {"k1", "k2"}
    assert results[3] == [("docs", "u1")]


def test_ttl_put_maps_to_set_with_ex_and_refresh_on_get() -> None:
    store = UpstashStore(client=FakeRedis())
    store.put(("docs", "u1"), "k1", {"v": 1}, ttl=1.0)  # 60 seconds

    item_key = item_redis_key(("docs", "u1"), "k1")
    stored_raw = store._redis._backend.strings[item_key]
    assert json.loads(stored_raw)["ttl_seconds"] == 60.0

    # get() with the default refresh_ttl=True must not error, and must
    # still return the item.
    item = store.get(("docs", "u1"), "k1")
    assert item is not None and item.value == {"v": 1}


def test_setup_creates_search_index_only_when_configured() -> None:
    plain = UpstashStore(client=FakeRedis())
    plain.setup()
    assert plain._redis.search.created == []

    store = UpstashStore(client=FakeRedis(), index={"fields": ["memory"]})
    store.setup()
    (created,) = store._redis.search.created
    assert created["name"] == "langgraph_store"
    assert created["data_type"] == "STRING"
    assert created["prefixes"] == ITEM_PREFIX
    assert created["schema"] == {SEARCH_TEXT_FIELD: "HYBRID", SEARCH_NS_FIELD: "KEYWORD"}
    assert created["exists_ok"] is True


def test_semantic_search_ranks_by_score_within_namespace_prefix() -> None:
    store = UpstashStore(client=FakeRedis(), index={"fields": ["memory"]})
    store.setup()
    store.put(("docs", "u1"), "ai", {"memory": "Will likes ai and robots"})
    store.put(("docs", "u1"), "food", {"memory": "Will likes pizza"})
    store.put(("docs", "u1"), "skip", {"memory": "ai robots"}, index=False)
    store.put(("docs2", "u1"), "sibling", {"memory": "ai robots"})

    results = store.search(("docs",), query="ai robots")
    assert [item.key for item in results] == ["ai", "food"]
    assert results[0].score == 1.0
    assert results[0].value == {"memory": "Will likes ai and robots"}


def test_semantic_search_without_setup_raises() -> None:
    store = UpstashStore(client=FakeRedis(), index={"fields": ["memory"]})
    store.put(("docs",), "a", {"memory": "ai"})
    with pytest.raises(RuntimeError, match=r"setup\(\)"):
        store.search(("docs",), query="ai")

    store.setup()
    assert [item.key for item in store.search(("docs",), query="ai")] == ["a"]
    assert store.search(("other",), query="ai") == []  # zero hits, index exists


async def test_async_semantic_search_without_setup_raises() -> None:
    store = AsyncUpstashStore(client=FakeAsyncRedis(), index={"fields": ["memory"]})
    with pytest.raises(RuntimeError, match=r"setup\(\)"):
        await store.asearch(("docs",), query="ai")


def test_search_without_index_config_ignores_query() -> None:
    store = UpstashStore(client=FakeRedis())
    store.put(("docs",), "a", {"memory": "ai"})
    results = store.search(("docs",), query="anything")
    assert [(item.key, item.score) for item in results] == [("a", None)]


async def test_async_semantic_search_applies_filter_and_paging() -> None:
    store = AsyncUpstashStore(client=FakeAsyncRedis(), index={"fields": ["memory"]})
    await store.setup()
    await store.aput(("docs",), "a", {"memory": "ai robots", "status": "active"})
    await store.aput(("docs",), "b", {"memory": "ai", "status": "active"})
    await store.aput(("docs",), "c", {"memory": "ai robots", "status": "archived"})

    results = await store.asearch(
        ("docs",), query="ai robots", filter={"status": "active"}, limit=1, offset=1
    )
    assert [item.key for item in results] == ["b"]
    assert store._redis.search.created[0]["name"] == "langgraph_store"
