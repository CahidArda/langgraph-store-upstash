"""End-to-end test against a real Upstash Redis database.

Skipped automatically unless UPSTASH_REDIS_REST_URL and
UPSTASH_REDIS_REST_TOKEN are set. To run it against a scratch database:

    1. Create a free database at https://console.upstash.com/.
    2. export UPSTASH_REDIS_REST_URL="https://<db>.upstash.io"
       export UPSTASH_REDIS_REST_TOKEN="<token>"
    3. pytest tests/test_live_integration.py -v

This intentionally uses the *real* Upstash REST client rather than a mocked
one -- that's where a subtly wrong ZRANGEBYLEX bound or pipeline command
would actually surface. Every test uses a randomized top-level namespace
label so runs don't collide with each other or leave lasting state.
"""

from __future__ import annotations

import os
import uuid

import pytest

UPSTASH_REDIS_REST_URL = os.environ.get("UPSTASH_REDIS_REST_URL")
UPSTASH_REDIS_REST_TOKEN = os.environ.get("UPSTASH_REDIS_REST_TOKEN")

pytestmark = pytest.mark.skipif(
    not (UPSTASH_REDIS_REST_URL and UPSTASH_REDIS_REST_TOKEN),
    reason="Set UPSTASH_REDIS_REST_URL and UPSTASH_REDIS_REST_TOKEN to run live integration tests.",
)


def _ns(*labels: str) -> tuple[str, ...]:
    return (f"test-{uuid.uuid4().hex[:8]}", *labels)


@pytest.fixture
def store():
    from langgraph_store_upstash import UpstashStore

    return UpstashStore(url=UPSTASH_REDIS_REST_URL, token=UPSTASH_REDIS_REST_TOKEN)


@pytest.fixture
async def async_store():
    from langgraph_store_upstash.aio import AsyncUpstashStore

    return AsyncUpstashStore(url=UPSTASH_REDIS_REST_URL, token=UPSTASH_REDIS_REST_TOKEN)


def test_put_get_delete_roundtrip(store) -> None:
    namespace = _ns("docs")
    store.put(namespace, "report1", {"memory": "Will likes ai"})

    item = store.get(namespace, "report1")
    assert item is not None
    assert item.value == {"memory": "Will likes ai"}

    store.delete(namespace, "report1")
    assert store.get(namespace, "report1") is None


def test_search_with_filter(store) -> None:
    namespace = _ns("docs")
    store.put(namespace, "a", {"status": "active", "score": 5})
    store.put(namespace, "b", {"status": "archived", "score": 1})

    results = store.search(namespace, filter={"status": "active"})
    assert [item.key for item in results] == ["a"]

    for key in ("a", "b"):
        store.delete(namespace, key)


def test_search_namespace_prefix_excludes_siblings(store) -> None:
    root = _ns()
    store.put((*root, "docs"), "a", {"v": 1})
    store.put((*root, "docs2"), "b", {"v": 2})

    results = store.search((*root, "docs"))
    assert [item.key for item in results] == ["a"]

    store.delete((*root, "docs"), "a")
    store.delete((*root, "docs2"), "b")


def test_list_namespaces_prefix_and_max_depth(store) -> None:
    root = _ns()
    store.put((*root, "a", "b", "c"), "k", {"v": 1})
    store.put((*root, "a", "b", "d"), "k", {"v": 1})
    store.put((*root, "a", "e"), "k", {"v": 1})

    namespaces = store.list_namespaces(prefix=(*root, "a", "b"))
    assert set(namespaces) == {(*root, "a", "b", "c"), (*root, "a", "b", "d")}

    truncated = store.list_namespaces(prefix=root, max_depth=len(root) + 1)
    assert set(truncated) == {(*root, "a")}

    for ns in [(*root, "a", "b", "c"), (*root, "a", "b", "d"), (*root, "a", "e")]:
        store.delete(ns, "k")


def test_delete_reaps_empty_namespace(store) -> None:
    namespace = _ns("docs")
    store.put(namespace, "only-item", {"v": 1})
    assert namespace in store.list_namespaces(prefix=namespace)

    store.delete(namespace, "only-item")
    assert namespace not in store.list_namespaces(prefix=namespace)


def test_ttl_expires_item(store) -> None:
    import time

    namespace = _ns("ttl")
    store.put(namespace, "k", {"v": 1}, ttl=0.02)  # ~1.2 seconds
    assert store.get(namespace, "k") is not None
    assert namespace in store.list_namespaces(prefix=namespace)

    time.sleep(2)
    assert store.get(namespace, "k") is None

    # Native Redis TTL expired the item's string key directly -- it never
    # notifies our store:namespaces / store:item_index ZSET indices, so
    # list_namespaces() must independently verify liveness rather than
    # trusting the index, or this namespace would be reported forever.
    assert namespace not in store.list_namespaces(prefix=namespace)


async def test_async_put_get_roundtrip(async_store) -> None:
    namespace = _ns("docs")
    await async_store.aput(namespace, "report1", {"memory": "Will likes ai"})

    item = await async_store.aget(namespace, "report1")
    assert item is not None
    assert item.value == {"memory": "Will likes ai"}

    await async_store.adelete(namespace, "report1")
    assert await async_store.aget(namespace, "report1") is None


def test_semantic_search_without_setup_raises() -> None:
    from langgraph_store_upstash import UpstashStore

    store = UpstashStore(
        url=UPSTASH_REDIS_REST_URL,
        token=UPSTASH_REDIS_REST_TOKEN,
        index={"fields": ["memory"], "name": f"test-missing-{uuid.uuid4().hex[:8]}"},
    )
    with pytest.raises(RuntimeError, match=r"setup\(\)"):
        store.search(_ns("memories"), query="anything")


def test_semantic_search_through_redis_search() -> None:
    from langgraph_store_upstash import UpstashStore

    index_name = f"test-{uuid.uuid4().hex[:8]}"
    store = UpstashStore(
        url=UPSTASH_REDIS_REST_URL,
        token=UPSTASH_REDIS_REST_TOKEN,
        index={"fields": ["memory"], "name": index_name},
    )
    store.setup()
    search_index = store._redis.search.index(index_name)
    namespace = _ns("memories")
    try:
        store.put(namespace, "flight", {"memory": "Will wears earplugs on long flights"})
        store.put(namespace, "food", {"memory": "Will's favourite dish is lasagna"})
        search_index.wait_indexing()

        results = store.search(namespace, query="blocking noise on a plane", limit=2)
        assert [item.key for item in results][0] == "flight"
        assert all(item.score is not None for item in results)
        # Zero hits on an existing index is an empty result, not an error.
        assert store.search(_ns("empty"), query="blocking noise on a plane") == []
    finally:
        for key in ("flight", "food"):
            store.delete(namespace, key)
        search_index.drop()
