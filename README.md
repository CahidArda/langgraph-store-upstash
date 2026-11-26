# langgraph-store-upstash

A [LangGraph](https://github.com/langchain-ai/langgraph) `BaseStore`
implementation backed by [Upstash Redis](https://upstash.com) — talks to
Redis exclusively over its REST API (`upstash-redis`), so it works from
serverless/edge runtimes that can't hold a TCP connection open.

See [DESIGN.md](./DESIGN.md) for the Redis key schema and the reasoning
behind the `batch()`/`abatch()` dispatcher — Upstash's REST client has no
RediSearch (`FT.*`) and no automatic JSON serialization, so the schema looks
different from the official Postgres/Redis-TCP stores. Semantic search is
optional and uses [Upstash Redis Search](https://upstash.com/docs/redis/search/introduction)
(see below).

## Install

```bash
pip install langgraph-store-upstash
```

## Usage

### Sync

```python
from langgraph_store_upstash import UpstashStore

store = UpstashStore(url="UPSTASH_REDIS_REST_URL", token="UPSTASH_REDIS_REST_TOKEN")
# or: store = UpstashStore.from_env()  # reads the same two env vars

store.put(("documents", "user123"), "report1", {"memory": "Will likes ai"})
store.get(("documents", "user123"), "report1")
store.search(("documents",), filter={"memory": {"$ne": None}})
store.list_namespaces(prefix=("documents",))
store.delete(("documents", "user123"), "report1")
```

### Async

```python
from langgraph_store_upstash.aio import AsyncUpstashStore

store = AsyncUpstashStore.from_env()
await store.aput(("documents", "user123"), "report1", {"memory": "Will likes ai"})
await store.aget(("documents", "user123"), "report1")
```

Both classes also accept an existing client instead of `url`/`token`:

```python
from upstash_redis import Redis
from langgraph_store_upstash import UpstashStore

store = UpstashStore(client=Redis(url=..., token=...))
```

### Semantic search

Pass an `index` config to enable `search(query=...)`. It is backed by
[Upstash Redis Search](https://upstash.com/docs/redis/search/hybrid-search)
in the same database: the indexed text is stored in a `HYBRID` field and
Redis Search creates the embeddings server-side, so there is no `embed`
function, embedding API key, or separate vector database to set up.

```python
from upstash_redis import Redis
from langgraph_store_upstash import UpstashStore

redis = Redis.from_env()
store = UpstashStore(client=redis, index={"fields": ["memory"]})
store.setup()  # required once before search(query=...); safe to re-run

store.put(("memories", "user123"), "m1", {"memory": "Will wears earplugs on flights"})
store.put(("memories", "user123"), "m2", {"memory": "Will likes lasagna"}, index=False)

# New writes are indexed asynchronously; wait before searching right after a put.
redis.search.index("langgraph_store").wait_indexing()

print(store.search(("memories",), query="blocking noise on a plane"))
```

- `setup()` (`await store.setup()` on `AsyncUpstashStore`) creates the
  index and is required: with an `index` config, `search(query=...)` raises
  until it has been run.
- `fields` takes JSON paths like LangGraph's `IndexConfig` (default `["$"]`,
  the whole value). The texts at all listed paths are embedded together as
  one document per item, rather than one embedding per path.
  `put(..., index=[...])` overrides them per item and `index=False` skips
  indexing. `name` sets the index name (default
  `"langgraph_store"`).
- Results come back in similarity order with `SearchItem.score` between 0
  and 1. `filter` is still applied client-side, to the top semantic matches.
- Only items written while the store has an `index` config are searchable
  by meaning. New writes take a moment to be indexed.
- The text of indexed fields and queries is sent to an OpenAI embedding
  model by Upstash to create the embeddings; leave out fields that must not
  leave the database. The Free plan allows one search index per database.
- Without an `index` config, `query` is accepted but ignored, as before.

## What's implemented

- `get`/`put`/`delete`/`search`/`list_namespaces` (+ async equivalents),
  all built on `batch()`/`abatch()` per the `BaseStore` contract — only
  `batch()`/`abatch()` are implemented directly.
- Per-item TTL (`put(..., ttl=minutes)`), backed by native Redis `EXPIRE`
  (one Redis key per item, so this doesn't depend on newer hash-field-TTL
  Redis versions). `refresh_ttl` is honored on `get()`.
- `search()`'s `filter` — one operator per field (`$eq`, `$ne`, `$gt`,
  `$gte`, `$lt`, `$lte`), applied client-side after fetching candidates
  from a namespace-prefix-narrowed Redis range scan.
- `list_namespaces()` — `prefix`/`suffix` matching including `"*"`
  wildcard segments, `max_depth`, `limit`/`offset`, matching LangGraph's
  reference stores' dedupe-then-sort-then-paginate behavior.

## What's not (yet) implemented

- **Custom embedding functions.** Semantic search always uses Redis
  Search's server-side embeddings; an `IndexConfig` `embed` function or
  `dims` is not used.
- **`created_at` preservation across overwrites.** Every `put()` to an
  existing key currently resets both `created_at` and `updated_at` to the
  time of the write, rather than preserving the original `created_at`.
  Correct behavior would need a pre-read on every put; deferred for now.
- **`refresh_ttl` on `search()`** is a no-op — only `get()` currently
  refreshes TTLs on read.
- **Suffix matching in `list_namespaces()` is O(namespace count)**, not
  indexed — it scans the full namespace index and filters client-side,
  since a forward-sorted Redis sorted set can't do an efficient suffix
  range query the way it can for prefixes. Namespace cardinality is
  expected to stay well below item cardinality, so this is intended to
  stay cheap in practice; DESIGN.md documents the reverse-index
  alternative that was considered and deferred.

## Testing

```bash
pip install -e ".[dev]"
pytest tests/test_shared.py -v          # no network required

# optional: full read/write test against a real Upstash database
export UPSTASH_REDIS_REST_URL="https://<db>.upstash.io"
export UPSTASH_REDIS_REST_TOKEN="<token>"
pytest tests/test_live_integration.py -v
```

## License

MIT
