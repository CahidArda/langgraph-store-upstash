# DESIGN: Redis key schema for `langgraph-store-upstash`

Scope: how namespaced `(namespace, key) -> value` items map onto Upstash Redis
keys, and how `list_namespaces` / `search`'s prefix and suffix matching are
implemented given Upstash's REST command subset (no RediSearch, no vector
index, no auto JSON serialization — see prior research notes).

## Constraints that drove the design

- `upstash-redis` values are `str | int | float | bool` only — every `Item`
  (namespace, key, value dict, created_at, updated_at) has to be
  `json.dumps`/`json.loads` by us.
- No RediSearch (`FT.SEARCH`, `@field:` queries) — RedisStore's reference
  design (structured `prefix`/`key` fields + search-index queries) isn't
  available. Filtering/prefix/suffix matching has to be done with plain
  Redis data structures (`SCAN`/`ZRANGEBYLEX`/sorted sets) plus client-side
  Python filtering where Redis can't express the query.
- `BaseStore._validate_namespace` guarantees namespace labels are non-empty
  strings **without a `.` character**. Nothing constrains item `key` strings
  — they can contain `.`, `:`, or anything else. This asymmetry is why
  namespace labels are joined with `.` and item keys are percent-encoded
  before being embedded in a Redis key (see below).
- `PutOp.ttl` is **per item**. That ruled out "one Redis hash per namespace
  holding all its items" as the item-storage model — a plain `EXPIRE` on a
  hash key expires the whole hash, not one field, and per-field hash TTL
  (`HEXPIRE`) requires Redis 7.4+ which not all Upstash databases can be
  assumed to run. Storing **one Redis string key per item** sidesteps the
  version dependency entirely: native `EXPIRE`/`PERSIST`/`TTL` map 1:1 to one
  item.

## Redis key schema

| Purpose | Key pattern | Type | Notes |
|---|---|---|---|
| Item storage | `store:item:{ns}:{key_enc}` | STRING | JSON-encoded item envelope. TTL via native `EXPIRE`. |
| Items in one exact namespace | `store:ns_keys:{ns}` | ZSET | member = raw item `key` (unescaped), score = `created_at` (epoch seconds). Enumeration index for `search()`. |
| All non-empty namespaces | `store:namespaces` | ZSET | member = `ns` string, score = `0`. Enables `ZRANGEBYLEX` prefix queries for `list_namespaces`/`search`. |

Where `ns = ".".join(namespace_tuple)` — safe and unambiguous because `"."`
is already banned inside namespace labels, so the join is injective on
namespace tuples (two different tuples can never join to the same string).

### Encoding the item key

`key_enc = urllib.parse.quote(key, safe="")` — percent-encode the raw item
key before appending it to the namespace-joined prefix.

This matters because, unlike namespace labels, item keys are *not*
restricted — a key could legally be `"a:b"` or contain a literal `.`. Without
encoding, two different `(namespace, key)` pairs could collide on the same
composite string, e.g. `namespace=("a","b")` + `key="c"` and
`namespace=("a",)` + `key="b:c"` would both naively produce
`store:item:a.b:c`.

Percent-encoding the key guarantees it never contains a raw `:`. Since the
`ns` portion is written first and the literal `:` separator is appended
before the encoded key, **the last `:` in the full string is always exactly
the ns/key boundary** — even if `ns` itself contains raw `:` characters from
within a label (labels aren't restricted from containing `:`, only `.`).
This makes `store:item:{ns}:{key_enc}` both collision-free by construction
and reverse-parseable via `rsplit(":", 1)` if ever needed, though the
implementation always constructs it forward from a known `(namespace, key)`
pair rather than parsing it back.

### Item envelope (value stored at `store:item:{ns}:{key_enc}`)

```json
{
  "namespace": ["documents", "user123"],
  "key": "report1",
  "value": {"...": "..."},
  "created_at": "2026-08-05T12:00:00+00:00",
  "updated_at": "2026-08-05T12:00:00+00:00"
}
```

`created_at`/`updated_at` are stored as `.isoformat()` strings deliberately —
`Item.__init__` already accepts an ISO string directly
(`datetime.fromisoformat(...)` if `isinstance(created_at, str)`), so
`Item(**json.loads(raw))` reconstructs the item with no extra parsing step
on our part. `created_at` is preserved across overwrites (set once, on
first insert); `updated_at` is refreshed on every `PutOp`.

## Op → Redis commands

| Op | Commands |
|---|---|
| `GetOp` (possibly many, batched) | Build `store:item:{ns}:{key_enc}` for every op in the batch (regardless of namespace) and issue **one `MGET`** across all of them; map results back to each op's index. `refresh_ttl` → `EXPIRE` per hit if the item has a TTL. |
| `PutOp`, `value is not None` | `SET store:item:{ns}:{key_enc} <json>` (+ `EXPIRE` if `ttl` given) → `ZADD store:ns_keys:{ns} <created_at_epoch> <key>` → `ZADD store:namespaces 0 {ns}` (idempotent, always safe to re-issue). |
| `PutOp`, `value is None` (delete) | `DEL store:item:{ns}:{key_enc}` → `ZREM store:ns_keys:{ns} <key>` → if `ZCARD store:ns_keys:{ns} == 0`, `ZREM store:namespaces {ns}` to retire the now-empty namespace. |
| `SearchOp` | Resolve candidate namespaces (see below) → `ZRANGE store:ns_keys:{ns} 0 -1` per candidate to get item keys → build all `store:item:...` keys → **one `MGET`** across every candidate namespace's items → `json.loads` each hit → apply `filter` client-side ($eq/$ne/$gt/$gte/$lt/$lte per value field) → sort by `(created_at, namespace, key)` for deterministic pagination → slice by `offset`/`limit`. |
| `ListNamespacesOp` | See algorithm below. |

All of the above ops within a single `batch()`/`abatch()` call are issued
through **one `redis.pipeline()`** (or `.multi()` if atomicity across the
batch is desired) — one HTTP round trip regardless of how many ops or
namespaces are touched, mirroring how `AsyncRedisStore.abatch` gathers
per-type handlers concurrently, except here it's a single REST call instead
of N concurrent ones.

## `list_namespaces`: prefix and suffix matching

Source of truth is the `store:namespaces` ZSET (member = full `ns` string,
namespace count is expected to be orders of magnitude smaller than item
count — the ZSET is a compact index, not a copy of the data).

**Prefix condition** (`MatchCondition(match_type="prefix", path=...)`),
no wildcards in `path`:

```
prefix_str = ".".join(path)
candidates = ZRANGE store:namespaces "[{prefix_str}" "[{prefix_str}\xff" BYLEX
# then, in Python, keep only:
candidates = [m for m in candidates if m == prefix_str or m.startswith(prefix_str + ".")]
```

The `ZRANGEBYLEX` call is a *pre-filter*, not the final answer — it can
over-match siblings that share a string prefix (`"documents2"` when
`prefix_str="documents"`), which the `startswith(prefix_str + ".")` check
(requiring the separator, not just the substring) removes. This bounds the
Redis-side work to a contiguous lexicographic range instead of scanning
every namespace.

**Prefix condition with a `"*"` wildcard segment** (e.g.
`("cache", "*", "v1")`): only the literal segments *before* the first `*`
can narrow the `ZRANGEBYLEX` range (here, just `"cache"`). After that
coarser pre-filter, do a full positional comparison client-side: namespace
tuple must have at least `len(path)` segments, and each `path[i]` must
either be `"*"` or equal `namespace[i]`.

**Suffix condition**: a forward-sorted ZSET gives no efficient range query
for "ends with X" (`ZRANGEBYLEX` only helps with prefixes). Implementation:
`ZRANGE store:namespaces 0 -1` (full scan of the namespace index — bounded
by namespace count, not item count) and filter client-side by comparing
`path` against the *trailing* segments of each namespace tuple, same `"*"`
wildcard rule as above. This is the one place the design accepts an O(namespace
count) scan; a reverse-namespace ZSET (`store:namespaces_rev`, member =
labels joined in reverse order) would make suffix queries `ZRANGEBYLEX`-able
too at the cost of double write amplification on every namespace
transition — noted here as a future optimization, not built now since
suffix queries are the less common case and namespace cardinality is
expected to stay small.

**Combining multiple `match_conditions`**: the docstring example ("start
with `docs` **and** end with `draft`") confirms AND semantics — intersect
the candidate sets from each condition.

**`max_depth`, dedup, pagination** (matches the RedisStore reference
pattern exactly): truncate each surviving namespace tuple to
`ns[:max_depth]`, dedup through a Python `set`, `sorted(...)`, then slice
`[offset : offset + limit]`.

## `search()`'s `namespace_prefix` resolution

`SearchOp.namespace_prefix` is a single plain tuple (no `MatchCondition`,
no wildcards, no suffix option) — simpler than `list_namespaces`:

- `namespace_prefix == ()` → "search entire store" (per `BaseStore.search`
  docstring) → candidates = full `ZRANGE store:namespaces 0 -1`.
- otherwise → same `ZRANGEBYLEX` pre-filter + `startswith(prefix + ".")`
  exact check used for `list_namespaces`' prefix condition.

## Semantic `query` search (Upstash Redis Search)

Enabled by passing `index=UpstashIndexConfig(...)`. `setup()` creates one
Redis Search index over the existing item keys:

```
SEARCH.CREATE langgraph_store ON STRING PREFIX 1 store:item: EXISTSOK
  SCHEMA search_text HYBRID ns_prefixes KEYWORD
```

- The item envelope is already a JSON string, so a `STRING` index reads it
  directly and stays in sync on every `SET`/`DEL`/expiry; no extra keys.
- On `PutOp`, the texts at the configured `fields` (LangGraph's
  `get_text_at_path`) go into `search_text`, and every namespace prefix
  (`["docs", "docs.u1"]`) into `ns_prefixes`. Items without `search_text`
  (`index=False`, or written without an index config) are not in the
  semantic results.
- `search_text` is a `HYBRID` field: Redis Search embeds it server-side.
- A `SearchOp` with `query` runs
  `SEARCH.QUERY langgraph_store '{"$ann": {"field": "search_text", "query": ..., "filter": {"ns_prefixes": {"$eq": "<prefix>"}}}}' LIMIT n NOCONTENT`
  and then reuses the Phase B `MGET` for the returned keys, keeping the
  similarity order and scores. `$ann` paging is approximate, so it asks for
  `offset + limit` results and slices client-side. `filter` stays
  client-side, so with a filter it over-fetches (×10, capped at 1000).
- A missing index and zero hits both come back from the client as `[]`, so
  on an empty result the store runs `SEARCH.DESCRIBE` and raises if the
  index does not exist (`setup()` was never run).

## Deferred / out of scope for this doc

- **Custom embedding functions** (`IndexConfig.embed`/`dims`): semantic
  search uses Redis Search's server-side embeddings only.
- **Reverse-namespace index** for `ZRANGEBYLEX`-accelerated suffix queries —
  noted above as a possible follow-up if suffix `list_namespaces` calls
  turn out to be hot.
