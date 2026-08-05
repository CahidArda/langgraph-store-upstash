"""Introspect the REAL installed upstash-redis client and confirm every
method (and every keyword argument) that langgraph_store_upstash actually
calls really exists on it -- not "it imported fine", actual signature
inspection against the installed package.

This matters because the store code was written against source fetched
from GitHub's `main` branch; the installed release (checked via `pip show
upstash-redis`) could be a different version with a renamed/removed method
or a changed keyword argument, and an import succeeding proves nothing
about whether a specific call signature still matches.

Run: .venv/Scripts/python .smoke/verify_client_surface.py
"""
from __future__ import annotations

import inspect
import sys

import upstash_redis
from upstash_redis import Redis
from upstash_redis.asyncio import Redis as AsyncRedis

print(f"upstash-redis version: {getattr(upstash_redis, '__version__', '?')}")
print(f"upstash-redis location: {upstash_redis.__file__}")
print()

# Exact inventory of every client/pipeline call our code makes, extracted
# by hand from a grep of __init__.py and aio.py (see conversation) --
# (method_name, positional_arg_count_or_"variadic", required_kwargs)
CALL_INVENTORY: list[tuple[str, str, tuple[str, ...]]] = [
    ("pipeline", "0", ()),
    ("mget", "variadic", ()),
    ("delete", "1", ()),
    ("zrem", "2", ()),  # key, member (zrem also accepts *members, we pass exactly one)
    ("set", "2", ()),  # key, value  (no ttl)
    ("set", "2", ("ex",)),  # key, value, ex=seconds
    ("zadd", "2", ()),  # key, {member: score}
    ("zrange", "3", ("sortby",)),  # key, lo, hi, sortby="BYLEX"
    ("expire", "2", ()),  # key, seconds
    ("exec", "0", ()),  # pipeline only
]


def real_url_token() -> tuple[str, str]:
    # No network call happens on construction (verified by reading
    # client.py: __init__ only builds headers), so dummy values are fine
    # for a pure introspection pass.
    return "https://example.upstash.io", "dummy-token"


def check_object(label: str, obj: object, methods_to_check: set[str]) -> list[str]:
    problems = []
    for name in sorted(methods_to_check):
        if not hasattr(obj, name):
            problems.append(f"[{label}] MISSING METHOD: {name!r} not found on {type(obj).__name__}")
            continue
        member = getattr(obj, name)
        if not callable(member):
            problems.append(f"[{label}] NOT CALLABLE: {name!r} on {type(obj).__name__} is {type(member)}")
    return problems


def check_signature(label: str, obj: object, method: str, kwargs: tuple[str, ...]) -> list[str]:
    problems = []
    if not hasattr(obj, method):
        return problems  # already reported by check_object
    fn = getattr(obj, method)
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError) as e:
        problems.append(f"[{label}] Could not introspect signature of {method!r}: {e}")
        return problems

    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    for kw in kwargs:
        if kw not in params and not has_var_kw:
            problems.append(
                f"[{label}] {method}(): keyword {kw!r} not in signature {sig} "
                f"(and no **kwargs catch-all)"
            )
    return problems


def main() -> int:
    url, token = real_url_token()

    sync_client = Redis(url=url, token=token)
    async_client = AsyncRedis(url=url, token=token)
    sync_pipe = sync_client.pipeline()
    async_pipe = async_client.pipeline()

    all_problems: list[str] = []

    targets = [
        ("Redis (sync client)", sync_client),
        ("Redis.pipeline() (sync)", sync_pipe),
        ("asyncio.Redis (async client)", async_client),
        ("asyncio.Redis.pipeline() (async)", async_pipe),
    ]

    methods_used = {name for name, _, _ in CALL_INVENTORY}
    # 'exec' only exists on pipelines, not the bare client; conversely
    # 'pipeline' is only ever called on the bare client in our code, never
    # on a Pipeline object -- check per-target sets accordingly.
    client_methods = methods_used - {"exec"}
    pipe_methods = methods_used - {"pipeline"}

    for label, obj in targets:
        is_pipe = "pipeline" in label.lower() and "()" in label
        wanted = pipe_methods if is_pipe else client_methods
        all_problems += check_object(label, obj, wanted)

    for label, obj in targets:
        is_pipe = "pipeline" in label.lower() and "()" in label
        for method, _arity, kwargs in CALL_INVENTORY:
            if method == "exec" and not is_pipe:
                continue
            if kwargs:
                all_problems += check_signature(label, obj, method, kwargs)

    # Also check the actual real signatures we rely on match what our code
    # passes positionally, by printing them for manual/automated diffing.
    print("--- Live signatures for every method we call ---")
    for method, _arity, _kwargs in CALL_INVENTORY:
        for label, obj in [("sync", sync_client if method != "exec" else sync_pipe),
                            ("async", async_client if method != "exec" else async_pipe)]:
            if hasattr(obj, method):
                try:
                    sig = inspect.signature(getattr(obj, method))
                except (TypeError, ValueError):
                    sig = "<uninspectable>"
                print(f"  {label:5s} {method}{sig}")
    print()

    # Finally, exercise our own package's constructors for real (no network
    # I/O happens here per client.py, so this is safe).
    print("--- Constructing UpstashStore / AsyncUpstashStore for real ---")
    try:
        from langgraph_store_upstash import UpstashStore
        from langgraph_store_upstash.aio import AsyncUpstashStore

        store = UpstashStore(url=url, token=token)
        astore = AsyncUpstashStore(url=url, token=token)
        assert isinstance(store._redis, Redis)
        assert isinstance(astore._redis, AsyncRedis)
        # Build (but don't exec) a real pipeline through our own code path.
        p = store._redis.pipeline()
        p.mget("k1", "k2")
        p.set("k3", "v3", ex=60)
        p.zadd("z1", {"m1": 0})
        p.zrange("z1", "-", "+", sortby="BYLEX")
        p.zrem("z1", "m1")
        p.expire("k3", 60)
        p.delete("k3")

        ap = astore._redis.pipeline()
        ap.mget("k1", "k2")
        ap.set("k3", "v3", ex=60)
        ap.zadd("z1", {"m1": 0})
        ap.zrange("z1", "-", "+", sortby="BYLEX")
        ap.zrem("z1", "m1")
        ap.expire("k3", 60)
        ap.delete("k3")

        print("  OK: UpstashStore/AsyncUpstashStore constructed, sync AND async pipelines built with our exact call shapes.")
    except Exception as e:  # noqa: BLE001
        all_problems.append(f"[construction] {type(e).__name__}: {e}")

    print()
    if all_problems:
        print(f"=== {len(all_problems)} MISMATCH(ES) FOUND ===")
        for p in all_problems:
            print(" -", p)
        return 1

    print("=== NO MISMATCHES: every method/kwarg we call exists on the installed client. ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
