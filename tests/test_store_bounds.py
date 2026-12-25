#!/usr/bin/env python3
"""Regression suite for issue #18 — the compression store must be bounded.

CompressionStore._compressions only grew: entries left only on the failure
path or when a compression stopped helping, so a long-running shared proxy
accumulated every compression it ever made (reporter: 1.5 GB RSS watchdog
restarts roughly daily). Each entry also kept _debug_messages, a full copy
of the summarized messages, read only under DEBUG.

Now: _debug_messages is stored only when DEBUG logging is on, and the store
is capped by ROLLING_CONTEXT_MAX_STORED (default 200) with least-recently
matched eviction: find_match moves its winner to the end of the list, and
add() evicts the first unprotected entry from the front while over cap.
Entries in flight (compression thread running, or a finished result not yet
injected) are never evicted.

Runnable directly, no framework:

    uv run --no-project python tests/test_store_bounds.py
"""
import logging
import os
import sys
import threading

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "proxy"))
import server  # noqa: E402

_fails = 0


def check(label, cond, extra=""):
    global _fails
    if cond:
        print(f"  ok  {label}")
    else:
        _fails += 1
        print(f"  FAIL {label} {extra}")


def finished_entry(store, tag):
    e = store.add()
    e["original_hashes"] = [f"h-{tag}"]
    e["prefix"] = [{"role": "user", "content": f"s-{tag}"}]
    e["in_flight"] = False
    return e


def test_cap_enforced():
    print(" store is capped")
    store = server.CompressionStore(max_stored=5)
    kept = [finished_entry(store, i) for i in range(12)]
    check("never exceeds the cap", len(store.compressions) == 5,
          f"len={len(store.compressions)}")
    check("oldest evicted, newest kept",
          store.compressions == kept[-5:])


def test_match_protects_from_eviction():
    print(" recently matched entries survive eviction (LRU)")
    store = server.CompressionStore(max_stored=3)
    first = finished_entry(store, "first")
    finished_entry(store, "second")
    finished_entry(store, "third")
    best, end = store.find_match(["h-first"], None)
    check("match finds the first entry", best is first and end == 1)
    finished_entry(store, "fourth")
    check("matched entry survives, oldest unmatched goes",
          first in store.compressions
          and all(e["original_hashes"] != ["h-second"] for e in store.compressions),
          f"{[e['original_hashes'] for e in store.compressions]}")


class AliveThread:
    def is_alive(self):
        return True


def test_in_flight_never_evicted():
    print(" in-flight entries are never evicted")
    store = server.CompressionStore(max_stored=2)
    busy = store.add()
    busy["thread"] = AliveThread()
    ready = store.add()
    ready["in_flight"] = False
    ready["pending"] = [{"role": "user", "content": "s"}]
    fin = finished_entry(store, "fin")
    check("store may exceed cap only with protected entries",
          busy in store.compressions and ready in store.compressions)
    check("just-added entry is never its own eviction victim",
          fin in store.compressions and len(store.compressions) == 3,
          f"len={len(store.compressions)}")
    busy["thread"] = None
    busy["in_flight"] = False
    ready["pending"] = None
    finished_entry(store, "newest")
    check("once unprotected, eviction resumes down to the cap",
          len(store.compressions) == 2, f"len={len(store.compressions)}")


class FakeCompressor:
    def compress(self, messages, auth, real_token_count=None, payload=None):
        return ([{"role": "user", "content": "s"},
                 {"role": "assistant", "content": "a"}] + messages[-1:])

    def _count_chars(self, msgs):
        return 2


def test_debug_messages_only_under_debug():
    print(" _debug_messages stored only when DEBUG is on")
    saved_compressor, saved_store = server.compressor, server.store
    saved_level = server.log.level
    try:
        server.compressor = FakeCompressor()
        server.store = server.CompressionStore(max_stored=10)
        messages = [{"role": "user", "content": f"m{i}"} for i in range(6)]
        for level, want in ((logging.INFO, False), (logging.DEBUG, True)):
            server.log.setLevel(level)
            entry = server.store.add()
            server._do_background_compression(entry, list(messages), {})
            check(f"level={logging.getLevelName(level)} stored={want}",
                  ("_debug_messages" in entry) == want)
    finally:
        server.compressor, server.store = saved_compressor, saved_store
        server.log.setLevel(saved_level)


def main():
    print("issue #18: bounded CompressionStore")
    test_cap_enforced()
    test_match_protects_from_eviction()
    test_in_flight_never_evicted()
    test_debug_messages_only_under_debug()
    if _fails:
        print(f"\n{_fails} FAILED")
        sys.exit(1)
    print("\nall passed")


if __name__ == "__main__":
    main()
