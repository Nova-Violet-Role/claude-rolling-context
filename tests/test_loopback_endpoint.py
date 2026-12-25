#!/usr/bin/env python3
"""Regression suite for issue #16 — a user's own loopback proxy must keep working.

The reporter runs their own plain-HTTP loopback endpoint via
ANTHROPIC_BASE_URL=http://127.0.0.1:20128/v1. wire_env treated only
non-loopback base URLs as custom endpoints, so it overwrote
ROLLING_CONTEXT_UPSTREAM with api.anthropic.com, claimed HTTPS_PROXY for
the MITM front-end (which accepts only CONNECT), and the user's working
setup died with ECONNRESET.

Now a plain-HTTP loopback endpoint on a foreign port is chained in
plaintext, the only shape that can work (there is no TLS for the MITM to
terminate): Claude Code's base URL is repointed at the rolling core with
the original path preserved, the original base becomes
ROLLING_CONTEXT_UPSTREAM verbatim, and the original is saved so unwire
restores it byte for byte. The core forwards a request path that already
carries the upstream prefix unchanged (no doubled /v1), and recognizes
message requests under a path prefix.

Runnable directly, no framework:

    uv run --no-project python tests/test_loopback_endpoint.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "proxy"))
import server  # noqa: E402
import wire  # noqa: E402

CA = "/x/proxy-ca/ca-cert.pem"
PORTS = {
    "ROLLING_CONTEXT_PORT": "5588",
    "ROLLING_CONTEXT_MITM_PORT": "5590",
    "PII_PROXY_PORT": "5599",
    "PII_PROXY_MITM_PORT": "5601",
}
ORIGINAL = "http://127.0.0.1:20128/v1"

_fails = 0


def check(label, cond, extra=""):
    global _fails
    if cond:
        print(f"  ok  {label}")
    else:
        _fails += 1
        print(f"  FAIL {label} {extra}")


def w(name, env):
    wire.wire_env(name, env, CA)
    return env


def u(name, env):
    wire.unwire_env(name, env, CA)
    return env


def reporter_env(**extra):
    env = dict(PORTS)
    env.update({"ANTHROPIC_BASE_URL": ORIGINAL, "ANTHROPIC_AUTH_TOKEN": "sk-x"})
    env.update(extra)
    return env


def test_reporter_wiring():
    print(" reporter's loopback proxy is chained, not overwritten")
    e = w("rolling-context", reporter_env())
    check("base repointed at rolling core with path preserved",
          e.get("ANTHROPIC_BASE_URL") == "http://127.0.0.1:5588/v1", e.get("ANTHROPIC_BASE_URL"))
    check("original endpoint is the upstream verbatim",
          e.get("ROLLING_CONTEXT_UPSTREAM") == ORIGINAL, e.get("ROLLING_CONTEXT_UPSTREAM"))
    check("original saved for unwire",
          e.get("PROXY_ORIGINAL_ANTHROPIC_BASE_URL") == ORIGINAL)
    check("HTTPS_PROXY not claimed (plaintext chain needs no MITM)",
          "HTTPS_PROXY" not in e, e.get("HTTPS_PROXY"))


def test_idempotent_and_unwire():
    print(" re-wire is idempotent, unwire restores the user's exact setup")
    e = reporter_env()
    w("rolling-context", e)
    snapshot = dict(e)
    w("rolling-context", e)
    check("second wire changes nothing", e == snapshot, e)
    u("rolling-context", e)
    check("base URL restored", e.get("ANTHROPIC_BASE_URL") == ORIGINAL)
    check("saved original removed", "PROXY_ORIGINAL_ANTHROPIC_BASE_URL" not in e)
    check("upstream key removed", "ROLLING_CONTEXT_UPSTREAM" not in e)
    check("no HTTPS_PROXY left behind", "HTTPS_PROXY" not in e)
    check("user's other keys untouched", e.get("ANTHROPIC_AUTH_TOKEN") == "sk-x")


def test_loopback_without_path():
    print(" loopback endpoint without a path (Ollama-shaped)")
    e = w("rolling-context", reporter_env(ANTHROPIC_BASE_URL="http://localhost:11434"))
    check("base repointed at core root",
          e.get("ANTHROPIC_BASE_URL") == "http://127.0.0.1:5588", e.get("ANTHROPIC_BASE_URL"))
    check("upstream is the original", e.get("ROLLING_CONTEXT_UPSTREAM") == "http://localhost:11434")


def test_sibling_does_not_break_local_mode():
    print(" sibling wiring leaves a local-endpoint chain alone")
    e = reporter_env()
    w("rolling-context", e)
    snapshot = dict(e)
    w("pii-proxy", e)
    check("chain untouched by sibling", e == snapshot, e)


def test_stale_saved_original_does_not_wedge_wiring():
    print(" hand-edited base after wiring: stale saved key drops, rewiring works")
    e = reporter_env()
    w("rolling-context", e)
    e["ANTHROPIC_BASE_URL"] = "http://127.0.0.1:9999/v1"  # user moved their proxy
    w("rolling-context", e)
    check("new endpoint chained instead of wedged",
          e.get("ANTHROPIC_BASE_URL") == "http://127.0.0.1:5588/v1",
          e.get("ANTHROPIC_BASE_URL"))
    check("saved original now the new endpoint",
          e.get("PROXY_ORIGINAL_ANTHROPIC_BASE_URL") == "http://127.0.0.1:9999/v1")
    check("upstream follows the new endpoint",
          e.get("ROLLING_CONTEXT_UPSTREAM") == "http://127.0.0.1:9999/v1")


def test_external_proxy_still_left_alone():
    print(" external corporate HTTPS_PROXY still wins over local mode")
    e = reporter_env(HTTPS_PROXY="http://corp:8080")
    w("rolling-context", e)
    check("corporate proxy kept", e.get("HTTPS_PROXY") == "http://corp:8080")
    check("user base unchanged", e.get("ANTHROPIC_BASE_URL") == ORIGINAL)
    check("no local mode saved", "PROXY_ORIGINAL_ANTHROPIC_BASE_URL" not in e)


def test_stale_own_base_unchanged():
    print(" stale base pointing at our own core is still just dropped")
    e = w("rolling-context", dict(PORTS, ANTHROPIC_BASE_URL="http://127.0.0.1:5588"))
    check("base removed", "ANTHROPIC_BASE_URL" not in e)
    check("MITM path as before", e.get("HTTPS_PROXY") == "http://127.0.0.1:5590",
          e.get("HTTPS_PROXY"))
    check("no local mode saved", "PROXY_ORIGINAL_ANTHROPIC_BASE_URL" not in e)


def test_forwarding_paths():
    print(" core forwarding never doubles the upstream path prefix")
    saved = server.UPSTREAM_PATH
    try:
        server.UPSTREAM_PATH = "/v1"
        check("already-prefixed path forwarded unchanged",
              server._upstream_path_for("/v1/messages") == "/v1/messages")
        check("bare path gets the prefix",
              server._upstream_path_for("/messages") == "/v1/messages")
        check("query string survives dedup",
              server._upstream_path_for("/v1/messages?beta=1") == "/v1/messages?beta=1")
        server.UPSTREAM_PATH = "/api"
        check("gateway prefix added once",
              server._upstream_path_for("/v1/messages") == "/api/v1/messages")
        server.UPSTREAM_PATH = ""
        check("no prefix: path unchanged",
              server._upstream_path_for("/v1/messages") == "/v1/messages")
    finally:
        server.UPSTREAM_PATH = saved


def test_messages_route_under_prefix():
    print(" message requests are recognized under a path prefix")
    check("plain", server._is_messages_path("/v1/messages"))
    check("prefixed", server._is_messages_path("/v1/v1/messages"))
    check("gateway prefixed", server._is_messages_path("/api/anthropic/v1/messages"))
    check("with query", server._is_messages_path("/v1/messages?beta=1"))
    check("other routes are not messages", not server._is_messages_path("/v1/models"))
    check("health is not messages", not server._is_messages_path("/health"))


def main():
    print("issue #16: loopback plain-HTTP endpoint")
    test_reporter_wiring()
    test_idempotent_and_unwire()
    test_loopback_without_path()
    test_sibling_does_not_break_local_mode()
    test_stale_saved_original_does_not_wedge_wiring()
    test_external_proxy_still_left_alone()
    test_stale_own_base_unchanged()
    test_forwarding_paths()
    test_messages_route_under_prefix()
    if _fails:
        print(f"\n{_fails} FAILED")
        sys.exit(1)
    print("\nall passed")


if __name__ == "__main__":
    main()
