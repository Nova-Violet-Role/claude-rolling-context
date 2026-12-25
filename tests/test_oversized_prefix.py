#!/usr/bin/env python3
"""Regression suite for issue #14 — an oversized prefix must not 400 forever.

compress() bounded the kept tail but sent the whole summarized prefix in ONE
request. A resumed session whose raw transcript is far past the summarizer
window (1.5M tokens observed against a 300k trigger) failed every compaction
with "prompt is too long", cooled down 300s, and retried the same oversized
prefix forever.

Now: a summarizer input budget (ROLLING_CONTEXT_SUMMARIZER_MAX_INPUT, default
180000 estimated tokens). A prefix within budget takes the exact old path —
one request, byte-identical. A prefix past budget is summarized in sequential
chunks at _safe_cut boundaries, each chunk rolled into the running summary,
so no summarization request ever exceeds the budget by construction.

Runnable directly, no framework (same style as test_empty_summary.py):

    uv run --no-project python tests/test_oversized_prefix.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "proxy"))
import compressor  # noqa: E402

_fails = 0


def check(label, cond, extra=""):
    global _fails
    if cond:
        print(f"  ok  {label}")
    else:
        _fails += 1
        print(f"  FAIL {label} {extra}")


def sse_text(text):
    events = [
        {"type": "message_start", "message": {"id": "m", "type": "message", "role": "assistant",
                                              "model": "x", "content": [], "stop_reason": None,
                                              "usage": {"input_tokens": 10, "output_tokens": 1}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 5}},
        {"type": "message_stop"},
    ]
    return "".join("event: {}\ndata: {}\n\n".format(e["type"], json.dumps(e)) for e in events).encode()


SUMMARY = "## Active Goal\n- latest\n\n## Timeline\n1. step"


class FakeResponse:
    def __init__(self, body, status=200):
        self.status = status
        self._body = body

    def read(self):
        return self._body


class FakeConn:
    """Fake summarizer endpoint. Records parsed request bodies; rejects any
    request whose conversation chars exceed char_limit with the real API's
    'prompt is too long' 400; optional fail_once_at fails request N (1-based)
    with a 500 exactly once."""
    sent = []
    char_limit = None
    fail_once_at = None
    _failed = False
    flattened = False

    def __init__(self, *a, **k):
        self._body = None

    def request(self, method, path, body=None, headers=None):
        self._body = json.loads(body)
        FakeConn.sent.append(self._body)

    def getresponse(self):
        n = len(FakeConn.sent)
        if FakeConn.fail_once_at == n and not FakeConn._failed:
            FakeConn._failed = True
            return FakeResponse(b'{"error":"boom"}', status=500)
        if FakeConn.char_limit is not None:
            chars = request_convo_chars(self._body)
            if chars > FakeConn.char_limit:
                err = json.dumps({"type": "error", "error": {
                    "type": "invalid_request_error",
                    "message": f"prompt is too long: {chars} tokens > {FakeConn.char_limit} maximum"}}).encode()
                return FakeResponse(err, status=400)
        if FakeConn.flattened:
            return FakeResponse(json.dumps(
                {"content": [{"type": "text", "text": SUMMARY}]}).encode())
        return FakeResponse(sse_text(SUMMARY))

    def close(self):
        pass


def request_convo_chars(body):
    """Chars of conversation content in a request body, excluding a trailing
    compact/summarize prompt message."""
    msgs = body.get("messages") or []
    if msgs:
        last = msgs[-1].get("content", "")
        if isinstance(last, str) and (compressor.COMPACTION_MARKER in last
                                      or "CONVERSATION TO COMPRESS" in last):
            # Native: prompt rides alone; flattened: conversation is inside it,
            # so for flattened count the whole prompt.
            if "CONVERSATION TO COMPRESS" in last:
                return len(last)
            msgs = msgs[:-1]
    return compressor.RollingCompressor()._count_chars(msgs)


def install_fake(native=True, char_limit=None, fail_once_at=None, flattened=False):
    FakeConn.sent = []
    FakeConn.char_limit = char_limit
    FakeConn.fail_once_at = fail_once_at
    FakeConn._failed = False
    FakeConn.flattened = flattened
    compressor._summarizer_conn = lambda timeout=600: FakeConn()
    compressor.SUMMARIZER_BASE_URL = "https://api.anthropic.com"
    compressor.NATIVE_MODE = native
    compressor.NATIVE_FALLBACK = False


def plain_messages(n, chars, marker="m"):
    msgs = []
    for i in range(n):
        role = "user" if i % 2 == 0 else "assistant"
        msgs.append({"role": role, "content": f"{marker}{i} " + ("x" * chars)})
    return msgs


def payload_for(messages):
    return {"model": "claude-sonnet-5", "messages": messages,
            "system": [{"type": "text", "text": "sys"}],
            "tools": [{"name": "Bash", "description": "run", "input_schema": {"type": "object"}}]}


SCALE = 0.25  # tests apportion real tokens at 1 per 4 counted chars


def real_tokens(rc, messages):
    return max(1, int(rc._count_chars(messages) * SCALE))


def request_est_tokens(body):
    convo = request_convo_chars(body)
    return convo * SCALE + len(compressor.NATIVE_COMPACT_PROMPT) * SCALE


def message_texts(msgs):
    out = []
    for m in msgs:
        c = m.get("content", "")
        if isinstance(c, str):
            out.append(c)
        else:
            out.append("".join(b.get("text", "") for b in c if isinstance(b, dict)))
    return out


def chunk_texts_from_requests(bodies):
    """Reconstruct chunk contents from recorded native requests: first
    request is the plain clone, later ones carry [summary, ack] before
    their chunk; the prompt rides last in every request."""
    texts = []
    for body in bodies:
        convo = list(body["messages"][:-1])
        if convo and isinstance(convo[0].get("content"), str) \
                and compressor.SUMMARY_MARKER in convo[0]["content"]:
            convo = convo[2:]
        texts.extend(message_texts(convo))
    return texts


def test_oversized_native():
    print(" oversized prefix, native: chunked, every request within budget")
    install_fake(native=True)
    rc = compressor.RollingCompressor(trigger_tokens=300_000, target_tokens=500)
    rc.summarizer_max_input = 1_000
    prefix = plain_messages(40, 400)
    messages = prefix + [
        {"role": "user", "content": "verbatim tail request"},
        {"role": "assistant", "content": "verbatim tail reply"},
        {"role": "user", "content": "tail two"},
        {"role": "assistant", "content": "tail reply two"},
    ]
    out = rc.compress(messages, {}, real_token_count=real_tokens(rc, messages),
                      payload=payload_for(messages))
    check("compression succeeds", out is not None)
    check("more than one summarization request", len(FakeConn.sent) > 1, f"sent={len(FakeConn.sent)}")
    sizes = [request_est_tokens(b) for b in FakeConn.sent]
    check("every request within budget (estimated)",
          all(s <= 1_100 for s in sizes), f"sizes={[round(s) for s in sizes]}")
    check("final list is summary, ack, verbatim tail",
          out[0]["role"] == "user" and compressor.SUMMARY_MARKER in out[0]["content"]
          and out[1]["role"] == "assistant"
          and out[-1]["content"] == "tail reply two", str(out[:2]))
    check("tool_choice none on every request",
          all(b.get("tool_choice") == {"type": "none"} for b in FakeConn.sent))
    # Conservation, the ported plan_flatten theorem as observed at the mock:
    # the chunks sent cover the summarized prefix exactly, in order.
    cut = len(messages) - (len(out) - 2)
    check("chunks cover the prefix exactly, in order",
          chunk_texts_from_requests(FakeConn.sent) == message_texts(messages[:cut]),
          f"cut={cut}")


def test_fast_path_unchanged():
    print(" within budget: exactly the pre-fix single request")
    install_fake(native=True)
    rc = compressor.RollingCompressor(trigger_tokens=300_000, target_tokens=500)
    rc.summarizer_max_input = 180_000
    messages = plain_messages(12, 300) + [
        {"role": "user", "content": "tail request"},
        {"role": "assistant", "content": "tail reply"},
        {"role": "user", "content": "tail two"},
        {"role": "assistant", "content": "tail reply two"},
    ]
    payload = payload_for(messages)
    out = rc.compress(messages, {}, real_token_count=real_tokens(rc, messages),
                      payload=payload)
    check("compression succeeds", out is not None)
    check("exactly one summarization request", len(FakeConn.sent) == 1,
          f"sent={len(FakeConn.sent)}")
    cut = len(messages) - (len(out) - 2)
    import copy as _copy
    expected_convo = _copy.deepcopy(messages[:cut])
    last = _copy.deepcopy(expected_convo[-1])
    last["content"] = [{"type": "text", "text": last["content"],
                        "cache_control": {"type": "ephemeral"}}]
    expected_convo[-1] = last
    expected = {
        "model": "claude-sonnet-5",
        "max_tokens": 16000,
        "stream": True,
        "messages": expected_convo + [
            {"role": "user", "content": compressor.NATIVE_COMPACT_PROMPT}],
        "system": payload["system"],
        "tools": payload["tools"],
        "tool_choice": {"type": "none"},
    }
    check("request body identical to the pre-fix clone",
          FakeConn.sent[0] == expected,
          f"keys={sorted(FakeConn.sent[0])} vs {sorted(expected)}")


def test_tool_pairing():
    print(" tool pairing: no chunk splits a tool_use from its tool_result")
    install_fake(native=True)
    rc = compressor.RollingCompressor(trigger_tokens=300_000, target_tokens=500)
    rc.summarizer_max_input = 1_000
    messages = []
    for i in range(24):
        messages.append({"role": "user", "content": f"step {i} " + "u" * 200})
        messages.append({"role": "assistant", "content": [
            {"type": "tool_use", "id": f"t{i}", "name": "Bash",
             "input": {"command": "x" * 100}}]})
        messages.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": f"t{i}",
             "content": "r" * 300}]})
        messages.append({"role": "assistant", "content": f"done {i} " + "a" * 100})
    messages += [
        {"role": "user", "content": "tail request"},
        {"role": "assistant", "content": "tail reply"},
        {"role": "user", "content": "tail two"},
        {"role": "assistant", "content": "tail reply two"},
    ]
    out = rc.compress(messages, {}, real_token_count=real_tokens(rc, messages),
                      payload=payload_for(messages))
    check("compression succeeds", out is not None)
    check("chunked (more than one request)", len(FakeConn.sent) > 1)
    starts_clean = True
    pairs_kept = True
    for body in FakeConn.sent:
        convo = list(body["messages"][:-1])
        if convo and isinstance(convo[0].get("content"), str) \
                and compressor.SUMMARY_MARKER in convo[0]["content"]:
            convo = convo[2:]
        if convo and rc._has_tool_result(convo[0]):
            starts_clean = False
        for j, m in enumerate(convo):
            if rc._has_tool_use(m):
                if j + 1 >= len(convo) or not rc._has_tool_result(convo[j + 1]):
                    pairs_kept = False
    check("no chunk begins with a tool_result", starts_clean)
    check("every tool_use keeps its tool_result in the same request", pairs_kept)


def test_single_giant_message():
    print(" single giant message: middle-truncated, never dropped whole")
    install_fake(native=True)
    rc = compressor.RollingCompressor(trigger_tokens=300_000, target_tokens=500)
    rc.summarizer_max_input = 1_000
    giant = "HEAD-" + ("g" * 60_000) + "-TAIL"
    messages = [
        {"role": "user", "content": "run the thing"},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "t0", "name": "Bash", "input": {"command": "go"}}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t0", "content": giant}]},
        {"role": "assistant", "content": "saw it"},
    ] + plain_messages(20, 300, marker="p") + [
        {"role": "user", "content": "tail request"},
        {"role": "assistant", "content": "tail reply"},
        {"role": "user", "content": "tail two"},
        {"role": "assistant", "content": "tail reply two"},
    ]
    out = rc.compress(messages, {}, real_token_count=real_tokens(rc, messages),
                      payload=payload_for(messages))
    check("compression succeeds", out is not None)
    sent_text = json.dumps(FakeConn.sent)
    check("truncation marker on the wire", "truncated" in sent_text
          and "summarizer budget" in sent_text)
    check("head and tail of the giant kept", "HEAD-" in sent_text and "-TAIL" in sent_text)
    check("original conversation untouched",
          messages[2]["content"][0]["content"] == giant)
    sizes = [request_est_tokens(b) for b in FakeConn.sent]
    check("every request within budget (estimated)",
          all(s <= 1_100 for s in sizes), f"sizes={[round(s) for s in sizes]}")


def test_failure_mid_merge_uses_cache():
    print(" failure mid-merge: retry reuses finished chunks from cache")
    messages = plain_messages(40, 400) + [
        {"role": "user", "content": "tail request"},
        {"role": "assistant", "content": "tail reply"},
        {"role": "user", "content": "tail two"},
        {"role": "assistant", "content": "tail reply two"},
    ]
    install_fake(native=True, fail_once_at=2)
    rc = compressor.RollingCompressor(trigger_tokens=300_000, target_tokens=500)
    rc.summarizer_max_input = 1_000
    raised = False
    try:
        rc.compress(messages, {}, real_token_count=real_tokens(rc, messages),
                    payload=payload_for(messages))
    except RuntimeError:
        raised = True
    check("first attempt raises on the failed chunk", raised)
    first_sent = list(FakeConn.sent)
    check("first attempt got past chunk 1", len(first_sent) >= 2)
    # Same compressor instance: the in-process chunk cache persists, as it
    # does for server.py's module-level compressor across a cooldown retry.
    install_fake(native=True)
    out = rc.compress(messages, {}, real_token_count=real_tokens(rc, messages),
                      payload=payload_for(messages))
    check("retry succeeds", out is not None)
    first_chunk_body = json.dumps(first_sent[0], sort_keys=True)
    check("chunk 1 not re-requested on retry",
          all(json.dumps(b, sort_keys=True) != first_chunk_body for b in FakeConn.sent),
          f"retry sent={len(FakeConn.sent)}")


def test_prompt_too_long_splits_chunk():
    print(" endpoint limit below budget: chunk splits, no failure escapes")
    install_fake(native=True, char_limit=1_200)
    rc = compressor.RollingCompressor(trigger_tokens=300_000, target_tokens=500)
    rc.summarizer_max_input = 1_000
    messages = plain_messages(40, 400) + [
        {"role": "user", "content": "tail request"},
        {"role": "assistant", "content": "tail reply"},
        {"role": "user", "content": "tail two"},
        {"role": "assistant", "content": "tail reply two"},
    ]
    out = rc.compress(messages, {}, real_token_count=real_tokens(rc, messages),
                      payload=payload_for(messages))
    check("compression succeeds despite the smaller endpoint limit", out is not None)
    check("splitting produced more requests than unsplit planning",
          len(FakeConn.sent) > 4, f"sent={len(FakeConn.sent)}")


def test_flattened_oversized():
    print(" flattened mode oversized: rolling merge through existing section")
    install_fake(native=False, flattened=True)
    rc = compressor.RollingCompressor(trigger_tokens=300_000, target_tokens=500)
    rc.summarizer_max_input = 1_000
    messages = plain_messages(40, 400) + [
        {"role": "user", "content": "tail request"},
        {"role": "assistant", "content": "tail reply"},
        {"role": "user", "content": "tail two"},
        {"role": "assistant", "content": "tail reply two"},
    ]
    out = rc.compress(messages, {}, real_token_count=real_tokens(rc, messages),
                      payload=payload_for(messages))
    check("compression succeeds", out is not None)
    check("more than one summarization request", len(FakeConn.sent) > 1,
          f"sent={len(FakeConn.sent)}")
    later = FakeConn.sent[1]["messages"][0]["content"]
    check("later chunks carry the existing-summary section",
          "EXISTING ROLLING SUMMARY" in later and "extend the timeline" in later)
    check("final list is summary, ack, tail",
          compressor.SUMMARY_MARKER in out[0]["content"]
          and out[-1]["content"] == "tail reply two")


def test_existing_summary_integration():
    print(" existing summary: carried into the chunked merge verbatim first")
    install_fake(native=True)
    rc = compressor.RollingCompressor(trigger_tokens=300_000, target_tokens=500)
    rc.summarizer_max_input = 1_000
    detail = "PINNED-DETAIL-42 the flux capacitor lives in src/flux.py"
    prior = rc._summary_messages(f"## Timeline\n1. earlier work\n{detail}")
    messages = prior + plain_messages(40, 400) + [
        {"role": "user", "content": "tail request"},
        {"role": "assistant", "content": "tail reply"},
        {"role": "user", "content": "tail two"},
        {"role": "assistant", "content": "tail reply two"},
    ]
    out = rc.compress(messages, {}, real_token_count=real_tokens(rc, messages),
                      payload=payload_for(messages))
    check("compression succeeds", out is not None)
    first = FakeConn.sent[0]
    check("first request opens with the existing summary message verbatim",
          first["messages"][0] == prior[0])
    check("detail reaches the summarizer", detail in json.dumps(first))
    check("exactly one summary block in the result",
          out[0]["content"].count(compressor.SUMMARY_MARKER) == 1)


def test_chunk_cache_thread_safety():
    print(" chunk cache under concurrent compactions: no errors, cap held")
    import threading
    rc = compressor.RollingCompressor()
    errors = []

    def work(n):
        try:
            for i in range(4000):
                k = f"k{(i + n) % 40}"
                rc._chunk_cache_put(k, "s" * 10)
                rc._chunk_cache_get(k)
                rc._chunk_cache_get(f"k{i % 40}")
        except Exception as e:  # noqa: BLE001 - collected and asserted below
            errors.append(f"{type(e).__name__}: {e}")

    threads = [threading.Thread(target=work, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    check("no errors across 8 threads x 4000 operations", not errors, str(errors[:3]))
    check("cache never grows past its cap",
          len(rc._chunk_cache) <= compressor.CHUNK_CACHE_MAX,
          f"size={len(rc._chunk_cache)}")


def main():
    print("issue #14: oversized prefix")
    test_oversized_native()
    test_chunk_cache_thread_safety()
    test_fast_path_unchanged()
    test_tool_pairing()
    test_single_giant_message()
    test_failure_mid_merge_uses_cache()
    test_prompt_too_long_splits_chunk()
    test_flattened_oversized()
    test_existing_summary_integration()
    if _fails:
        print(f"\n{_fails} FAILED")
        sys.exit(1)
    print("\nall passed")


if __name__ == "__main__":
    main()
