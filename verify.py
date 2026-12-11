#!/usr/bin/env python3
"""Runnable end-to-end verification for qwen4-3060 OpenAI server (SSE, stop, multi-turn prefix cache)."""
import json
import sys
import time
import urllib.request

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 18455
BASE = f"http://127.0.0.1:{PORT}"


def test_sse_and_stop():
    req = urllib.request.Request(
        f"{BASE}/v1/chat/completions",
        json.dumps({
            "messages": [{"role": "user", "content": "Liste 3 capitais do Nordeste brasileiro separadas por ponto e virgula."}],
            "max_tokens": 48,
            "enable_thinking": False,
            "stream": True,
            "stop": ["\n"],
        }).encode(),
        {"Content-Type": "application/json"},
    )
    chunks, text, got_done = 0, "", False
    with urllib.request.urlopen(req, timeout=60) as resp:
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                got_done = True
                break
            obj = json.loads(payload)
            chunks += 1
            text += obj["choices"][0].get("delta", {}).get("content", "")
    print(f"[SSE] chunks={chunks} done={got_done} text={text!r}", flush=True)
    assert chunks >= 3 and got_done and len(text) > 5


def test_multiturn_prefix_cache():
    filler = (
        "Relatorio tecnico de manutencao preventiva da subestacao industrial norte: "
        "transformadores, disjuntores, barramentos e sensores termicos inspecionados sem anomalias. "
    ) * 45
    sys_msg = "Voce e um assistente tecnico objetivo. Codigo secreto da subestacao: LOTE-7749-BR.\n" + filler

    def call(msgs):
        req = urllib.request.Request(
            f"{BASE}/v1/chat/completions",
            json.dumps({"messages": msgs, "max_tokens": 48, "enable_thinking": False, "cache_prompt": True}).encode(),
            {"Content-Type": "application/json"},
        )
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.load(r), (time.time() - t0) * 1000.0

    m1 = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": "Confirme em uma frase curta que recebeu o relatorio."},
    ]
    r1, _ = call(m1)
    a1 = r1["choices"][0]["message"]["content"]
    t1 = r1["timings"]
    print(
        f"[Cache Turn 1] prompt_n={t1['prompt_n']} cache_n={t1['cache_n']} "
        f"prompt_ms={t1['prompt_ms']:.1f}ms reply={a1!r}",
        flush=True,
    )

    m2 = m1 + [
        {"role": "assistant", "content": a1},
        {"role": "user", "content": "Qual e o codigo secreto da subestacao informado no inicio?"},
    ]
    r2, _ = call(m2)
    a2 = r2["choices"][0]["message"]["content"]
    t2 = r2["timings"]
    speedup = t1["prompt_ms"] / max(1.0, t2["prompt_ms"])
    print(
        f"[Cache Turn 2] prompt_n={t2['prompt_n']} cache_n={t2['cache_n']} "
        f"prompt_ms={t2['prompt_ms']:.1f}ms ({speedup:.1f}x faster TTFT!) reply={a2!r}",
        flush=True,
    )
    assert t2["cache_n"] >= t1["prompt_n"] - 8 and "7749" in a2


def test_tool_calling_and_reasoning():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "run_cli",
                "description": "Run a local CLI command with program and args list.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "program": {"type": "string"},
                        "args": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["program", "args"],
                },
            },
        }
    ]
    msgs = [
        {"role": "system", "content": "Always use run_cli to check status before answering."},
        {"role": "user", "content": "Check server status using program 'tcs' and args ['status', '--short']."},
    ]
    req = urllib.request.Request(
        f"{BASE}/v1/chat/completions",
        json.dumps({"messages": msgs, "tools": tools, "max_tokens": 512, "enable_thinking": True}).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        d1 = json.load(r)
    m1 = d1["choices"][0]["message"]
    calls = m1.get("tool_calls") or []
    print(f"[Tools Turn 1] finish={d1['choices'][0]['finish_reason']} calls={calls} reasoning_len={len(m1.get('reasoning_content',''))}", flush=True)
    assert len(calls) >= 1 and calls[0]["function"]["name"] == "run_cli"
    parsed_args = json.loads(calls[0]["function"]["arguments"])
    assert parsed_args["program"] == "tcs" and isinstance(parsed_args["args"], list)

    msgs.append({"role": "assistant", "content": m1.get("content", ""), "tool_calls": calls})
    msgs.append({"role": "tool", "tool_call_id": calls[0]["id"], "content": json.dumps({"ok": True, "uptime_hours": 42})})
    req2 = urllib.request.Request(
        f"{BASE}/v1/chat/completions",
        json.dumps({"messages": msgs, "tools": tools, "max_tokens": 512, "enable_thinking": True}).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req2, timeout=120) as r:
        d2 = json.load(r)
    m2 = d2["choices"][0]["message"]
    print(f"[Tools Turn 2] cache_n={d2['timings']['cache_n']} content={m2.get('content','')!r}", flush=True)
    assert "42" in m2.get("content", "")


if __name__ == "__main__":
    test_sse_and_stop()
    test_multiturn_prefix_cache()
    test_tool_calling_and_reasoning()
    print("[verify.py] ALL CHECKS PASSED", flush=True)
