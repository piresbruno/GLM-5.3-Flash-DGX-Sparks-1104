#!/usr/bin/env python3
"""Agentic replay: N concurrent agents, each T turns over one growing conversation.

Shape matches the production agentic profile (docs/AGENT-v2.md 1.2): one shared system
prompt with tool definitions (the repeated prefix every agent re-sends), then per turn a
tool result of fresh content (1.3-14K new tokens) appended to the history. One request per
turn: the history carries the previous turns' assistant+tool blocks pre-written, exactly
what a client replaying an agent loop sends, and what the prompt cache keys on. Greedy,
thinking off, small replies — the measured quantity is the cache hit and the follow-up
TTFT, not the reply length.

Per turn: prompt tokens, cached tokens, TTFT (first content event), wall time.
Summary: cache-hit share, TTFT by new-token bucket.

Usage: agentic-replay.py [URL [MODEL [AGENTS [TURNS]]]]
  URL    default http://127.0.0.1:8081
  MODEL  default $SERVED_NAME else GLM-5.3-Flash
  AGENTS default 4; TURNS default 8
Env: MAXTOK (reply cap, default 64), NEWLO/NEWHI (tool-result words a turn, default 900/4800),
SEED (default 7).
"""
import json, os, random, sys, threading, time, urllib.request

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8081") + "/v1/chat/completions"
MODEL = (sys.argv[2] if len(sys.argv) > 2 else "") or os.environ.get("SERVED_NAME") or "GLM-5.3-Flash"
AGENTS = int(sys.argv[3]) if len(sys.argv) > 3 else 4
TURNS = int(sys.argv[4]) if len(sys.argv) > 4 else 8
MAXTOK = int(os.environ.get("MAXTOK", "64"))
NEWLO = int(os.environ.get("NEWLO", "900"))
NEWHI = int(os.environ.get("NEWHI", "4800"))
SEED = int(os.environ.get("SEED", "7"))

random.seed(SEED)
VOCAB = "the of and to in is it for on with as by at from that this which these those many some other first last next file line node rack loop test cache token window stream prompt tool result agent build check merge diff commit branch policy".split() + [f"w{random.randrange(10**6)}" for _ in range(600)]

SYS = ("You are a terse release engineer with one tool, read_file. Each tool result below is a "
       "file chunk you have already read. Answer the last user message in one short sentence. "
       "Background you may ignore: " +
       " ".join(f"note {i}: rack {i % 9} holds node {i} with its own cooling loop and label." for i in range(220)))
TOOLS = [{"type": "function", "function": {"name": "read_file", "description": "Read a file",
          "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]

def words(n, rng):
    return " ".join(rng.choice(VOCAB) for _ in range(n))

def ask(messages, timeout=900):
    body = {"model": MODEL, "stream": True, "temperature": 0, "max_tokens": MAXTOK,
            "chat_template_kwargs": {"enable_thinking": False}, "tools": TOOLS, "tool_choice": "auto",
            "messages": messages}
    req = urllib.request.Request(BASE, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time(); first = None
    r = urllib.request.urlopen(req, timeout=timeout)
    usage = {}
    for line in r:
        if not line.startswith(b"data: ") or b"[DONE]" in line: continue
        d = json.loads(line[6:])
        delta = (d.get("choices") or [{}])[0].get("delta") or {}
        if (delta.get("content") or delta.get("reasoning_content")) and first is None: first = time.time() - t0
        if d.get("usage"): usage = d["usage"]
    return {"ttft": first, "wall": time.time() - t0, "usage": usage}

def run_agent(a, rows):
    rng = random.Random(SEED * 1000 + a)
    msgs = [{"role": "system", "content": SYS}]
    path = f"/repo/agent{a}/module_{a}.py"
    for t in range(TURNS):
        new = rng.randrange(NEWLO, NEWHI)
        msgs.append({"role": "user", "content": f"Read {path} chunk {t} and say whether it mentions cache."})
        msgs.append({"role": "assistant", "content": f"Reading {path} chunk {t} with read_file."})
        msgs.append({"role": "tool", "tool_call_id": f"t{a}-{t}", "content": words(new, rng)})
        r = ask(msgs)
        u = r["usage"]
        rows.append({"agent": a, "turn": t, "prompt": u.get("prompt_tokens"),
                     "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                     "ttft": r["ttft"], "wall": r["wall"]})
        msgs.append({"role": "assistant", "content": f"Chunk {t} mentions cache."})

rows = []
threads = [threading.Thread(target=run_agent, args=(a, rows)) for a in range(AGENTS)]
t0 = time.time()
[t.start() for t in threads]; [t.join() for t in threads]
wall = time.time() - t0
rows.sort(key=lambda r: (r["agent"], r["turn"]))

def bucket(n):
    return "1-2K" if n < 2000 else "2-5K" if n < 5000 else "5-10K" if n < 10000 else "10K+"

print(f"## agentic replay: {AGENTS} agents x {TURNS} turns, wall {wall:.1f} s, {len(rows)} requests")
hit = [(r["cached"] or 0) / r["prompt"] for r in rows if r["prompt"]]
print(f"## mean cached share {sum(hit)/max(1,len(hit)):.0%}  (requests with cached>0: {sum(1 for h in hit if h > 0)}/{len(hit)})")
for b in ("1-2K", "2-5K", "5-10K", "10K+"):
    rs = [r for r in rows if bucket((r["prompt"] or 0) - (r["cached"] or 0)) == b]
    if rs:
        t = sorted(r["ttft"] for r in rs if r["ttft"])
        c = sorted((r["cached"] or 0) for r in rs)
        print(f"  new {b:>5}: n={len(rs):3d}  cached p50 {c[len(c)//2]:6d}  ttft p50 {t[len(t)//2]*1000:7.0f} ms" if t else "")
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"agentic-{AGENTS}x{TURNS}-{os.environ.get('TAG', 'run')}.json")
json.dump(rows, open(out, "w"), indent=1)
print(f"# wrote {out}")
