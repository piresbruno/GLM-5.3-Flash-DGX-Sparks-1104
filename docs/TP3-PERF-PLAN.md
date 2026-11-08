# TP3 performance: target, research, and phased plan

Status: research complete; no TP3 benchmark has been run on this fork yet. Execution waits for a
maintenance window (the ancestor 2x container `glm53-flash-tf` is serving).

## 0. Answers to the methodology questions

1. **Long context: yes, but agentic-shaped.** The workload is agentic coding, so the metrics that
   matter are follow-up TTFT on a cached prefix (1.3-14K new tokens a turn), cache-hit rate on the
   repeated system prompt and tool definitions, aggregate decode at 4-8 concurrent agents,
   long-context decode (the per-step cost grows with context), tool-call correctness and code-edit
   throughput. Cold prefill at 256K is a capacity check, not the target. The 1M window is a
   capacity requirement.
2. **Sibling re-baseline: yes.** The sibling's image `tensorfold-glm53:v0.6.0` is present on all
   three Sparks, its `scripts/local.sh` is the exact config (`PORT=8081`, `PARALLEL=8`,
   `SPILL_GIB=32`, `COMM=nccl` at TP3), and its checkpoint is the same weights. Run sibling TP2 and
   TP3 as-is, save both, then run this fork's TP2 and gate it at equal dense width and quality, then
   TP3. Interleave boots (A/B/A) to control drift.
3. **Context caching: yes, after the TP3 baseline.** Test `CACHE_FIRST=1`, `PROMPT_CACHE_GIB`,
   `LEARN_GIB`, `KV_SHARD` and `PROMPT_CACHE_MIN_GIB` with agentic-shaped tests. The cache changes
   TTFT and prefill avoided, not decode tok/s.

## 1. Target

The sibling recipe `GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold` measured three Sparks with
sparkDash (T=0.7, thinking on, 4 streams, 1,048,576-token window, FP8 KV, **4-bit dense weights**,
DFlash2 plus copy drafts, vision on):

| Concurrent | Prose | Per request | TTFT | Code | Per request | TTFT |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 77.6 tok/s | 77.6 | 144 ms | 104.3 | 104.3 | 192 ms |
| 2 | 95.7 | 49.5 | 264 ms | 139.0 | 72.7 | 293 ms |
| 3 | 121.2 | 42.0 | 249 ms | 158.7 | 55.5 | 379 ms |
| 4 | 146.2 | 37.3 | 262 ms | 169.6 | 45.7 | 348 ms |

Prefill: 2,000.6 / 2,000.4 / 2,064.2 / 2,003.6 / 1,881.7 / 1,654.5 tok/s at 8,212 / 16,408 /
32,790 / 65,560 / 131,094 / 262,169 tokens. Its 2x numbers are 60.4 / 79.2 / 89.5 / 108.8 tok/s and
1,952 / 1,974 / 1,979 / 1,943 / 1,838 / 1,642 tok/s.

**Target: match or beat the sibling's TP3 row as-is** (`PARALLEL=8`, `COMM=nccl`): 65.7 single,
121.8 at four, 166.0 at eight, prefill ~2,000 tok/s. The sibling's more-often-quoted 77.6 / 146.2
rows are a **different configuration** (`PARALLEL=4`, another boot; the sibling's own README warns
"compare its rows with each other rather than with the table above, which another boot measured") —
and its current as-is `local.sh` adds the v1.10 optional bundle (`SPILL_GIB=32`,
`TF_GLM_KEPT_BYTES_GIB=4`, `MAX_QUEUED=2`, `TF_GLM_LOOP_GUARD=1`, `TF_GLM_EXL3_DEC_ORDER=1`) that
neither boot had. If the PARALLEL=4 profile is wanted as the target, pin the sibling leg to
`PARALLEL=4` and the v1.10 bundle off; otherwise the as-is profile is the target. Floor: the
sibling's 2x row (60.4 / 108.8, prefill ~1,950).

### Fairness caveats

1. **Dense width.** The sibling's TP3 numbers are `DENSE=q4`; this fork's default is `DENSE=q8` and
   its README says q4 dense is rejected on quality. The sibling's `DENSE` accepts only `q4`, `fp8`
   or `bf16` — there is **no q8** on the sibling (its `scripts/config.sh`), so the cross-engine
   comparison can only be at q4 (the target's width) or fp8; the q8 quality baseline is
   fork-internal only.
2. **Clocks.** The sibling's README caps the GPU clocks at 2,200 MHz; this fork's official numbers
   do not state a cap. Pin the same clock policy for both.
3. **Harness.** sparkDash only: same version, prompts, temperature (0.7), thinking (on),
   `max_tokens` (400) and concurrency set for every leg.
4. **Engine lineage.** The sibling's TP3 is the Python engine v1.5; this fork is the native Zig
   engine at `f350cd3e` + 110 patches. The comparison is engine-vs-engine, not just TP2-vs-TP3.

## 2. Current state

- Branch `tp3` merged with `origin/main` (`81a84f5`); `scripts/tests/run.sh` passes.
- Three Sparks reachable: dgx-1 `10.0.10.4` (head), dgx2 `10.100.112.1` (rank 1), dgx3
  `10.100.116.2` (rank 2).
- This fork's `scripts/local.sh`: `WORKER`, `WORKER2`, `MASTER_ADDR=10.0.10.4`, `PARALLEL=8`,
  `NCCL_CHANNELS=8`; no `PORT`, so it serves on `8020`.
- The sibling's `scripts/local.sh`: `PORT=8081`, `PARALLEL=8`, `SPILL_GIB=32`,
  `TF_GLM_KEPT_BYTES_GIB=4`, `TF_GLM_EXL3_DEC_ORDER=1`, `MAX_QUEUED=2`, `TF_GLM_LOOP_GUARD=1`;
  `start-tp3.sh` sets `COMM=nccl`.
- Images present on all three Sparks: sibling `tensorfold-glm53:v0.6.0`; this fork
  `tensorfold-glm53-spark:3559958a3411`.
- Last fork TP3 start (`logs/tp3-console.log`, 2026-11-06): `PARALLEL=4`, drafter on, 9.0 GiB prompt
  cache, NCCL 2.30.7, 12 IB connections per peer, `ROCE=off`.
- No TP3 decode/prefill numbers are recorded in this fork.
- sparkDash's `config/sparks.json` points `dgx1` at port `8081`; the sibling matches, this fork does
  not. Set `PORT=8081` in the fork's `local.sh` for the benchmark, or update sparkDash to `8020`.

## 3. Bottleneck model

From `docs/speed/RESULTS.md` (TP2, 4 streams, image `503f271d5532`): a round is forward 93 ms
(routed 49.4, KDA 16.4, MLA 5.5, router 3.5, gathers 4.1, head 1.5, dense 1.2) + drafter 8 ms +
exchange 3 ms = 104 ms at 2.07 tokens/round, ~80 tok/s.

At TP3 the per-rank shard is 1/3 instead of 1/2, so the bandwidth-bound routed experts should drop
from 49.4 to ~33 ms, KDA from 16.4 to ~11, MLA from 5.5 to ~3.7, router from 3.5 to ~2.3. The
gathers may rise (three ranks), and the drafter does **not** shrink: patch 0102's
`dflash.rawBytes` uses `ff = if (world == 2) FF / 2 else FF`, so at TP3 every rank holds the full
MLP width. [INFERENCE] A 4-stream round lands near 70-75 ms, ~112-120 tok/s; a single-stream round
near 38-40 ms, ~52-55 tok/s. Both are below the target, so TP3 setup alone is not enough: the draft
depth and the drafter pass are the levers.

The fork's draft rule is `cut` at confidence 0.7, yielding 2.07 tokens/round at four streams. The
engine measured at 2.34-2.47 tokens/round at the same 102-105 ms is **spark1+2 (the GB10 recipe's
zig v1.0.7 branch, TP=2)** — a third engine, not the sibling; the sibling's own sampled decode at
four streams is 68-71 tok/s in this fork's README comparison, and no sibling tokens/round is
recorded here. The tokens/round gap the plan argues from belongs to the v1.0.7 Zig branch (which
L7 names). At TP3 a verify row is cheaper, so a deeper window should pay; the `cut` rule does not
read costs, while `tpm` does.

## 4. Levers, ranked

### L1. Draft rule and window depth at TP3 (highest expected impact)

- Trace the TP3 verify line and landing rates:
  `TF_GLM_DFLASH2_TRACE=1 TF_GLM_DFLASH2_FORCE=1,2,3,4,5,6,7,8`.
- Fit with `docs/trace.py`; predict the optimal width with `docs/optwin.py`.
- Try `TF_GLM_DRAFT_RULE=tpm` with `TF_GLM_VERIFY_MS=<a>,<b>,<draft>` from the TP3 fit; sweep
  `TF_GLM_DRAFT_LAMBDA` 0.10 / 0.15 / 0.20.
- Sweep `TF_GLM_DRAFT_CONFIDENCE` 0.7 / 0.6 / 0.5 / 0.4 for the `cut` rule.
- Gate: identical `token_sha`; the same tokens in fewer rounds.

### L2. Drafter full MLP at TP3

- Patch 0102's `ff = if (world == 2) FF / 2 else FF` is the known limitation. Measure the drafter
  pass (`d=` in the trace) at TP3 against the TP2 5.92 ms.
- Candidate patch 0111: shard the drafter's MLP across three ranks (`FF / 3`) and reduce the `down`
  output across ranks; or at least `FF / 2` for `world > 2`. Gate: identical drafts/acceptance and
  a lower `d=`.
- Expected: 3-5 ms/round.

### L3. NCCL transport

- `NCCL_CHANNELS` 4 / 8 / 16; `NCCL_IB_QPS_PER_CONNECTION` 1 / 2 / 4; `NCCL_PROTO` LL / LL128 /
  Simple; `NCCL_ALGO` Ring / Tree; `NCCL_NET_GDR_LEVEL`; `NCCL_IB_TC` / `NCCL_IB_SL`.
- `NCCL_DEBUG=INFO` to confirm both netdevs per peer and the ring/tree.
- Read the gathers column from `TF_GLM_PROF=1`; expected 1-3 ms/round.

### L4. Prefill

- `TF_GLM_PREFILL_REDUCE` split / ring / gather; `TF_GLM_PROMPT_PAIR` 0 / 1;
  `TF_GLM_OVERLAP_PIECES` 1 / 3; `PREFILL_BUDGET`; `PREFILL_SHARE`. (`CE_EXCHANGE` needs CUDA IPC
  between ranks, which does not exist across Sparks — dead at TP2-across-hosts and TP3 both; not a
  lever here.)
- The 4,096-row chunk (0094/0095) and `ABSORB_MMA=1` are on; `W8A8=0` stays off on quality.
- Target: >= 2,000 tok/s at 32K, >= 1,880 at 128K.

### L5. Memory and concurrency

- `PARALLEL` 4 / 8; `CONTEXT` auto / 1M / 512K; `CACHE_FIRST=1 PROMPT_CACHE_GIB=6`;
  `MEMORY_RESERVE_GIB`; `PROMPT_CACHE_MIN_GIB`. `KV_SHARD=1` is a **TP2-only lever**: patch 0110
  refuses it past two ranks (`KvShardNeedsTwoRanks`), so it belongs on the fork's TP2 path, or
  Phase 4 needs a code change generalizing the sharding to three parts first.
- Watch rank 0 (HTTP + vision tower) free memory and the 2.5 GiB memguard floor.
- The sibling used `KV_POOL_GIB=22`, `MEMORY_RESERVE_GIB=18.3`; this fork's `CONTEXT=auto` sizes
  from the tightest rank.

### L6. Dense width

- `DENSE=q8` (default, quality) vs `DENSE=q4` (the sibling's TP3, lossy). Measure both; run
  `docs/quality.py` and `docs/nllpaired.py` on each. If q4 fails the gate, the target must be
  restated at equal quality.

### L7. Engine decode work (only if L1-L6 fall short)

- The fork's README says the v1.0.7 branch leads at four streams (89-95 against 79-81). Porting its
  draft policy or decode kernels is a larger effort; do it only after the measured gap is known.

## 5. A/B matrix

Every leg: start the engine with the env exported, then sparkDash decode (1/2/4/8) and prefill
(8K/32K/128K), then the contract corpus and quality gate. One boot per leg; alternate baseline and
candidate boots to expose drift.

| Leg | Env | Question |
| --- | --- | --- |
| sibling-tp2 | sibling `local.sh` as-is | Matched 2x baseline |
| sibling-tp3 | sibling `start-tp3.sh` (`COMM=nccl`) | Matched TP3 baseline |
| fork-tp2 | fork `local.sh` (`PORT=8081`) | Is this fork's 2x at least the sibling's? |
| fork-tp3 | fork `start-tp3.sh` | What does TP3 do today? |
| no-drafter | `DRAFTER=none` | How much does the drafter cost? |
| trace | `TF_GLM_DFLASH2_TRACE=1 TF_GLM_DFLASH2_FORCE=1,2,3,4,5,6,7,8` | TP3 verify line and landing rates |
| tpm | `TF_GLM_DRAFT_RULE=tpm TF_GLM_VERIFY_MS=<fit>` | Does cost-aware depth pay at TP3? |
| cut-0.6/0.5/0.4 | `TF_GLM_DRAFT_CONFIDENCE=...` | Is the cut too conservative? |
| q32 | `TF_GLM_DFLASH2_Q32=1` | Drafter fidelity/speed at 32 groups |
| bf16-drafter | `DRAFTER_BITS=0` | Drafter pass cost |
| nccl-ch | `NCCL_CHANNELS=4/16` | Transport |
| nccl-qps | `NCCL_IB_QPS_PER_CONNECTION=2/4` | Transport |
| nccl-proto | `NCCL_PROTO=LL128/Simple` | Transport |
| nccl-algo | `NCCL_ALGO=Tree` | Transport |
| prefill-ring | `TF_GLM_PREFILL_REDUCE=ring` | Prefill on a triangle |
| prefill-gather | `TF_GLM_PREFILL_REDUCE=gather` | Prefill on a triangle |
| no-pair | `TF_GLM_PROMPT_PAIR=0` | Paired prompt steps |
| parallel-4 | `PARALLEL=4` | Arena vs shared-row budget |
| kv-shard | `KV_SHARD=1 CACHE_FIRST=1 PROMPT_CACHE_GIB=6` (fork TP2 only; refuses at TP3) | Pool size vs decode cost |
| q4 | `DENSE=q4` | Speed/quality tradeoff |

## 6. Correctness gates

- Greedy `token_sha` equal to the TP2 contract (`docs/dec.py --contract`) and to the TP3 baseline.
- NLL and greedy answers (`docs/quality.py`, `docs/nllpaired.py`) with `ABSORB_MMA=1`; uneven
  splits change the reduction order.
- Drafted replies identical to undrafted; concurrent hashes identical to solo runs at the same
  world size.
- Tool calls whole (sparkDash Tool Eval Bench), long-context needle, no TP2 regression.
- Agentic replay: every turn's reply and tool call equal to the baseline; cache hits do not change
  the reply.

## 7. Phased plan

### Phase 0 — Sync and guardrails (done)

Merge, tests, branch state. No code changes yet.

### Phase 1 — Matched baselines

1. **Sibling TP2 as-is.** In `GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold`, stop the running
   container, `./start.sh`, wait for `/health`, run sparkDash decode (1/2/4/8) and prefill
   (8K/32K/128K), save as `baseline-sibling-tp2`. Record the startup line, clocks, memory.
2. **Sibling TP3 as-is.** `./start-tp3.sh` (`COMM=nccl`), same measurements, save as
   `baseline-sibling-tp3`.
3. **This fork TP2.** Set `PORT=8081` in `scripts/local.sh` (or update sparkDash to `8020`),
   `./start.sh`, same measurements, save as `baseline-fork-tp2`.
4. **This fork TP3.** `./start-tp3.sh`, same measurements, save as `baseline-fork-tp3`.
5. **Gate.** Fork TP2 >= sibling TP2 at equal dense width (q4 — the sibling has no q8 — and equal
   quality). If it is behind, stop and decide: port engine improvements, adjust the target, or use
   the sibling's engine for TP3.

Interleave boots (sibling, fork, sibling, fork) to control thermal and clock drift. The fork runs
q8 and q4; the sibling runs q4 only (its `DENSE` has no q8), so the cross-engine gate is at q4 and
the fork's q8 is its own quality baseline.

### Phase 2 — Agentic workload profile

Define a length-matched replay from the real agentic shape (5.6K to 222K over 47 turns, 1.3-14K new
tokens a turn, tool calls, code edits, repeated system prompt and tool definitions). The repo has
the shape in `docs/AGENT-v2.md` (RTX recipe) and a small loop in `scripts/cache-replay.py`; build a
synthetic replay from the shape, no production log needed.

Metrics:

- Follow-up TTFT by new-token bucket (1.3K / 4K / 8K / 14K).
- Cache-hit rate and cached tokens per turn.
- Aggregate decode as total tokens / makespan at 4 and 8 concurrent agents.
- Per-turn decode and tokens/round.
- Tool-call correctness and code-edit throughput.
- Long-context decode at 32K / 128K / 256K start context.

Run the replay on the sibling TP2/TP3 and the fork TP2/TP3. This is the workload the target should
be judged on; the sparkDash table is the public comparison.

### Phase 3 — TP3 tuning

Run L1-L6 in the A/B matrix, gated on the agentic profile and the sparkDash table. Order: L1 (draft
rule), L2 (drafter MLP), L3 (NCCL), L4 (prefill), L5 (memory), L6 (dense width). L7 only if the
measured gap remains.

### Phase 4 — Context caching

Test the fork's cache features on the agentic replay:

- `CACHE_FIRST=1 PROMPT_CACHE_GIB=12` (long-session setting) vs off.
- `LEARN_GIB=30` for eviction/restart.
- `KV_SHARD=1 CACHE_FIRST=1 PROMPT_CACHE_GIB=6` for pool size — **TP2 only** (patch 0110 refuses
  `world != 2`); at TP3 it would need the sharding generalized to three parts (a code change).
- `PROMPT_CACHE_MIN_GIB` to enforce a floor.

Metrics: follow-up TTFT, cached tokens, prefill tokens avoided, decode unchanged, memory, startup
line (pages, cache GiB). The cache is per rank and replicated at TP3; measure the funded cache on
the tightest rank.

### Phase 5 — Ship

Update the README TP3 section with the measured numbers and the winning profile, add a CHANGELOG
entry, add a TP3 block to `scripts/local.sh.example`, and add tests for any new knob. Keep the TP2
path unchanged.

## 8. Research gaps and decisions

1. **Agentic replay definition.** The shape is known; the exact prompts are not. Build a synthetic
   length-matched replay from the shape (no production log). Decision: synthetic replay vs capture a
   real session.
2. **Sibling re-baseline execution.** The image, weights and `local.sh` are present, so it is
   feasible. Confirm the sibling's `start.sh` works with the current `local.sh` and the three
   Sparks; its `PORT=8081` matches sparkDash.
3. **Dense width.** The sibling has no q8, so the cross-engine gate is at q4; the fork's q8 is its
   own quality baseline. If the fork's q4 fails the quality gate, the cross-engine comparison must
   run at fp8 or the target restated at equal quality.
4. **TP2 gate outcome.** Per the fork's README the fork leads the sibling at TP2 sampled; the gate
   is still worth running as-is on this kit, but if it fails decide: port engine improvements,
   adjust the target, or use the sibling's engine for TP3.
5. **Target row config.** The as-is sibling profile (`PARALLEL=8`, v1.10 bundle) is the default
   target (65.7 / 121.8 at four / 166.0 at eight). Pinning the published 77.6 / 146.2 rows instead
   means running the sibling at `PARALLEL=4` with the v1.10 bundle off — pick one before Phase 1.
6. **Port alignment.** Sibling `8081`, fork `8020`. Set the fork to `8081` for the benchmark or
   update sparkDash's `llmPorts`.

## 9. Runbook

Pre-flight:

```sh
git status --short
bash scripts/tests/run.sh
DRY_RUN=1 ./start-tp3.sh
for h in 10.0.10.4 10.100.112.1 10.100.116.2; do ping -c1 -W1 "$h"; done
docker ps
```

Sibling baseline:

```sh
cd /home/piresbruno/developer/recipes/GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold
./stop.sh
./start.sh                 # TP2
# sparkDash decode/prefill on port 8081
./stop.sh
./start-tp3.sh             # TP3, COMM=nccl
# sparkDash decode/prefill on port 8081
./stop.sh
```

This fork:

```sh
cd /home/piresbruno/developer/recipes/GLM-5.3-Flash-DGX-Sparks-1104
# set PORT=8081 in scripts/local.sh for the benchmark, or update sparkDash to 8020
./stop.sh
./start.sh                 # TP2
# sparkDash decode/prefill
./stop.sh
./start-tp3.sh             # TP3
curl -s http://127.0.0.1:8081/health
```

sparkDash (API on `127.0.0.1:5555`):

```sh
curl -s -X POST http://127.0.0.1:5555/api/sparks/dgx1/llm/bench \
  -H 'Content-Type: application/json' \
  -d '{"port":8081,"concurrencies":[1,2,4,8],"maxTokens":400,"promptType":"prose","temperature":0.7,"thinking":true}'
curl -s http://127.0.0.1:5555/api/sparks/dgx1/llm/bench
curl -s -X POST http://127.0.0.1:5555/api/sparks/dgx1/llm/prefill-bench \
  -H 'Content-Type: application/json' \
  -d '{"port":8081,"contextSizes":[8192,32768,131072]}'
```

Internal contract and quality:

```sh
U=http://127.0.0.1:8081 python3 docs/dec.py tp3-baseline --contract
U=http://127.0.0.1:8081 python3 docs/quality.py
U=http://127.0.0.1:8081 python3 docs/nllpaired.py tp3-baseline
python3 scripts/cache-replay.py http://127.0.0.1:8081
```

Trace leg:

```sh
TF_GLM_DFLASH2_TRACE=1 TF_GLM_DFLASH2_FORCE=1,2,3,4,5,6,7,8 ./start-tp3.sh restart
# drive a decode (sparkDash or docs/dec.py), then:
docker logs glm53-spark > /tmp/tp3-trace.log 2>&1
python3 docs/trace.py /tmp/tp3-trace.log tp3
python3 docs/optwin.py <a> <b> <draft> <p1> <p2> <p3> <p4> <p5> <p6> <p7> <p8>
```

Apply the best draft rule, re-measure, then run the transport, prefill and memory legs. Record every
leg in `docs/speed/RESULTS.md`; update the README TP3 section and CHANGELOG only after the gates
pass.

## 10. Risks

- **q4 vs q8.** The target is measured at q4; the fork defaults to q8. If q4 fails the quality gate,
  the target must be restated at equal quality.
- **Engine gap.** Per this fork's README, the fork **leads** the sibling at TP2 (39.1/75-78 tok/s
  sampled against the sibling engine's 29.6/68-71); it trails only the non-sibling zig v1.0.7
  branch, and only under greedy decoding (89-95 against 79-81 at four streams). The real risk: TP3
  scaling may not close the gap to the v1.0.7 branch's decode, and the sibling's TP3 baseline is
  unmeasured on this kit. If the fork's TP3 lands below the sibling's as-is row, the problem is
  scaling or the drafter, not TP3 setup.
- **Drafter at TP3.** The full MLP width is a known limitation; sharding it is a deep change.
- **NCCL over the triangle.** The sibling also used NCCL at TP3, but the exchange patterns differ.
- **Downtime.** The ancestor 2x service and the three Sparks are unavailable for the duration.
