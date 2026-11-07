# TP3 performance: target, research, and runbook

Status: research complete, no TP3 benchmark has been run on this fork yet. Execution waits for a
maintenance window (the ancestor 2x container `glm53-flash-tf` is serving).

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

**Target: match or beat the sibling's TP3 row** (77.6 single, 146.2 at four, prefill ~2,000 tok/s).
Floor: the sibling's 2x row (60.4 / 108.8, prefill ~1,950).

### Fairness caveats (must be resolved before claiming a win)

1. **Dense width.** The sibling's TP3 numbers are `DENSE=q4`; this fork's default is `DENSE=q8` and
   its README says q4 dense is rejected on quality. q4 is a speed advantage the fork does not take
   by default. Measure both widths and report the quality gate separately.
2. **Clocks.** The sibling's README caps the GPU clocks at 2,200 MHz; this fork's official numbers
   do not state a cap. Pin the same clock policy for both.
3. **Harness.** The user chose sparkDash only. Use the same sparkDash version, prompts, temperature
   (0.7), thinking (on), `max_tokens` (400) and concurrency set for every leg.
4. **Engine lineage.** The sibling's TP3 is the Python engine v1.5; this fork is the native Zig
   engine at `f350cd3e` + 110 patches. The fork's README already says "different engine lineage,
   different patch stack, different numbers."

## 2. Current state

- Branch `tp3` merged with `origin/main` (`81a84f5`); `scripts/tests/run.sh` passes.
- Three Sparks reachable: dgx-1 `10.0.10.4` (head), dgx2 `10.100.112.1` (rank 1), dgx3
  `10.100.116.2` (rank 2). `scripts/local.sh` sets `WORKER`, `WORKER2`, `MASTER_ADDR=10.0.10.4`,
  `PARALLEL=8`, `NCCL_CHANNELS=8`.
- Last TP3 start (`logs/tp3-console.log`, 2026-11-06): `PARALLEL=4`, drafter on, 9.0 GiB prompt
  cache, NCCL 2.30.7, 12 IB connections per peer, `ROCE=off`.
- No TP3 decode/prefill numbers are recorded in this fork.
- The running `glm53-flash-tf` container is the ancestor 2x recipe (`tensorfold-glm53:v0.6.0`), not
  this fork. sparkDash's `config/sparks.json` points `dgx1` at port `8081`; this fork defaults to
  `8020`. Align the port before benchmarking.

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
sibling's engine yields 2.34-2.47 at the same round time. At TP3 a verify row is cheaper, so a
deeper window should pay; the `cut` rule does not read costs, while `tpm` does.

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
  `TF_GLM_OVERLAP_PIECES` 1 / 3; `CE_EXCHANGE` 0 / 1; `PREFILL_BUDGET`; `PREFILL_SHARE`.
- The 4,096-row chunk (0094/0095) and `ABSORB_MMA=1` are on; `W8A8=0` stays off on quality.
- Target: >= 2,000 tok/s at 32K, >= 1,880 at 128K.

### L5. Memory and concurrency

- `PARALLEL` 4 / 8; `CONTEXT` auto / 1M / 512K; `KV_SHARD` 0 / 1;
  `CACHE_FIRST=1 PROMPT_CACHE_GIB=6`; `MEMORY_RESERVE_GIB`; `PROMPT_CACHE_MIN_GIB`.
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

Every leg: `./start-tp3.sh restart` with the env exported, then sparkDash decode (1/2/4/8) and
prefill (8K/32K/128K), then the contract corpus and quality gate. One boot per leg; alternate
baseline and candidate boots to expose drift.

| Leg | Env | Question |
| --- | --- | --- |
| baseline | current `local.sh` | What does TP3 do today? |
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
| kv-shard | `KV_SHARD=1 CACHE_FIRST=1 PROMPT_CACHE_GIB=6` | Pool size vs decode cost |
| q4 | `DENSE=q4` | Speed/quality tradeoff |

## 6. Correctness gates

- Greedy `token_sha` equal to the TP2 contract (`docs/dec.py --contract`) and to the TP3 baseline.
- NLL and greedy answers (`docs/quality.py`, `docs/nllpaired.py`) with `ABSORB_MMA=1`; uneven
  splits change the reduction order.
- Drafted replies identical to undrafted; concurrent hashes identical to solo runs at the same
  world size.
- Tool calls whole (sparkDash Tool Eval Bench), long-context needle, no TP2 regression.

## 7. Runbook (maintenance window)

Pre-flight:

```sh
git status --short
bash scripts/tests/run.sh
DRY_RUN=1 ./start-tp3.sh
for h in 10.0.10.4 10.100.112.1 10.100.116.2; do ping -c1 -W1 "$h"; done
docker ps
```

Align the port: either set `PORT=8081` in `scripts/local.sh` (sparkDash's `dgx1` unit) or change
`config/sparks.json` `llmPorts` to `8020`.

Stop and start:

```sh
docker stop glm53-flash-tf          # the ancestor 2x service
./stop.sh                           # this fork's ranks, if any
./start-tp3.sh                      # baseline
curl -s http://127.0.0.1:8020/health
```

Record the startup line (`logs/current/rank*.log`: pages, cache GiB), `nvidia-smi` clocks, and
`free -g` on every rank.

sparkDash (API on `127.0.0.1:5555`):

```sh
curl -s -X POST http://127.0.0.1:5555/api/sparks/dgx1/llm/bench \
  -H 'Content-Type: application/json' \
  -d '{"port":8020,"concurrencies":[1,2,4,8],"maxTokens":400,"promptType":"prose","temperature":0.7,"thinking":true}'
curl -s http://127.0.0.1:5555/api/sparks/dgx1/llm/bench
curl -s -X POST http://127.0.0.1:5555/api/sparks/dgx1/llm/prefill-bench \
  -H 'Content-Type: application/json' \
  -d '{"port":8020,"contextSizes":[8192,32768,131072]}'
```

Internal contract and quality:

```sh
U=http://127.0.0.1:8020 python3 docs/dec.py tp3-baseline --contract
U=http://127.0.0.1:8020 python3 docs/quality.py
U=http://127.0.0.1:8020 python3 docs/nllpaired.py tp3-baseline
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

## 8. Risks and decision points

- **q4 vs q8.** The target is measured at q4; the fork defaults to q8. If q4 fails the quality gate,
  the target must be restated at equal quality.
- **Engine gap.** The fork's 2x decode is behind the sibling's; TP3 scaling may not close it. If the
  baseline TP3 is below the sibling's 2x row, the problem is the engine, not TP3 setup.
- **Drafter at TP3.** The full MLP width is a known limitation; sharding it is a deep change.
- **NCCL over the triangle.** The sibling also used NCCL at TP3, but the exchange patterns differ.
- **Downtime.** The ancestor 2x service and the three Sparks are unavailable for the duration.
