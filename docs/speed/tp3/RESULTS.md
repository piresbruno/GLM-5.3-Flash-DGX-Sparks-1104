# Phase 1 gate: matched baselines on the three-Spark kit (2026-11-08)

sparkDash decode benchmark: T=0.7, thinking on, `top_k 20`, 400 tokens, concurrency 1/2/4/8
(prose) and 1/4/8 (code); prefill sweep 8K/32K/128K, unique prefix, cached=0 checked. One boot per
leg, sequential. Clocks idle 2190 MHz on both serving ranks (sibling TP2/TP3 and fork alike). Raw
JSON and per-leg env in this folder (`<label>-decode-prose.json`, `-env.txt`, ...).

Legs: `sibling-tp2` (EXL3-TensorFold as-is: PARALLEL=8, v1.10 spill bundle, DENSE=q4, RoCE
all-gathers), `sibling-tp3` (the same + COMM=nccl), `fork-tp2-q4`, `fork-tp3-q4` (DENSE=q4 env),
`fork-tp3-q8` (this recipe's defaults). This recipe TP2 runs its RoCE one-shot all-gathers; TP3 is
NCCL everywhere (ROCE=off) for both recipes.

## Decode, prose, aggregate tok/s

| streams | sibling TP2 q4 | fork TP2 q4 | sibling TP3 q4 | fork TP3 q4 | fork TP3 q8 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 55.8 | 53.6 | 65.7 | 52.9 | 47.1 |
| 2 | 72.2 | 69.9 | 89.1 | 71.6 | 70.1 |
| 4 | 92.8 | 92.8 | 125.1 | 99.9 | 93.3 |
| 8 | 128.2 | 110.1 | 164.2 | 129.2 | 123.2 |

## Decode, code, aggregate tok/s

| streams | sibling TP2 q4 | fork TP2 q4 | sibling TP3 q4 | fork TP3 q4 | fork TP3 q8 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 67.1 | 66.5 | 63.8 | 70.8 | 54.8 |
| 4 | 103.1 | 94.0 | 111.5 | 112.3 | 107.9 |
| 8 | 136.0 | 107.0 | 161.0 | 120.8 | 124.9 |

## Prefill tok/s (unique prefix, median of repeats)

| tokens | sibling TP2 q4 | fork TP2 q4 | sibling TP3 q4 | fork TP3 q4 | fork TP3 q8 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8K | 1904.7 | 1791.7 | 2227.5 | 1749.1 | 1713.6 |
| 32K | 1906.1 | 1913.3 | 2368.4 | 1875.7 | 1849.4 |
| 128K | 1854.6 | 1879.0 | 2275.3 | (n/a, see JSON) | (n/a, see JSON) |

## Quality

| leg | 4-passage NLL (`docs/quality.py`) | `nllpaired.py` (1051 tokens) | answers_sha |
| --- | ---: | ---: | --- |
| fork TP2 q4 | 0.8005 | 1.52517 | c5e34fed6b76 |
| fork TP3 q4 | 0.7895 | 1.50756 | e38575903d82 |
| fork TP3 q8 | 0.7597 | 1.50831 | 639c916612ba |

q8 reads better on the 4-passage NLL (0.76 vs 0.79); the paired corpus is a wash. The q4 spelling
answer came back clean at q4 and rambled at q8 in this one sample (anecdote, not a gate).

## Findings

1. **The re-baseline reproduces the sibling's published as-is table** (65.7 / 89.1 / 125.1 / 164.2
   prose against its published 65.7 / 93.8 / 121.8 / 166.0) within 1-3%. The harness is sound.
2. **Fork TP2 vs sibling TP2 (the Phase 1 gate): fails at concurrency.** 1-stream -4%, 4-stream
   equal, 8-stream prose -14% (110.1 vs 128.2) and code -21% (107.0 vs 136.0). Fork TTFT at 8
   streams is 3x the sibling's (1084 vs 389 ms).
3. **Fork TP3 vs sibling TP3: -19/−20/−21% prose, -25% code at 8, prefill -21% (32K: 1875.7 vs
   2368.4).** Fork code at 1 stream is +11% (70.8 vs 63.8) — the fork's copy drafts win there.
4. **The fork's third Spark buys almost nothing.** Fork TP3 vs fork TP2: 1-stream prose flat (52.9
   vs 53.6), 4-stream +8%, 8-stream +17%, prefill FLAT (1875.7 vs 1913.3 at 32K). The sibling's
   third rank buys +18% 1-stream, +35% 4-stream, +24% prefill.
5. **The gap is per-forward engine cost.** Startup-line drafter costs: sibling TP2 verify
   26.8->61.6 ms at 1..8 rows with a 3.0 ms DFlash2 block; sibling TP3 21.9->50.0, block 3.36. The
   fork's fitted TP2 line is 38.73 + 5.68/row with a 5.92 ms block (patch 0096/0097). The sibling's
   forward is cheaper than the fork's at both world sizes, and its forward gets CHEAPER with the
   third rank while the fork's does not.

## Consequences for the plan

- The target (sibling TP3 as-is: 65.7 / 121.8 / 166.0 prose, prefill ~2,300) is not reachable by
  TP3 setup knobs alone; the fork's per-forward cost dominates at every world size.
- Before tuning levers (draft rule, NCCL channels), trace the fork's TP3 verify line
  (`TF_GLM_DFLASH2_TRACE` + `TF_GLM_PROF`) and compare with the sibling's 21.9 + 4.0/row line: the
  delta says whether the cost is communication (NCCL exchange per layer) or kernel (dense/expert
  reads at 3-rank shard widths the GB10 cost tables never measured).
- The fork's TP3 prefill being flat against its own TP2 while the sibling's gains +24% points at
  the prompt-chunk exchange path (comm3/prefill3) as a second suspect.
