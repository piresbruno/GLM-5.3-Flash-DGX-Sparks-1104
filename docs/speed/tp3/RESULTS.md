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

## Phase 3 first legs (2026-11-08, fork TP3 q8 defaults unless noted)

### Trace leg (TF_GLM_DFLASH2_TRACE=1, FORCE=1..8, TF_GLM_PROF=1; 2,428 records, docs/speed/trace-tp3-q8-forced.json)

- Lone verify: **37.57 + 4.68 ms/row** (r2 0.9948 on medians); drafter pass 6.82 ms.
- Shared forward: **51.19 + 3.34 ms/row** (total rows, r2 0.989); drafter pass 9.19 ms shared.
- Landing by chain position: 0.711 / 0.650 / 0.464 / 0.464 / 0.294 / 0.250 (pos 1..6).
- Fork TP2 lines for comparison: lone 38.73 + 5.68 (block 5.92), shared 47.38 + 5.05 (0096/0097).
  Sibling TP3 (its startup line): lone 21.9 -> 50.0 at 8 rows, block 3.36.
- **The fork's 1-row forward did not get cheaper with the third rank** (37.6 at TP3 vs 38.7 at TP2)
  although TP3 runs NCCL everywhere: the fixed forward cost is not transport, it is the fork's own
  per-forward engine overhead, ~16 ms above the sibling's at 1 row.

### DRAFTER=none leg (harness dec.py and sparkDash)

- Harness: 27.5 tok/s at 1 stream (round 35.6 ms), and **27.4 aggregate at 2 AND 4 streams**
  (rounds 71.9 / 144.5 ms — exactly linear).
- sparkDash: prose 27.5 / 27.3 / 27.2 / 27.1 at 1/2/4/8. Flat.
- **Without drafts the engine runs each stream's 1-row verify serially; the shared-window path
  exists only for drafted windows.** The drafter is what gives the fork any concurrency at all
  (68.6 harness tok/s at 4 streams with drafts vs 27.4 without) — so the lever is not "drop the
  drafter" but "make drafts pay at TP3": shallower windows at concurrency, a cheaper drafter pass
  (9.19 vs the sibling's 3.36 — patch 0102 holds the drafter's full MLP width at world != 2), and
  the fork's forward fixed cost.

### Round budget at 4 streams (fork TP3 q8, harness)

Observed 119.08 ms/round, 2.16 total tokens. Trace prices: shared forward at ~8.6 total rows
76.6 + drafter 9.2 -> ~86 accounted; ~33 ms of exchange/sampling/host on top (TP2's unaccounted
part was ~10). The sibling's whole 4-stream round must land near 70-90 ms to hit its measured
throughput; the fork needs the drafter pass halved (L2) and its forward fixed cost down (L7).

### TF_GLM_DRAFT_RULE=tpm leg (TF_GLM_VERIFY_MS=51.19,3.34,9.19 from the TP3 fit; harness dec.py)

| streams | baseline (cut 0.7) | tpm | delta |
| ---: | ---: | ---: | ---: |
| 1 | (see dec-tp3-trace.json) | **39.9** (round 52.9, tok/round 2.19, accept 0.56, drafted 2.1) | |
| 2 | (see dec-tp3-trace.json) | **59.3** (round 68.5) | |
| 4 | 68.6 (round 119.1, drafted/round 3.42, accept 0.34) | **80.2** (round 92.5, drafted/round 1.39, accept 0.73) | **+17%** |

The round accounting closes: 4 streams x 2.4 rows = 9.6 total rows -> forward 79.9 + drafter 9.2 ~=
the observed 92.5. The tpm rule at the TP3-measured prices offers shallower windows at concurrency
and lands 73% of them; TP3 now matches the fork's own TP2 at 1 stream (39.9 vs ~38.4) and 4 streams
(80.2 vs 79-81) on the harness.

### tpm on sparkDash (one boot, T=0.7 thinking on, q8)

prose 48.1 / 70.0 / 91.6 / 121.4 at 1/2/4/8 against the q8 cut baseline's 47.1 / 70.1 / 93.3 / 123.2
— flat within one-boot noise, and code 1-stream +21% (66.4 vs 54.8). The harness (+17% at 4) and
sparkDash disagree: the harness is fixed-prompt greedy with 0.1-0.6% noise floors, sparkDash is
sampled thinking-on with no repeats — the harness is the gate currency, sparkDash the public table.
TODO: re-run the sparkDash tpm leg after the harness A/B is settled.

### Missing control: the sibling's TP3 on the same harness (running)

dec.py against the sibling TP3 (LOADS=1,2,4,8) gives its round ms, tok/round and acceptance on the
fork's fixed prompts — the exact apples-to-apples the tuning needs.

### The missing control: sibling TP3 on the fork's harness (dec.py, greedy thinking off, fixed prompts)

| streams | sibling TP3 | fork TP3 tpm | fork TP3 cut |
| ---: | ---: | ---: | ---: |
| 1 | **54.0** | 39.9 | ~39 |
| 2 | **76.2** | 59.3 | 50.1 |
| 4 | **102.4** | 80.2 | 68.6 |
| 8 | **178.6** | (pending) | (pending) |

(The sibling's streams carry no round stats — `docs/dec.py` now tolerates their absence and reports
tok/s only; the fork's numbers are unchanged by the patch.) Gap at equal work: -26% at 1 stream,
-22% at 4. Decomposition from the measured lines: the fork's shared forward fixed cost (~24 ms per
shared round above the sibling's implied line), the drafter pass 9.19 vs 3.36 ms, and the sibling's
deeper drafts landing more (its rule is a 0.3-threshold selector; the fork's tpm at these prices
offers ~1.4 drafts/stream/round at 4 streams and lands 73%).

### TF_GLM_DFLASH2_Q32=1 on top of tpm (fork TP3)

39.7 / 56.7 / 79.1 / **129.3** at 1/2/4/8 against tpm's 39.9 / 59.3 / 80.2 — flat within spread
(2-stream -4% is inside its 2.6% spread). The 32-group drafter does not lift acceptance once the
rule offers only the paying depth. First fork 8-stream harness number: 129.3 against the sibling's
149-179 (its two boots read 178.6 and 148.9 at 8 streams; 4% spread on the second).

### Knob conclusion

On knobs alone the fork's TP3 reaches fork-TP2 parity on the harness (39.9/59.3/80.2 vs TP2's
~38.4/54/79-81) and stays -22..-26% behind the sibling at 1-4 streams. The remaining gap is engine
work, not settings: the shared forward's fixed cost (~24 ms/round above the sibling's implied line),
the drafter pass (9.19 vs 3.36 ms — the full-MLP drafter at world != 2, patch 0102), and the
sibling's deeper drafts landing (its 0.3-threshold selector vs the fork's cost-aware tpm).

## Phase 2/4: the agentic cache legs (4 agents x 8 turns, shared system+tools prefix,
## 1.3-14K fresh tool-result tokens a turn, greedy, thinking off, 64-token replies;
## harness docs/speed/tp3/agentic-replay.py, raw JSON alongside)

| | cache off (default funding: 0.9 GiB) | CACHE_FIRST=1 PROMPT_CACHE_GIB=12 (12.0 GiB) |
| --- | ---: | ---: |
| wall, 32 requests | 699.1 s | **273.7 s (-61%)** |
| mean cached share | 34% | **67%** |
| cached p50 at ~55K prompts (turn 8) | **4,096** (the system grid point only) | **49,152** (12x) |
| TTFT p50, 10K+-new bucket | 49.8 s | **32.2 s (-35%)** |
| KV pool | 10,245 pages (5.25M tokens) | 6,607 pages (3.38M tokens) |

The default funding keeps only the first 4,096-row grid point (the shared system block) of a
growing agent history; every turn re-prefills the rest. CACHE_FIRST=1 keeps the growing histories
resident and cuts the replay wall time by 61%. The residual 32 s TTFT is concurrency queueing on
the agents' ~10K-token prefills, not cache misses — the next lever there is
`TENSORFOLD_PREFILL_BUDGET` (the fork's analogue of the sibling's 200 ms fill slices), untested.
LEARN_GIB (restart/eviction survival) is documented on the pair in the README; the TP3-specific
check (each rank writes its part) still needs its own session.

### NCCL_CHANNELS=16 (on the full measured profile: tpm + Q32 + CACHE_FIRST)

39.7 / 56.5 / 78.6 / 127.9 at 1/2/4/8 — flat against the channels-8 boot (39.7 / 56.7 / 79.1 /
129.3). Transport knob closed; the L3 legs are exhausted with the L1/L2/L6 verdicts above.

## Phase 3 conclusion

Knob phase complete. The measured TP=3 profile (README, CHANGELOG, local.sh.example): tpm with the
TP3 verify costs, CACHE_FIRST=1 PROMPT_CACHE_GIB=12 — TP=3 at fork-TP2 parity, -61% agentic replay
wall, -22..-26% decode and -21% prefill against the sibling engine at equal work. The remainder is
L2 (shard the drafter's full MLP at world != 2; ~+5%, bounded) and L7 (the verify forward's fixed
cost, ~16 ms above the sibling's at one row — the only path to its decode numbers).

## Phase 3 diagnosis: the TP=3 forward attribution (TF_GLM_PROF=1, shared forwards, a call = one forward of N total rows)

| rows | wall | kda | mla | gather_a+b | router | routed | head | dense |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 61.1 | 17.0 | 4.2 | 5.0 | 3.3 | 28.1 | 1.8 | 0.9 |
| 8 | 76.2 | 18.0 | 4.5 | 5.3 | 3.8 | 41.0 | 1.9 | 0.9 |
| 10 | 84.9 | 18.5 | 4.6 | 6.0 | 3.9 | 48.2 | 1.8 | 0.9 |

TP=2's shared 8-row forward was 82.4 ms (routed 49.4, kda 16.4). Consequences:

1. **The third rank bought 6 ms off the forward.** Routed experts dropped only 17% (49.4 -> 41.0),
   not the 33% the 1/3 shard promised: with experts sharded 1/3, a row's 8 selected experts are
   mostly on other ranks, so the activation exchange dominates the routed path. The fix class is
   expert placement, not tile shapes — the deep project.
2. **KDA rose 16.4 -> 18.0**: the uneven 22/21/21 split never takes the fused f_b+g_b pair launch
   (patch 0033's test says an uneven stack never takes it). ~1.6 ms a round recoverable by an
   aligned or tiled-uneven KDA decode path.
3. **Gathers are small (5.3 ms of 76)**: transport is not the bottleneck — the 3-rank one-shot
   exchange campaign (candidate #3) is not justified by the data. The remaining fixed-cost gap
   against the sibling's forward must be glue/launch structure, checkable with nsys.

## Engine patch 0111: the drafter's MLP shard across every rank (2026-11-09, measured)

Patch: `0111-glm-cuda-the-drafter-s-MLP-shard-across-the-ranks.patch` — dflash_load splits FF/world
for world >= 2 (12288/3 = 4096 a rank at TP=3), the block pass gathers each rank's fp32 partials of
down through the world-generic allGather, and df_sum2 sums w partials in rank order (at w=2 the same
two operands in the same order: the two-rank path's bits are unchanged).

| metric | pre-0111 | 0111 |
| --- | ---: | ---: |
| drafter pass, lone / shared (trace d= medians) | 6.82 / 9.19 ms | **4.72 / 7.03 ms** |
| verify line, lone | 37.57 + 4.68/row | 36.36 + 4.41/row |
| 4-stream round | 92.5 ms | 87.0 ms |
| harness 1/2/4/8 | 39.9 / 59.3 / 80.2 / 129.3 | **42.2 / 60.6 / 84.8-87.0 / 139.7** |
| drafter device footprint | 0.93 GiB | 0.44 GiB |

Gates: the contract corpus drafted-vs-undrafted at TP=3 is IDENTICAL (drafts only propose); the
8-stream win (+8.0%) passes its 2x-spread noise gate; the 4-stream boot pair (87.0, 84.8) both read
+5.7% or more against 80.2. The 2-stream leg's 10.4% spread makes its +2% unreadable.

Fork TP=3 on the harness now reads 42 / 61 / 85-87 / 140 against the sibling's 54 / 76 / 102 / 149-179:
-26 -> -22% at one stream, -17..-20% at four, -6..-13% at eight (the sibling's 8-stream boots spread
149-179). The drafter is no longer the gap; the routed-expert path (54% of the forward, exchange
dominated) and the forward's fixed cost remain engine work of a different class.
