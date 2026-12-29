# Matrix v5 — END TABLE (warm steady-state, final)

LLM/Pack/GPU: Hy4.1-Flash-NVFP4 (`/srv/pack-ext4/` bzw. `/srv/engram-test/Hy4.1-flash-NVFP4.basalt`, 148 GiB file, Engram 59.0 GiB) GPU0 RTX PRO 6000 + Qwen4-35B-A3B-NVFP4 (VirtioFS pack) GPU1 RTX 3500 Ada (guest). Guest VM `p16-ubuntu2604`, engine port 8082 (prod stopped by script trap, restored after). Method: `ple-rowcache-isolation-matrix.sh` v5 WARM — per config engine restart, warmup ≥16 prompts/≥180 s (disjoint seeds), pass1+pass2 diverse agent-mix (disjoint seeds, ~2.3k tok prompts, max_out 128), then repeated hy_bench2 (same prompts). Reported = pass2_stable. NO drop_caches/ARC cap in agent regime. Window 2026-12-28T22:57Z–2026-12-29T01:15Z. Raw: `summary-20261228-225729.tsv` in this dir (guest OUT `/srv/ple-rowcache-matrix/20261228-225729`).

## Hy4.1-Flash-NVFP4 (GPU0) — pass2_stable

| Storage | Mode | RC | Load s | Prefill ms | C1 dec/e2e | C2 dec/e2e | C3 dec/e2e | C4 dec/e2e | RepC1 | RepC4e2e | Status |
|---|---|---:|---:|---:|---|---|---|---|---:|---:|---|
| ext4 | buffered | 0 | 36 | 467.1 | 159.3/51.2 | 76.1/58.1 | 42.7/55.0 | 37.3/58.0 | 323.5 | 181.5 | pass2_stable |
| ext4 | buffered | 1048576 | 38 | 665.5 | 165.6/41.1 | 67.5/42.5 | 30.5/44.7 | 57.0/43.9 | 321.3 | 176.6 | pass2_stable |
| ext4 | direct | 0 | 37 | 5466.8 | 154.5/6.1 | 34.7/6.1 | 5.5/6.0 | 30.8/6.2 | 253.9 | 112.4 | pass2_stable |
| ext4 | direct | 1048576 | 36 | 1626.3 | 152.0/18.5 | 57.7/20.3 | 17.5/19.2 | 45.8/16.8 | 320.9 | 169.9 | pass2_stable |
| ext4 | ram | 0 | 59 | 444.1 | 162.2/52.4 | 75.8/53.0 | 40.5/58.5 | 66.3/60.8 | 320.4 | 194.5 | pass2_stable (rerun) |
| ext4 | ram | 1048576 | 50 | 437.4 | 167.6/53.7 | 81.9/62.3 | 43.8/63.7 | 56.8/55.7 | 333.9 | 196.0 | pass2_stable (rerun) |
| zfs | buffered | 0 | 112 | 820.2 | 154.2/34.6 | 67.5/38.4 | 31.1/42.1 | 27.3/43.5 | 274.2 | 148.6 | pass2_stable |
| zfs | buffered | 1048576 | 39 | 483.2 | 136.7/46.7 | 71.7/54.4 | 39.0/57.0 | 55.3/53.7 | 339.6 | 161.5 | pass2_stable |
| zfs | direct | 0 | 36 | 7532.5 | 94.5/4.3 | 22.4/4.4 | 4.0/4.5 | 4.2/4.6 | 174.3 | 86.7 | pass2_stable |
| zfs | direct | 1048576 | 38 | 2751.5 | 165.6/11.6 | 40.1/11.8 | 11.7/12.7 | 37.9/12.1 | 243.2 | 131.4 | pass2_stable |
| zfs | ram | 0 | 214 | 433.1 | 172.7/55.5 | 78.8/61.1 | 42.1/62.6 | 66.1/61.8 | 334.4 | 199.4 | pass2_stable (rerun) |
| zfs | ram | 1048576 | 165 | 436.4 | 186.1/55.4 | 72.6/62.3 | 44.5/64.6 | 71.3/61.3 | 334.0 | 195.5 | pass2_stable (rerun) |

RAM cells ext4/zfs × rc0/rc1M: all four `engine_exited` in v5 (root cause: orchestrator io_uring probe leak 98.7 GiB RSS in guest — see memory Nachtrag). ext4 ram rc0 did place the table (`placed n-gram table 59.0GiB`) before the 900 s READY timeout under swap storm. **Ram-rerun DONE 2026-12-29T01:23–01:48Z** (same script/configs, guest waiter, drop_caches + RAM gate before start; OUT `/srv/ple-rowcache-matrix/20261229-012307-ramrerun`, raw `summary-ramrerun-20261229-012307.tsv` in this dir) — rows above. rc-inert-in-ram confirmed on Hy too (rc0 vs rc1M: RepC1 320.4/333.9 ext4, 334.4/334.0 zfs — within scatter).

## Engram RAM-pinned vs SSD reads (Hy4.1, from engine `placed` + cumulative `ple io` log lines)

| Mode | Engram pinned in RAM | Row-cache (1M) | Page reads (cum, warmup+p1+p2+rep) | Read p50/p99 | Blocked total |
|---|---:|---|---:|---|---:|
| ram | **59.0 GiB** (whole table, `placed n-gram table 59.0GiB`) | unused (code: ram path memcpy direct, cache never init) | 0 (no file reads after pin) | — | — |
| buffered rc0 | 0 GiB (OS page cache only; ext4 resid 116.64 GiB/78.9% sampled resident) | off | ext4: 30.66M reads/125.6 GB (mostly pagecache) p50 178µs; zfs: 19.80M/81.1 GB p50 441µs | 178µs/1.5ms (ext4), 441µs/6.1ms (zfs) | 97.5 s (ext4), 187.5 s (zfs) |
| buffered rc1M | 0 GiB | ~0.1 GiB (1M×96B≈92MiB+index, lazy, **full 1048576/1048576**, hit 67.8–69.0%) | ext4: 14.10M/57.7GB; zfs: 10.06M/41.2GB | 587µs/3.3ms; 485µs/4.9ms | 97.8–138.7 s |
| direct rc0 | 0 GiB | off | ext4: 15.42M/63.2GB O_DIRECT; zfs: 12.99M/53.2GB O_DIRECT (ARC bypass) | 3571µs/11.2ms; 5636µs/27.4ms | 562.5 s; 749.9 s |
| direct rc1M | 0 GiB | ~0.1 GiB (**full**, hit 69.6–70.5%) | ext4: 8.62M/35.3GB; zfs: 7.25M/29.7GB | 1441µs/10.3ms; **3093µs/26.6ms** | 262.3 s; 339.3 s |

**Row-cache answer (code + data):** In ram mode the reader never consults the cache (`open_ram` sets `mapped_data`, `issue()` ram branch does direct memcpy; cache init only in file `open()`), and hot size is capped ~0.1 GiB. 1M rows is only 0.15% of the ~660M-row table (96 B/row). In v5 the cache **fills completely** (used=capacity) with cumulative hit rate ~68–71% — the 30% misses are new/diverse rows (pass seeds disjoint by design; warmup does not warm measure rows). On ZFS-direct those misses cost p50 3.1ms/p99 26.6ms O_DIRECT page reads (ARC bypassed), hence direct+rc1M stays slow despite warm engine. Buffered misses hit ARC/pagecache (p50 ~0.5ms). Qwen empirical rc-in-ram: ram rc0 repC1 395.4 vs ram rc1M 395.6 tok/s (identical) — confirms code reading.

`resid_gib` (mincore) = page-cache sampling of the pack file. On ZFS it is structurally 0.00 (data in ARC, not mincore-visible) — artifact, NOT pinned RAM. Guest `engramtest/pack`: primarycache=all, recordsize=4K, direct=standard.

## Qwen4-35B-A3B-NVFP4 (GPU1, VirtioFS) — pass2_stable

| Mode | RC | Load s | Prefill ms | C1 dec/e2e | C2 dec/e2e | C3 dec/e2e | C4 dec/e2e | RepC1 | RepC4e2e | Note |
|---|---:|---:|---:|---|---|---|---|---:|---:|---|
| direct | 0 | 40 | 4009.1 | 90.2/11.0 | 88.4/14.9 | 86.0/13.1 | 82.8/8.7 | 276.1 | 121.5 |  |
| direct | 1048576 | 70 | 1415.6 | 101.5/24.8 | 110.1/28.6 | 102.7/29.7 | 93.2/26.4 | 393.5 | 172.0 |  |
| ram | 0 | 100 | 683.7 | 111.8/44.0 | 108.0/47.1 | 103.2/47.9 | 100.8/45.7 | 395.4 | 156.8 | Engram pinned 10.7 GiB |
| ram | 1048576 | 101 | 695.6 | 103.9/38.9 | 109.3/40.2 | 111.4/38.6 | 99.2/39.6 | 395.6 | 157.5 | Engram pinned 10.7 GiB |
| default | na | 70 | 1405.7 | 99.8/32.4 | 97.0/28.4 | 102.4/25.3 | 108.6/28.1 | 393.1 | 170.2 | prod-like baseline (no ple flags) |
| buffered | 0/1048576 | — | — | — | — | — | — | — | — | n/a (Ada engine --help has no buffered; correctly skipped) |

## Reading (owner questions)

- **ext4 buffered vs direct+rc1M (repeated C1):** 321.3 vs 320.9 tok/s — buffered saves the 59.0 GiB RAM pin for ~0 tok/s on repeated prompts; diverse e2e/prefill still clearly buffered (C4e2e 43.9 vs 16.8, prefill 666 vs 1626 ms).
- **ZFS:** buffered wins everywhere warm (repC1 +40% rc1M / +57% rc0 vs direct, prefill −82…−89%); direct+rc1M still bad because ~30% diverse misses go O_DIRECT past the ARC (see cum stats). ZFS buffered rc0 load 112 s vs rc1M 39 s = ARC carryover from previous cell (load is warm-context only).
- **ram measured (Hy rerun + Qwen):** Hy prefills 433–444 ms (best tier, vs buffered 467–820 / direct rc1M 1626–2752), RepC1 320.4–334.4 tok/s (top tier with buffered; zfs buffered rc1M 339.6 marginally above ram rc1M 334.0, within scatter), RepC4e2e 194.5–199.4 (best). Qwen: prefills 684 vs 4009 ms (direct rc0), repC1 395 vs 276 tok/s.

## basalt-bench / BetterBench (comparable programs) — status

- **basalt-bench (maintainer method), ext4 proof 2026-12-28 22:44–22:53 UTC** (candidate `basalt.buffered-v3-20261228`, `-t conv,struct,prose -r 2 --kv int8`, token-weighted): base-direct 236.42 vs cand-buffered rc0 **239.27** vs cand-direct 236.95 tok/s → no ext4 regression. Evidence: `../pr5134-base-vs-candidate-basaltbench/`.
- **basalt-bench per-cell runset for THIS matrix: DONE 2026-12-29T01:50–02:11Z** (candidate binary, `-t conv,struct,prose -r 2 --kv int8`, token-weighted Σtokens/Σdecode-time; raw `benchset-20261229-015010/` in this dir):
  - ext4: buffered rc0 **238.9** | buffered rc1M **241.6** | direct rc1M **234.5** | ram rc0 **241.7** tok/s → buffered rc1M +3.0 % vs direct, ≈ ram.
  - zfs rc1m pair as rep-means: buffered **146.8** vs direct **145.1** tok/s — but both cells scatter rep1 ≈106–108 (cold) vs rep2 ≈230 (warm), so the mean is no steady-state value; warm reps ≈equal (~230 both). zfs buffered rc0 **82.1** tok/s is stable across both reps (81.4/82.8): a real row-cache effect on guest-ZFS-4K (buffered without 1M cache stays slow even warm), not a cold-order artifact. Load/wall carryover is separate (first zfs cell wall 324 s). Unlike the agent-mix diverse prefill/e2e gap above; methods differ, do not mix.
- **BetterBench:** no Hy4.1 VM numbers yet (parity profile implementation queued to Nano; frozen def94b3 inputs on guest `/srv/llm-tools/ds-ab-20261229/`). Not in v5 — v5 used agent-mix diverse + hy_bench2 repeated (internal harness, not cross-comparable).

## Caveats

- Cells 1–8 ran with the (killed) probe leak as RAM neighbour (98.7 GiB RSS until 01:42Z); gaps are 40–850%, conclusion-stable, disclosed here and in memory.
- Qwen cumulative hit% not captured in serve logs (io_report only in CLI report path) — Qwen rc effect is read from measured rows only.
- Decode medians (C1–C4) and e2e aggregates are different quantities (queueing/prefill included in e2e); repeated columns are the primary row-cache metric.
