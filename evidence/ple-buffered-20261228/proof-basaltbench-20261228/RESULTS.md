# PR #5134 base-vs-candidate proof — basalt-bench (maintainer method), 2026-12-28

LLM: Hy4.1-Flash NVFP4, pack `/srv/pack-ext4/Hy4.1-flash-NVFP4.basalt` (ext4),
GPU0 RTX PRO 6000 (guest VM). Method: `basalt-bench.current`
`-t conv,struct,prose --seed 1 -r 2 -o json --kv int8` (engine-internal
`decode_ms` timing, ctx auto 8316, thinking off via fixtures). Engines:
base = upstream `/srv/llm-tools/basalt-hy41-upstream/bin/basalt`;
candidate = `basalt.buffered-v3-20261228` (PR #5134 build). Order ABBA for
the key pair + candidate-direct control. Window 2026-12-28 22:44–22:53 UTC.
Raw JSONs, engine logs, cells.tsv (wall times) in `evidence/`.

Token-weighted decode tok/s (total tokens / total decode time, the
maintainer community metric) and per-fixture means:

| arm | weighted tok/s | conv | struct | prose | wall/cell |
|---|---|---|---|---|---|
| base-direct (upstream) ×2 | 236,42 | 153,4 | 327,8 | 120,6 | 109/111 s |
| cand-buffered rc0 ×2 | **239,27** | 159,6 | 329,3 | 121,3 | 110/108 s |
| cand-direct control ×1 | 236,95 | 157,0 | 326,5 | 120,4 | 110 s |

Reading: candidate-buffered is +1,2 % vs base-direct token-weighted —
inside run scatter (one cold conv rep at 139,2 tok/s in base_direct_2).
Candidate-direct control equals base (+0,2 %): the patch does not change
the default `direct` path. Claim for PR #5134: **no ext4 regression with
the maintainer's own method**; buffered ≈ direct on ext4 (earlier
hy_bench2 matrix: also neutral). Concurrency C1–C4 is not part of
basalt-bench decode fixtures; it is covered by matrix v5 (agent-mix).
Prod `basalt-hy41` restored and verified `loaded:true` after the run.
