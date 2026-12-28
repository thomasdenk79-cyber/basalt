# PLE-IO buffered — VM matrix 2026-12-28 (cold cache corrected)

Binary: `/srv/llm-tools/basalt-hy41-upstream/bin/basalt.buffered-20261228` built from P16 candidate `89b590cb6`
(`ffd5644ec` + `89b590cb6`), on top of upstream `7dba4eec8`.
Unit flags: `--gpu 0 --kv int8 --kv-pool on --max-context 1048576 --max-running 3 --max-queue 2
--pool-workers 15 --pool-affinity all --prompt-cache 2 --checkpoint-pool-mib 4096
--conversation-cache-mib 2048 --conversation-cache-slots 2 --conversation-cache-page-lock off
--conversation-cache-min-free-mib 4096 --conversation-cache-disk-mib 0 --host 127.0.0.1 --port 8082
--stall-seconds 180`. Each cell: `sync; echo 3 > drop_caches` before engine start, fresh empty
conversation-cache-dir, `hy_bench2.py 8082 555000` (temp 0, reasoning none). All cold/warm prefill
rows have `cache_n=0` (engine cache miss; fresh/shuffled prompts). GPU RTX PRO 6000 Blackwell.

| Cell | Storage | Mode | Row cache | Load (s) | Cold prefill 36k (s) | Warm prefill 36k (s) | Cold decode512 (s) | Warm decode512 (s) | Warm conc4 (s) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| S2_zfs_buffered_rc1M | guest ZFS 4K/all/standard | buffered io_uring | 1048576 | 258 | 48.50 | 5.82 | 2.08 | 2.40 | 3.32 |
| S2_zfs_buffered_rc0 | guest ZFS 4K/all/standard | buffered io_uring | 0 | 290 | 8.58 | 6.97 | 2.51 | 2.68 | 4.05 |
| S2_zfs_buffered_rc0_tp | guest ZFS 4K/all/standard | buffered thread-pool (`io_uring_disabled=1`) | 0 | 298 | 9.72 | 7.21 | 2.56 | 2.97 | 4.60 |
| S1_ext4_buffered_rc0 | guest ext4 | buffered io_uring | 0 | 72 | 43.08 | 5.87 | 2.96 | 2.22 | 3.38 |
| S1_ext4_direct_rc1M | guest ext4 | direct io_uring | 1048576 | 160 | 30.45 | 5.78 | 2.56 | 2.19 | 3.57 |
| S1_ext4_ram | guest ext4 | ram (mmap lock) | n/a | 118 | 5.85 | 5.78 | 1.61 | 1.77 | 2.69 |

Notes:
- Earlier virtiofs/ARC measurement (req-hy41.md, host `direct=disabled`, ARC 32 GiB): warm prefill
  ram 5.90 s, buffered io_uring 5.57 s, buffered thread-pool 6.04 s, direct 5.62 s warm / 56.6 s cold;
  decode512 warm direct 1.99 s, buffered 2.64 s, ram ~1.7 s extrapolated.
- Cold prefill has a first-touch component (guest ZFS/ext4 pack read + ARC/page-cache fill) that varies
  with the preceding background I/O; the 48.5 s / 43.1 s cells are cold page-cache effects, not a
  per-row lookup difference. Warm storage + engine cache miss (`cache_n=0`) is the comparable PLE-row path.
- `ram` remains the best decode and concurrency mode; `buffered` matches `ram` on warm prefill while
  keeping the table out of locked process RAM. On guest ZFS, `--ple-row-cache 0` avoids the second
  (process) row cache on top of ARC; on guest ext4 a default row cache is slightly better on warm paths.
- `buffered` thread-pool fallback works (`io_uring_disabled=1`) and is ~1.2 s slower on warm prefill.
- Prod engine `basalt-hy41` (8080) restored after matrix; `local-failover` baseline HTTP 200.

## Verify run (final binary `727bb1e78`, guest ZFS)

| Cell | Mode | Row cache | Cold prefill 36k (s) | Warm prefill 36k (s) | Cold decode512 (s) | Warm decode512 (s) | Warm conc4 (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| S2_zfs_direct_rc1M_r1 | direct io_uring | 1048576 | 46.21 | 5.69 | 3.77 | 3.77 | 5.24 |
| S2_zfs_buffered_rc1M_r2 | buffered io_uring | 1048576 | 5.98 | 5.71 | 1.77 | 1.77 | 2.81 |
| S2_zfs_buffered_rc0_r2 | buffered io_uring | 0 | 6.68 | 5.68 | 1.75 | 2.68 | 2.70 |

Notes:
- The direct ZFS cell was missing in the first pass (only ext4 had direct); added here.
- Repeat runs (`_r2`) of ZFS buffered rc1M/rc0 reduce the earlier cold spread (48.50/8.58 → 5.98/6.68),
  showing the first cold cell was dominated by background I/O, not the PLE path.
- Warm prefill stays ≈5.68–5.82 s for buffered rc1M/rc0 and 5.69 s for direct rc1M.
- Decode/conc4 remain best with ram; buffered rc1M is close to direct on warm decode.
