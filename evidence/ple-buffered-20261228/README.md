# Raw evidence for the `--ple-io buffered` PR

- Candidate: `870fca6dbb` (clean checkout, branch `p16/ple-io-buffered-current`)
- Baseline: `7dba4eec82`
- `A1,B1,B2,A2.json`, `*.err`: ABBA `basalt-bench` runs (`-t conv,struct,prose --seed 1`, ext4 pack, 450 W, `--kv int8`, context 8316, 20992 expert slots on primary GPU).
- `G_A.out`, `G_B.out`: greedy token identity check (64 generated tokens; `diff -u` empty).
- `provenance.txt`: SHA-256 of the exact engine and bench binaries used.
- `final.log`: run order and prod restore.
- `matrix-summary.md`: guest storage/mode matrix from the earlier verification pass.
