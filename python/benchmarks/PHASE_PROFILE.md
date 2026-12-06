# M5 dynamics phase measurements

Run from the repository root using the SDK and built Metal bridge. The authored
profile also needs the Studio backend, OpenMM, and ParmEd.

```sh
PYTHONPATH=python python python/benchmarks/laptop_phase_profile.py \
  --model neutral --shape 250 200 200 --native-profile combined \
  --warmup 2 --samples 6 --rebuild-samples 0 --allow-large --memory-guard
PYTHONPATH=python:studio/backend python python/benchmarks/laptop_phase_profile.py \
  --model authored --export-samples 12
```

Use `--model dsf` for cutoff DSF with the same periodic lattice. Use
`--native-profile split --samples 3` for diagnostic Metal command-buffer
separation, or omit the native profiler for host-only timings. `--plain`
times the uninstrumented step. JSON output includes sample counts, medians,
p95, and lifetime process RSS. The seeded perturbed lattice and 1 fs integrator
match the [main benchmark](README.md). Setup uses the same candidate builder.

## Measured wall and GPU intervals

Apple M5, 24 GiB unified memory. All times below are independent medians in
milliseconds. A dash indicates that interval was absent from that run.

| Model and atoms | Samples | Step | Host integration | Host skin check | Native pair + reduction GPU command |
| --- | ---: | ---: | ---: | ---: | ---: |
| LJ 10,000 | 30 | 1.624 | 0.218 | 0.163 | — |
| LJ + DSF 10,000 | 30 | 1.631 | 0.222 | 0.162 | — |
| LJ 100,000 | 30 | 10.018 | 2.252 | 1.498 | — |
| LJ + DSF 100,000 | 30 | 8.758 | 2.000 | 1.491 | — |
| LJ 1,000,000 | 10 | 78.68 | 21.38 | 14.88 | 38.76 |
| LJ + DSF 1,000,000 | 10 | 118.56 | 26.91 | 18.32 | 66.64 |
| LJ 10,000,000 | 6 | 1,004.79 | 216.07 | 147.21 | 577.75 |
| LJ + DSF 10,000,000 | 6 | 1,066.16 | 214.91 | 147.18 | 674.19 |

The 10M native pack, submit/wait, and force readback medians were 10.49,
578.56, and 14.59 ms for LJ and 10.74, 674.87, and 14.46 ms with DSF.
Submit/wait overlaps GPU time. Peak process RSS was 2.454 and 2.488 GiB,
respectively, with at least 74% system-wide free memory sampled by the guard.
Step p95 was 1,093.49 and 1,121.89 ms. These host-stepped profiling windows
had different device timings from earlier runs. Compare optimization speedups
using matched runs.

Split diagnostics measured 1M LJ pair/reduction at 51.64/0.04 ms and DSF at
65.07/0.07 ms (ten steps each). At 10M they measured 523.60/0.50 ms for LJ
and 562.56/0.35 ms for DSF (three steps each). Splitting the commands adds
synchronization and was timed in separate processes. The command durations
include overhead and cannot be added to timings from combined mode. Earlier
host-only 1M runs measured 98.81 and 99.11 ms/step. Forced periodic rebuilds
there took 124.14/126.91 ms, including 31.06/32.44 ms binning,
30.60/30.47 ms stable sort, 52.70/53.48 ms remaining candidate work, and
6.09/6.97 ms native creation for LJ/DSF.

An independent 1,086-site authored aqueous TIP3P and NaCl workload used OpenMM
8.6.1 Reference PME and ParmEd 4.3.1 in a 2.25 nm cube. Across 30 steps, the
median was 17.905 ms, including 17.546 ms inside the OpenMM adapter,
0.038 ms history, 0.071 ms metrics, and 0.256 ms host integration and
residual. A separate 12-sample run wrote one DCD frame at a 0.130 ms median
including encoding and file close. This measures buffered I/O.
