#!/usr/bin/env python3
"""Supervise repeated CPU PME evaluations or dynamics on macOS."""

import argparse
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic


def host_free_percent() -> int:
    output = subprocess.check_output(["/usr/bin/memory_pressure", "-Q"], text=True, timeout=3)
    match = re.search(r"free percentage: (\d+)%", output)
    if match is None:
        raise RuntimeError("could not measure system-wide free memory")
    return int(match[1])


def supervise(command: list[str], args) -> int:
    free = host_free_percent()
    min_free, peak_rss = free, 0
    if free < args.min_start_free_percent:
        raise RuntimeError(f"initial host free {free}% below {args.min_start_free_percent}%")
    rss_limit = args.max_rss_gib * 1024 ** 3
    start = monotonic()
    with subprocess.Popen(command) as child:
        print(f"PME guard start pid={child.pid} host_free_pct={free}", file=sys.stderr, flush=True)
        try:
            while child.poll() is None:
                rss_result = subprocess.run(["/bin/ps", "-o", "rss=", "-p", str(child.pid)],
                                            capture_output=True, text=True, timeout=3)
                if rss_result.returncode and child.poll() is not None:
                    break
                rss = 1024 * int(rss_result.stdout)
                free = host_free_percent()
                min_free, peak_rss = min(min_free, free), max(peak_rss, rss)
                if rss > rss_limit or free < args.min_free_percent:
                    raise RuntimeError(f"PME memory guard stopped child: RSS {rss} bytes, system free {free}%")
                if args.max_phase_seconds is not None and monotonic() - start > args.max_phase_seconds:
                    raise RuntimeError(f"PME time limit exceeded {args.max_phase_seconds} seconds")
                try:
                    child.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
            print(f"PME guard end exit={child.returncode} elapsed_s={monotonic() - start:.2f} "
                  f"sampled_peak_rss_bytes={peak_rss} min_host_free_pct={min_free}",
                  file=sys.stderr, flush=True)
    return child.returncode


def isolated_dynamics(command: list[str], args) -> int:
    with TemporaryDirectory(prefix="pme-phases-") as directory:
        bands: dict[str, float] = {}
        for phase in ("coarse", "fine"):
            band = Path(directory) / f"{phase}.txt"
            phase_args = ["--phase", phase, "--drift-file", str(band)]
            if phase == "coarse" and args.checkpoint is not None:
                phase_args += ["--checkpoint", str(args.checkpoint), "--checkpoint-step", str(args.checkpoint_step)]
            status = supervise([*command, *phase_args], args)
            if status != 0:
                return status
            bands[phase] = float(band.read_text())
        if any(not 0 <= band < float("inf") for band in bands.values()):
            raise RuntimeError("PME phase returned an invalid energy deviation")
        if bands["fine"] > 0.4 * bands["coarse"] + 1e-11:
            raise RuntimeError("halving dt did not improve the NVE energy band as expected")
        prefix_time = args.comparison_steps * args.dt_ps
        print(f"PASS dt_halving coarse_drift={bands['coarse']} fine_drift={bands['fine']} "
              f"matched_time_ps={prefix_time}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repeats", nargs="*", type=int, metavar="REPEATS", help="NX NY NZ")
    parser.add_argument("--dynamics", action="store_true", help="advance a physical-unit NVE trajectory")
    parser.add_argument("--steps", type=int, default=2, help="coarse steps, or additional steps with --resume")
    parser.add_argument("--dt-ps", type=float, default=0.002, help="coarse timestep for a new trajectory")
    parser.add_argument("--checkpoint", type=Path, help="save one coarse step")
    parser.add_argument("--checkpoint-step", type=int, default=1, help="coarse step to save")
    parser.add_argument("--comparison-steps", type=int, help="coarse prefix length for timestep halving")
    parser.add_argument("--isolate-phases", action="store_true", help="run coarse and fine phases in separate Julia processes")
    parser.add_argument("--resume", type=Path, help="continue a saved trajectory in a fresh Julia process")
    parser.add_argument("--julia", default="julia", help="name or path of the Julia executable")
    parser.add_argument("--min-start-free-percent", type=int, default=82)
    parser.add_argument("--min-free-percent", type=int, default=22)
    parser.add_argument("--max-rss-gib", type=float, default=14)
    parser.add_argument("--max-phase-seconds", type=float, help="wall time limit for each child")
    args = parser.parse_args()
    if args.resume:
        if not args.dynamics or args.repeats or args.checkpoint:
            parser.error("--resume requires --dynamics and supplies the repeat counts and timestep")
    elif len(args.repeats) != 3 or not all(rep > 0 for rep in args.repeats):
        parser.error("provide three positive repeat counts")
    if args.checkpoint and not args.dynamics:
        parser.error("--checkpoint requires --dynamics")
    if (args.isolate_phases or args.comparison_steps is not None) and (not args.dynamics or args.resume):
        parser.error("isolated phases and a comparison prefix require a new dynamics run")
    if args.steps <= 0 or not 0 < args.dt_ps < float("inf"):
        parser.error("steps and timestep must be positive and finite")
    if args.comparison_steps is None:
        args.comparison_steps = args.steps
    if not 1 <= args.comparison_steps <= args.steps:
        parser.error("comparison prefix must be within the trajectory")
    if not 1 <= args.checkpoint_step <= args.steps or (args.checkpoint_step != 1 and not args.checkpoint):
        parser.error("checkpoint step must be within the trajectory and requires --checkpoint")
    if not (0 < args.min_free_percent <= args.min_start_free_percent <= 100
            and 0 < args.max_rss_gib < float("inf")):
        parser.error("provide valid positive memory thresholds")
    if args.max_phase_seconds is not None and not 0 < args.max_phase_seconds < float("inf"):
        parser.error("wall time limit must be positive and finite")
    if sys.platform != "darwin":
        parser.error("the memory guard requires macOS")

    # The launcher may exit or use a different PID. Resolve the actual executable first.
    julia = subprocess.check_output(
        [args.julia, "--startup-file=no", "-e", 'print(joinpath(Sys.BINDIR, "julia"))'],
        text=True, timeout=30,
    ).strip()
    script = "repeated_cpu_pme_dynamics.jl" if args.dynamics else "repeated_cpu_pme.jl"
    benchmark = Path(__file__).resolve().with_name(script)
    project = benchmark.parents[2]
    command = [julia, "--threads=1", "--startup-file=no", f"--project={project}", str(benchmark)]
    driver_args = list(map(str, args.repeats))
    if args.resume:
        driver_args = ["--resume", str(args.resume), str(args.steps)]
    elif args.dynamics:
        driver_args.extend((str(args.steps), str(args.dt_ps), "--comparison-steps", str(args.comparison_steps)))
        if args.isolate_phases:
            return isolated_dynamics([*command, *driver_args], args)
        if args.checkpoint:
            driver_args.extend(("--checkpoint", str(args.checkpoint), "--checkpoint-step", str(args.checkpoint_step)))
    return supervise([*command, *driver_args], args)


if __name__ == "__main__":
    sys.exit(main())
