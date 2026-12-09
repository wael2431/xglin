#!/usr/bin/env python3
"""3-second Raspberry Pi 5 telemetry collector streaming only the 10 requested fields."""

import argparse
import csv
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
import psutil

STOP_REQUESTED = False

FIELDNAMES = [
    "timestamp",
    "session_id",
    "phase",
    "temp_c",
    "freq_mhz",
    "cpu_pct",
    "mem_pct",
    "load1",
    "procs_running",
    "throttled",
]


def handle_stop(signum: int, frame: object) -> None:
    global STOP_REQUESTED
    STOP_REQUESTED = True


def read_temp_c() -> float:
    temp_path = Path("/sys/class/thermal/thermal_zone0/temp")
    if temp_path.exists():
        return round(int(temp_path.read_text().strip()) / 1000.0, 2)
    temps = psutil.sensors_temperatures()
    for key in ("cpu_thermal", "rp1_adc", "coretemp"):
        if key in temps and temps[key]:
            return round(temps[key][0].current, 2)
    return 0.0


def read_freq_mhz() -> float:
    freq_path = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
    if freq_path.exists():
        return round(int(freq_path.read_text().strip()) / 1000.0, 1)
    freq = psutil.cpu_freq()
    return round(freq.current, 1) if freq and freq.current else 0.0


def read_procs_running() -> int:
    stat_path = Path("/proc/stat")
    if stat_path.exists():
        for line in stat_path.read_text().splitlines():
            if line.startswith("procs_running "):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return int(parts[1])
    running = 0
    for proc in psutil.process_iter(["status"]):
        try:
            if proc.info.get("status") == psutil.STATUS_RUNNING:
                running += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return running


def read_throttled() -> str:
    try:
        out = subprocess.check_output(
            ["vcgencmd", "get_throttled"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=1.0,
        ).strip()
        # Expected format: "throttled=0x0"
        if "=" in out:
            return out.split("=", 1)[1].strip()
        return out
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        return "0x0"


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream 3s Pi 5 telemetry (10 columns) over stdout.")
    parser.add_argument("--interval", type=float, default=3.0, help="Sampling interval in seconds (default: 3.0)")
    parser.add_argument("--duration", type=float, default=0.0, help="Run duration in seconds (0 = until stopped)")
    parser.add_argument("--samples", type=int, default=0, help="Max rows to emit (0 = unlimited)")
    parser.add_argument("--session-id", type=str, default="session_1", help="Session identifier")
    parser.add_argument("--phase", type=str, default="default", help="Workload or app phase tag")
    args = parser.parse_args()

    signal.signal(signal.SIGINT, handle_stop)
    signal.signal(signal.SIGTERM, handle_stop)

    # Prime non-blocking CPU measurement before first tick
    psutil.cpu_percent(interval=None)

    writer = csv.writer(sys.stdout)
    writer.writerow(FIELDNAMES)
    sys.stdout.flush()

    start_mono = time.monotonic()
    emitted = 0

    while not STOP_REQUESTED:
        tick_start = time.monotonic()
        if args.duration > 0 and (tick_start - start_mono) >= args.duration:
            break
        if args.samples > 0 and emitted >= args.samples:
            break

        temp_c = read_temp_c()
        freq_mhz = read_freq_mhz()
        cpu_pct = round(float(psutil.cpu_percent(interval=None)), 2)
        mem_pct = round(float(psutil.virtual_memory().percent), 2)
        load1 = round(float(os.getloadavg()[0]), 2)
        procs_running = read_procs_running()
        throttled = read_throttled()

        row = [
            time.strftime("%Y-%m-%d %H:%M:%S"),
            args.session_id,
            args.phase,
            temp_c,
            freq_mhz,
            cpu_pct,
            mem_pct,
            load1,
            procs_running,
            throttled,
        ]
        writer.writerow(row)
        sys.stdout.flush()
        emitted += 1

        elapsed = time.monotonic() - tick_start
        sleep_for = max(0.0, args.interval - elapsed)
        if sleep_for > 0 and not STOP_REQUESTED:
            time.sleep(sleep_for)

    print(f"[collector] Done ({emitted} rows).", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()