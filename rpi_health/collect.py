#!/usr/bin/env python3
"""
collect.py - telemetry logger (run on the Pi).  Writes the agreed CSV schema:

  timestamp, session_id, phase, temp_c, freq_mhz, cpu_pct, mem_pct, load1, procs_running, throttled

  python3 collect.py --out telemetry.csv --minutes 30                 # record the real app (phase=natural)
  python3 collect.py --out telemetry.csv --minutes 30 --scenario cycle   # + scripted CPU phases

* Every run is ONE session (new session_id). Restart after a crash = new session: a gap inside a
  session would produce garbage deltas.
* Memory is never induced: the memory dynamics come from the real application on the board.
  `cycle` only adds CPU/thermal phases (idle, one core, all cores, bursty, cool-down) so the
  thermal states are present in the data.
* --interval must equal INTERVAL_S in features.py (default 2.0 s).
* throttled = 0/1 from `vcgencmd get_throttled` (bits 0-3, now); empty if vcgencmd is missing.
"""
import argparse
import csv
import multiprocessing as mp
import os
import random
import sys
import time
from pathlib import Path

from telemetry import COLUMNS, Telemetry, read_throttled, vcgencmd_available

DEFAULT_INTERVAL = 2.0
PHASE_CPU = {"idle": (0, False), "cooldown": (0, False), "cpu_single": (1, False),
             "cpu_load": (min(4, os.cpu_count() or 4), False),
             "bursty": (min(4, os.cpu_count() or 4), True)}          # (busy processes, bursty?)
CYCLE = [("idle", 60), ("cpu_single", 60), ("cpu_load", 180), ("cooldown", 120),
         ("bursty", 120), ("cpu_load", 180), ("cooldown", 120)]


def _burn(stop, bursty):
    while not stop.is_set():
        end = time.perf_counter() + (random.uniform(2, 8) if bursty else 1.0)
        while time.perf_counter() < end:
            pass
        if bursty:
            stop.wait(random.uniform(2, 8))


class CpuLoad:
    def __init__(self):
        self.stop, self.procs = None, []

    def end(self):
        if self.stop is not None:
            self.stop.set()
        for p in self.procs:
            p.join(timeout=3)
            if p.is_alive():
                p.terminate()
        self.stop, self.procs = None, []

    def start(self, phase):
        self.end()
        n, bursty = PHASE_CPU.get(phase, (0, False))
        self.stop = mp.Event()
        self.procs = [mp.Process(target=_burn, args=(self.stop, bursty), daemon=True) for _ in range(n)]
        for p in self.procs:
            p.start()


def collect(out, minutes, interval, session, scenario, abort_temp):
    session = session or time.strftime("pi_%Y%m%d_%H%M%S")
    schedule = CYCLE if scenario == "cycle" else [("natural", 10 ** 9)]
    if not vcgencmd_available():
        print("[collect] WARNING: vcgencmd not found -> the `throttled` column will be EMPTY "
              "(install raspi-utils / libraspberrypi-bin). The firmware cross-check is disabled.", file=sys.stderr)
    tele, load = Telemetry(), CpuLoad()
    new_file = not Path(out).exists()
    t0 = time.monotonic()
    end, nxt, phase_end, idx, phase, n = t0 + minutes * 60, t0 + interval, t0, 0, "natural", 0
    with open(out, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(COLUMNS)
        try:
            while time.monotonic() < end:
                if time.monotonic() >= phase_end:
                    phase, dur = schedule[idx % len(schedule)]
                    idx += 1
                    load.start(phase)
                    phase_end = time.monotonic() + dur
                    print(f"[collect] phase = {phase} " + (f"({dur}s)" if dur < 10 ** 8 else "(until stopped)"))
                time.sleep(max(0.0, nxt - time.monotonic()))
                nxt += interval
                s = tele.read()
                thr = read_throttled()
                w.writerow([round(time.time(), 2), session, phase,
                            round(s["temp_c"], 2), round(s["freq_mhz"], 1), round(s["cpu_pct"], 2),
                            round(s["mem_pct"], 2), s["load1"], int(s["procs_running"]),
                            "" if thr is None else thr])
                f.flush()
                n += 1
                if s["temp_c"] >= abort_temp and load.procs:          # protect the board
                    print(f"[collect] {s['temp_c']:.1f} C >= {abort_temp} C: scripted load stopped")
                    load.end()
                    schedule, idx, phase_end = [("cooldown", 10 ** 9)], 0, 0
        except KeyboardInterrupt:
            print("\n[collect] interrupted")
        finally:
            load.end()
    print(f"[collect] {n} rows -> {out} (session {session}, interval {interval}s)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", default="telemetry.csv")
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--interval", type=float, default=DEFAULT_INTERVAL)
    ap.add_argument("--session", default=None)
    ap.add_argument("--scenario", choices=["natural", "cycle"], default="natural")
    ap.add_argument("--abort-temp", type=float, default=84.5)
    a = ap.parse_args()
    collect(a.out, a.minutes, a.interval, a.session, a.scenario, a.abort_temp)


if __name__ == "__main__":
    main()
