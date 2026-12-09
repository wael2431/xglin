#!/usr/bin/env python3
"""
simulate.py - SYNTHETIC telemetry in the agreed CSV schema. TEST HELPER ONLY.

Lets you run discover -> labels -> train -> infer without a Pi. The physics is crude (first-order
thermal response, DVFS governor, an "application" whose memory ramps / releases / oscillates on its
own). Nothing learned from this data says anything about the real board.

  python3 simulate.py --out telemetry_sim --sessions 12
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from telemetry import COLUMNS

INTERVAL = 2.0
CPU_TARGET = {"idle": 3, "cooldown": 3, "natural": 6, "cpu_single": 28, "cpu_load": 97, "bursty": None}


class HwSim:
    def __init__(self, seed=0, amb=0.0):
        self.r = np.random.default_rng(seed)
        self.amb = amb
        self.cpu, self.temp, self.freq, self.load1 = 3.0, 42.0, 600.0, 0.1
        self.mem, self.base = 35.0, 35.0
        self.mode, self.left, self.burst_on, self.hold = "flat", 20, False, 0

    def _app_memory(self):
        """The 'real application' (always running): ramps, releases, oscillates, or idles."""
        r = self.r
        if self.left <= 0:
            self.mode = r.choice(["flat", "ramp", "release", "osc"], p=[.35, .25, .2, .2])
            self.left = int(r.integers(15, 45))
            if self.mode == "release" and self.mem < self.base + 8:
                self.mode = "ramp"
        self.left -= 1
        if self.mode == "ramp":
            self.mem += r.uniform(0.5, 1.6)
        elif self.mode == "release":
            self.mem -= r.uniform(1.0, 2.5)
        elif self.mode == "osc":
            self.mem += (3.5 if (self.left // 2) % 2 == 0 else -3.5) * r.uniform(0.6, 1.2)
        self.mem = float(np.clip(self.mem + r.normal(0, 0.25), self.base - 3, 92))
        if self.mem >= 90:
            self.mode, self.left = "release", 20

    def step(self, phase):
        r = self.r
        self._app_memory()
        tgt = CPU_TARGET[phase]
        if phase == "bursty":
            self.hold -= 1
            if self.hold <= 0:
                self.burst_on, self.hold = (not self.burst_on), r.uniform(2, 6)
            tgt = 96 if self.burst_on else 4
        self.cpu = float(np.clip(self.cpu + 0.7 * (tgt - self.cpu) + r.normal(0, 1.5), 0, 100))
        heat = 36 + self.amb + 0.30 * self.cpu * (self.freq / 1000.0)
        self.temp += 0.014 * (heat - self.temp) + r.normal(0, 0.1)
        over = max(0.0, self.temp - 80.0)
        self.freq = float(np.clip(600 + 4 * self.cpu - 80 * over + r.normal(0, 4), 600, 1000))
        run = 1 + (4 if self.cpu > 60 else 1 if self.cpu > 15 else 0)
        self.load1 += 0.06 * (run - self.load1)
        s = {"temp_c": round(self.temp, 2), "freq_mhz": round(self.freq, 1), "cpu_pct": round(self.cpu, 2),
             "mem_pct": round(self.mem, 2), "load1": round(self.load1, 2), "procs_running": run}
        return s, int(self.temp >= 80)          # throttled = soft temperature limit


def make_plan(rng, hot):
    pool = ["idle", "cpu_single", "cpu_load", "bursty", "cooldown", "natural", "natural", "idle"]
    plan = [("idle", 30)] + [(str(rng.choice(pool)), int(rng.integers(40, 110))) for _ in range(6)]
    if hot:                                          # a long full-load phase in a warm enclosure
        plan.insert(int(rng.integers(2, 6)), ("cpu_load", int(rng.integers(220, 300))))
        plan.insert(int(rng.integers(2, 8)), ("cooldown", 90))
    return plan


def sim_stream(seed=1, hot=True):
    """Generator of (phase, sample, throttled) - used by infer.py --simulate."""
    rng = np.random.default_rng(seed)
    sim = HwSim(seed, amb=22.0 if hot else 0.0)
    for phase, n in make_plan(rng, hot):
        for _ in range(n):
            s, thr = sim.step(phase)
            yield phase, s, thr


def simulate(out_dir="telemetry_sim", sessions=12, seed=0):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for k in range(sessions):
        hot = k % 3 == 0
        sim = HwSim(seed * 1000 + k, amb=22.0 if hot else float(rng.uniform(-2, 4)))
        sid = f"sim_{k:02d}"
        with open(out / f"{sid}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(COLUMNS)
            t = 1_700_000_000.0 + k * 20_000
            for phase, n in make_plan(rng, hot):
                for _ in range(n):
                    s, thr = sim.step(phase)
                    w.writerow([f"{t:.2f}", sid, phase, s["temp_c"], s["freq_mhz"], s["cpu_pct"],
                                s["mem_pct"], s["load1"], s["procs_running"], thr])
                    t += INTERVAL
    print(f"[simulate] {sessions} synthetic sessions -> {out}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="telemetry_sim")
    ap.add_argument("--sessions", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    simulate(a.out, a.sessions, a.seed)
