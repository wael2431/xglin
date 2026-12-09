"""
telemetry.py - how to read the Pi's sensors (stdlib only).  Used by collect.py and infer.py.

Reads /proc and /sys directly (no psutil). The only external call is `vcgencmd get_throttled`
for the firmware ground-truth flag.
"""
import shutil
import subprocess

THERMAL_PATH = "/sys/class/thermal/thermal_zone0/temp"
CPUFREQ_PATH = "/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"

COLUMNS = ["timestamp", "session_id", "phase", "temp_c", "freq_mhz", "cpu_pct",
           "mem_pct", "load1", "procs_running", "throttled"]


class Telemetry:
    """One sample per read(): temp_c, freq_mhz, cpu_pct, mem_pct, load1, procs_running."""

    def __init__(self):
        (self._tot, self._idle), _ = self._cpu_stat()

    @staticmethod
    def _cpu_stat():
        cpu, running = (0, 0), 1
        with open("/proc/stat") as f:
            for line in f:
                if line.startswith("cpu "):
                    v = [int(x) for x in line.split()[1:]]
                    v += [0] * (8 - len(v))
                    cpu = (sum(v[:8]), v[3] + v[4])            # total, idle(+iowait)
                elif line.startswith("procs_running"):
                    running = int(line.split()[1])
        return cpu, running

    def read(self):
        (tot, idle), running = self._cpu_stat()
        dt, di = tot - self._tot, idle - self._idle
        self._tot, self._idle = tot, idle
        cpu = 100.0 * (dt - di) / dt if dt > 0 else 0.0

        mem = {}
        with open("/proc/meminfo") as f:
            for line in f:
                key, val = line.split(":", 1)
                if key in ("MemTotal", "MemAvailable"):
                    mem[key] = int(val.split()[0])
                if len(mem) == 2:
                    break
        mem_pct = 100.0 * (1.0 - mem["MemAvailable"] / mem["MemTotal"])

        with open("/proc/loadavg") as f:
            load1 = float(f.read().split()[0])
        with open(THERMAL_PATH) as f:
            temp_c = int(f.read()) / 1000.0
        with open(CPUFREQ_PATH) as f:
            freq_mhz = int(f.read()) / 1000.0
        return {"temp_c": temp_c, "freq_mhz": freq_mhz, "cpu_pct": cpu, "mem_pct": mem_pct,
                "load1": load1, "procs_running": float(running)}


def vcgencmd_available():
    return shutil.which("vcgencmd") is not None


def read_throttled():
    """1 if the firmware reports under-voltage / freq cap / throttling / soft temp limit RIGHT NOW
    (get_throttled bits 0-3), 0 if not, None if vcgencmd is unavailable (CSV: empty cell)."""
    if not vcgencmd_available():
        return None
    try:
        out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=2).stdout
        return int((int(out.strip().split("=")[1], 16) & 0xF) != 0)
    except Exception:
        return None
