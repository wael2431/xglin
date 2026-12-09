import os
import random
import tempfile
import time


def step_cpu():
    """Moderate single-core compute with brief pacing so it stays around ~40-60% of one core."""
    acc = 0x123456789ABCDEF
    for i in range(40_000):
        acc = ((acc << 13) | (acc >> 7)) & 0xFFFFFFFFFFFFFFFF
        acc = (acc * 2654435761 + i) & 0xFFFFFFFFFFFFFFFF
    time.sleep(0.005)  # 5 ms breather prevents pegging a core at 100%
    return acc


def step_mem(state):
    """Moderate memory footprint (~8 MB) with gentle strided updates."""
    if "buf" not in state:
        state["buf"] = bytearray(8 * 1024 * 1024)  # 8 MB

    buf = state["buf"]
    # Stride by 256 bytes for lighter cache/RAM churn
    for idx in range(0, len(buf), 256):
        buf[idx] = (buf[idx] + 1) & 0xFF
    time.sleep(0.015)


def step_io(state):
    """Moderate disk writes (~512 KB cap) with occasional sync, paced so I/O stays steady."""
    if "file" not in state:
        state["file"] = tempfile.NamedTemporaryFile(prefix="pi5_bal_", delete=True)
        state["writes"] = 0

    f = state["file"]
    f.write(os.urandom(4 * 1024))  # 4 KB chunk
    state["writes"] += 1

    # Keep file around ~512 KB (128 * 4 KB) and sync every 32 writes (~128 KB)
    if state["writes"] % 32 == 0:
        f.flush()
        os.fsync(f.fileno())
    if state["writes"] % 128 == 0:
        f.seek(0)

    time.sleep(0.025)


def step_idle():
    """Light background heartbeat rather than a deep nap."""
    time.sleep(0.15)


def cleanup(state):
    f = state.get("file")
    if f and not f.closed:
        f.close()


WORKLOADS = {
    "CPU": step_cpu,
    "MEM": step_mem,
    "IO": step_io,
    "IDLE": step_idle,
}


def run_switcher(min_dwell_s=2.5, max_dwell_s=6.0, total_duration_s=30.0):
    state = {}
    start_time = time.monotonic()
    names = list(WORKLOADS.keys())

    try:
        while True:
            now = time.monotonic()
            if total_duration_s is not None and (now - start_time) >= total_duration_s:
                break

            choice = random.choice(names)
            dwell = random.uniform(min_dwell_s, max_dwell_s)
            print(f"[{now - start_time:5.1f}s] Workload -> {choice:<4} for {dwell:.1f}s", flush=True)

            fn = WORKLOADS[choice]
            end_dwell = time.monotonic() + dwell

            while time.monotonic() < end_dwell:
                if total_duration_s is not None and time.monotonic() >= start_time + total_duration_s:
                    break
                if choice in ("MEM", "IO"):
                    fn(state)
                else:
                    fn()
    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        cleanup(state)


if __name__ == "__main__":
    run_switcher(min_dwell_s=2.5, max_dwell_s=6.0, total_duration_s=300.0)