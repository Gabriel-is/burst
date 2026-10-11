"""GPU temperature watchdog. The human's PC tends to overheat and they may be away, so training must never push it
to thermal shutdown.

    from gpu_guard import Guard
    guard = Guard()                 # pause >= 75C, resume <= 65C, abort >= 83C
    for step in ...:
        if step % 50 == 0: guard.check()

Reads temperature with nvidia-smi (no system settings are changed). If nvidia-smi fails, it assumes the worst and
pauses for a while rather than continuing blind.
"""
import subprocess, time, sys

def gpu_temp():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return int(out.strip().splitlines()[0])
    except Exception:
        return None

class Guard:
    def __init__(s, pause_at=75, resume_at=65, abort_at=83, log=print):
        s.pause_at, s.resume_at, s.abort_at, s.log = pause_at, resume_at, abort_at, log
        s.max_seen, s.pauses = 0, 0

    def check(s):
        t = gpu_temp()
        if t is None:
            s.log("gpu_guard: cannot read temperature; cooling pause 60s"); time.sleep(60); return
        s.max_seen = max(s.max_seen, t)
        if t >= s.abort_at:
            s.log(f"gpu_guard: {t}C >= {s.abort_at}C, ABORTING to protect the machine"); sys.exit(3)
        if t >= s.pause_at:
            s.pauses += 1; s.log(f"gpu_guard: {t}C, pausing until <= {s.resume_at}C")
            while True:
                time.sleep(20); t = gpu_temp()
                if t is None or t <= s.resume_at: break
                if t >= s.abort_at: s.log(f"gpu_guard: {t}C while paused, ABORTING"); sys.exit(3)
            s.log(f"gpu_guard: resumed at {t}C")

if __name__ == "__main__":
    print("GPU temperature now:", gpu_temp(), "C")
