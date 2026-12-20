"""Run every step, then pack all results into results.zip.

    python run_all.py            full run (GPU: Colab A100 / L4)
    python run_all.py --quick    small phantom, fewer cases: a fast script test only, NOT results

Each step's printed output is also saved to outputs/logs/<step>.log. A step that fails is reported and the
others still run; results.zip is made at the end in any case (with whatever finished).
"""
import os
import shutil
import subprocess
import sys
import time

STEPS = ["steps.step1_reconstruction", "steps.step2_b0", "steps.step3_gradients", "steps.step4_motion"]


def run(module, extra):
    log = os.path.join("outputs", "logs", module.split(".")[-1] + ".log")
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as f:
        p = subprocess.Popen([sys.executable, "-u", "-W", "ignore", "-m", module] + extra,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            print(line, end="", flush=True)
            f.write(line)
        p.wait()
    status = "ok" if p.returncode == 0 else f"FAILED (exit {p.returncode})"
    print(f"--- {module}: {status} in {(time.time() - t0) / 60:.1f} min\n", flush=True)
    return p.returncode == 0


if __name__ == "__main__":
    extra = ["--quick"] if "--quick" in sys.argv else []
    os.makedirs(os.path.join("outputs", "logs"), exist_ok=True)
    t0 = time.time()
    ok = {m: run(m, extra) for m in STEPS}
    ok["steps.summary"] = run("steps.summary", [])
    shutil.make_archive("results", "zip", "outputs")
    print(f"\nall done in {(time.time() - t0) / 60:.1f} min -> results.zip")
    for m, good in ok.items():
        print(f"   {m:30s} {'ok' if good else 'FAILED: see outputs/logs'}")
    if not all(ok.values()):
        sys.exit("Incomplete run. See the logs in results.zip for details.")
