"""Run the four steps and the summary, then pack everything into results.zip.

    python run_all.py            the full study (needs a CUDA GPU)
    python run_all.py --quick    small phantom, fewer cases: a fast test of the scripts, not results
    python run_all.py --cpu      allow the CPU if there is no GPU (combine with --quick, the full study takes hours)

Each step's output is also saved to outputs/logs/<step>.log. If a step fails, the others still run, and
results.zip is made in any case with whatever finished.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time

STEPS = ("step1_reconstruction", "step2_b0", "step3_gradients", "step4_motion")


def run(step, options):
    """Run one step in its own process, show and log its output, and return True if it succeeded."""
    start = time.time()
    command = [sys.executable, "-u", "-W", "ignore", "-m", f"steps.{step}", *options]
    with open(os.path.join("outputs", "logs", f"{step}.log"), "w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
        process.wait()
    status = "ok" if process.returncode == 0 else f"FAILED (exit {process.returncode})"
    print(f"--- {step}: {status} in {(time.time() - start) / 60:.1f} min\n", flush=True)
    return process.returncode == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="fast test of the scripts, not results")
    parser.add_argument("--cpu", action="store_true", help="allow the CPU if there is no CUDA GPU (slow)")
    args = parser.parse_args()
    options = [f"--{name}" for name in ("quick", "cpu") if getattr(args, name)]

    start = time.time()
    os.makedirs(os.path.join("outputs", "logs"), exist_ok=True)
    succeeded = {step: run(step, options) for step in STEPS}
    succeeded["summary"] = run("summary", [])
    shutil.make_archive("results", "zip", "outputs")
    print(f"all done in {(time.time() - start) / 60:.1f} min -> results.zip")
    for step, ok in succeeded.items():
        print(f"   {step:22s} {'ok' if ok else 'FAILED: see outputs/logs'}")
    if not all(succeeded.values()):
        sys.exit("Incomplete run. See the logs in results.zip for details.")


if __name__ == "__main__":
    main()
