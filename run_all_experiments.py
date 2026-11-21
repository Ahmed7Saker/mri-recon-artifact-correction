"""Run all new experiments (Exp A through Exp E) sequentially."""
import argparse
import subprocess
import sys

SCRIPTS = [
    "exp_a_sampling.py",
    "exp_b_imperfections.py",
    "exp_c_dcf_recon.py",
    "exp_d_noise.py",
    "exp_e_off_resonance.py",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="Fast validation run (sim_N=128)")
    ap.add_argument("--plot-only", action="store_true", help="Re-generate plots from saved CSV/NPZ")
    ap.add_argument("--out-dir", default="final_results")
    args = ap.parse_args()

    extra = ["--out-dir", args.out_dir]
    if args.quick:
        extra.append("--quick")
    if args.plot_only:
        extra.append("--plot-only")

    for script in SCRIPTS:
        print(f"=== Running {script} ===")
        subprocess.run([sys.executable, script, *extra], check=True)


if __name__ == "__main__":
    main()
