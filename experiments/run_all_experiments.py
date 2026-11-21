"""Unified runner for all experiments (Exp A-H), optional original steps (1-6), and master summary.

Run from the repository root:   python -m experiments.run_all_experiments [--quick] [--include-steps]
"""
import argparse
import subprocess
import sys

STEP_SCRIPTS = [
    "step1_cartesian.py",
    "step2_radial.py",
    "step3_spiral.py",
    "step4_compare.py",
    "step4b_pdg_vs_truth.py",
    "step5_imperfections.py",
    "step6_corrections.py",
    "final_result1.py",
    "final_result2.py",
    "final_result3.py",
    "final_result5.py",
]

EXP_SCRIPTS = [
    "exp_a_sampling.py",
    "exp_b_imperfections.py",
    "exp_c_dcf_recon.py",
    "exp_d_noise.py",
    "exp_e_off_resonance.py",
    "exp_f_motion.py",
    "exp_g_waveforms.py",
    "exp_h_iterative_recon.py",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="Fast validation run (sim_N=128)")
    ap.add_argument("--plot-only", action="store_true", help="Re-generate plots from saved CSV/NPZ")
    ap.add_argument("--include-steps", action="store_true", help="Also run original step1..step6 & final_result* scripts")
    ap.add_argument("--out-dir", default="final_results")
    args = ap.parse_args()

    if args.include_steps and not args.plot_only:
        for script in STEP_SCRIPTS:
            print(f"=== Running {script} ===")
            cmd = [sys.executable, "-m", "steps." + script[:-3]]
            if script == "step6_corrections.py" and args.quick:
                cmd.append("--quick")
            subprocess.run(cmd, check=True)

    for script in EXP_SCRIPTS:
        print(f"=== Running {script} ===")
        cmd = [sys.executable, "-m", "experiments." + script[:-3], "--out-dir", args.out_dir]
        if script != "exp_g_waveforms.py":
            if args.quick:
                cmd.append("--quick")
            if args.plot_only:
                cmd.append("--plot-only")
        subprocess.run(cmd, check=True)

    print("=== Running master_summary.py ===")
    subprocess.run([sys.executable, "-m", "experiments.master_summary", "--out-dir", args.out_dir], check=True)


if __name__ == "__main__":
    main()
