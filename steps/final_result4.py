"""FINAL RESULT 4: MRzero isochromat (perfect spoiling) vs MRzero PDG (real spoiling), as a table with PSNR.

The plots of result 4 are made by step4c_iso_vs_pdg.py itself; this script adds the tidy table.
Run step4c_iso_vs_pdg.py first, then:   python -m steps.final_result4

Saves in final_results/:
    result4_table.csv     6 rows: 3 designs x {iso, pdg}; NRMSE, SSIM, PSNR, tissue bias, simulation time
"""
import csv
import os

from mrisim.config import CFG
from mrisim.quality import reference_truths, psnr_from_nrmse

os.makedirs("final_results", exist_ok=True)
src = list(csv.DictReader(open("step4c_iso_vs_pdg.csv")))
T = reference_truths(CFG)
MODE = {"iso": "MRzero iso (perfect spoiling)", "pdg": "MRzero PDG (real spoiling)"}
rows = []
for r in src:
    for m, label in MODE.items():
        rows.append(dict(design=r["design"], simulator=label, truth=r["truth"],
                         nrmse_pct=float(r[f"nrmse_{m}_pct"]), ssim=float(r[f"ssim_{m}"]),
                         psnr_db=round(psnr_from_nrmse(r[f"nrmse_{m}_pct"], T[f"{r['design']}|{r['truth']}"]), 2),
                         WM_bias_pct=float(r[f"WM_{m}_pct"]), GM_bias_pct=float(r[f"GM_{m}_pct"]),
                         CSF_bias_pct=float(r[f"CSF_{m}_pct"]), sim_s=float(r[f"{m}_s"]),
                         iso_vs_our_engine_pct=float(r["iso_vs_our_engine_complex_pct"]) if m == "iso" else ""))
with open("final_results/result4_table.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print("saved final_results/result4_table.csv")
