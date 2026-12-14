"""Reproduces the real-data results of the manuscript (Section 6, Tables 10-18, S2-S12).
Run on Colab or any machine with internet access. Outputs are written to ./outputs (txt and csv).
Usage:  python run_real_data.py d3_phase1 | d3_screening | d3_case | d3_phase2 | d2 | d1
Each step prints the table it reproduces."""
import sys
import drift_lib as L

step = sys.argv[1] if len(sys.argv) > 1 else ""
if step.startswith("d3"):
    H = L.load_electricity(); clients = L.active_clients(H); print("active clients:", len(clients))   # 313
    {"d3_phase1": L.run_phase1,        # Table 11, 12, 13 and Table S2
     "d3_screening": L.run_screening,  # Tables 14, S3, S4, S5, S6
     "d3_case": L.run_case,            # Table 15
     "d3_phase2": L.run_phase2}[step](H, clients)   # Tables 16, S7, S8, S9
elif step == "d2":
    L.run_d2(L.load_india())            # Tables 17, S10, S11
elif step == "d1":
    L.run_d1(L.load_beijing())          # Tables 18, S12
else:
    print(__doc__)
