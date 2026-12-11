"""Run the fuel pre-run checks on a run folder: python check_fuel_cli.py <Output> <dataset-pipeline> <params>"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fuel_estimate import run_checks
res = run_checks(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
for name, status, summ, det in res:
    print(f"{status:4}  {name}: {summ}")
    for d in det:
        print(f"        - {d}")
sys.exit(1 if any(r[1] == "FAIL" for r in res) else 0)
