"""Reproduce the v3 comparisons, interval checks, and figures from saved estimates."""

import argparse
import os
import subprocess
import sys
from time import monotonic

from . import OUTPUT, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true",
                        help="Build the four fit tables using the archived scores and graphs.")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to enable the verification checks.")
    print("Earlier experiment (v3). Run python -m article for the current four-method tables.", flush=True)
    from .report import write_tables

    write_tables()
    if args.quick:
        return
    # Prevent BLAS thread pools from slowing down batches of small ODE solves.
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    for name in ("matched", "trajectories", "graphs", "tables", "emt.equilibria", "emt.design", "figures"):
        log = OUTPUT / f"{name}.log"
        print(f"Running v3.{name} (see {log.relative_to(ROOT)})", flush=True)
        start = monotonic()
        with log.open("w", encoding="utf-8") as out:
            subprocess.run([sys.executable, "-u", "-m", f"v3.{name}"], cwd=ROOT,
                           env=env, stdout=out, check=True)
        print(f"Passed in {monotonic() - start:.1f} s", flush=True)
    print("Verified all comparisons. See runs/v3 for the tables, logs, and figures.")


if __name__ == "__main__":
    main()
