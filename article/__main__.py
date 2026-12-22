"""Reproduce Tables 1–6 and the numerical figures for the four-method article."""

import argparse
import os
import subprocess
import sys

from . import OUTPUT, ROOT, comparison, diagrams, graphs, tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Check the paired inputs and reproduce all six tables.")
    parser.add_argument("--rebuild", action="store_true", help="Also rebuild all four-method scores with pinned DSGRN.")
    parser.add_argument("--check-pdfs", action="store_true", help="Require identical bytes for the five numerical PDFs.")
    args = parser.parse_args()
    if args.quick and (args.rebuild or args.check_pdfs):
        parser.error("Use --rebuild or --check-pdfs with the full calculation.")
    rows = comparison.load()
    tables.write_tables(rows)
    if args.quick:
        return
    graphs.verify(rows)
    comparison.circuits(rows)
    comparison.markers(rows, all_methods=True)
    diagrams.main()
    logs = OUTPUT / "logs"
    logs.mkdir(exist_ok=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg")
    # The v3 archive supplies the earlier examples and the 400 paired AR data sets.
    for module in ("article.trajectories", "article.cycles", "v3.matched", "v3.trajectories", "v3.graphs",
                   "v3.tables", "v3.emt.equilibria", "article.figures"):
        cmd = [sys.executable, "-u", "-m", module]
        if module == "article.figures" and args.check_pdfs:
            cmd.append("--check-pdfs")
        log = logs / (module + ".log")
        print(f"Running {module} (see {log.relative_to(ROOT)})", flush=True)
        with log.open("w", encoding="utf-8") as out:
            subprocess.run(cmd, cwd=ROOT, env=env, stdout=out, check=True)
    if args.rebuild:
        comparison.rebuild(rows)
    print("Checks passed. Numerical PDFs are in runs/article/figures/. See article/FIGURES.md for the TikZ build.")


if __name__ == "__main__":
    main()
