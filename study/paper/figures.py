"""Render all 14 main figures and Figure S1 from archived results and tables."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results", type=Path, help="Path to study/results")
    cli.add_argument("out", type=Path, help="Output directory for vector PDFs")
    cli.add_argument("tables", type=Path, nargs="?", help="Default: study/data/tables")
    args = cli.parse_args()
    tables = args.tables or args.results.absolute().parent / "data" / "tables"
    args.out.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).resolve().parent
    # Each module uses its own Matplotlib settings and starts in a clean process.
    for module in ("redraw_extra.py", "redraw_figures.py", "redraw_remaining.py", "paired.py"):
        cmd = [sys.executable, "-I", here / module, args.results, args.out]
        if module == "redraw_remaining.py":
            cmd.append(tables)
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
