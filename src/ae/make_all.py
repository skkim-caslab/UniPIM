"""Redraw every figure and regenerate every table of the paper in one pass.

    python make_all.py              # everything
    python make_all.py figure12     # only the entries whose path matches

Each script writes its outputs (<name>.png / <name>.pdf, or tab_*.tex for the
tables) into its own directory; see the README for which file is which panel.
"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# figure11/plot_throughput.py also writes panel (a) of Fig. 12 into figure12/
SCRIPTS = [
    "figure1/plot_motivation.py",
    "figure2/plot_pattern_compare.py",
    "figure8/plot_pareto.py",
    "figure9/plot_ppl_compression.py",
    "figure10/plot_granularity.py",
    "figure11/plot_alloc.py",
    "figure11/plot_throughput.py",
    "figure12/plot_energy.py",
    "figure12/plot_ablation.py",
    "figure13/plot_execkv.py",
    "figure14/plot_moe_system.py",
    "table1/make_zeroshot_table.py",
    "table2/make_kv_table.py",
    "table3/make_hw_table.py",
]


def main():
    want = sys.argv[1:]
    todo = [s for s in SCRIPTS if not want or any(w in s for w in want)]
    if not todo:
        sys.exit(f"nothing matches {want!r}; scripts are:\n  " + "\n  ".join(SCRIPTS))
    failed = []
    for rel in todo:
        path = os.path.join(HERE, rel)
        print(f"\n=== {rel} " + "=" * max(0, 60 - len(rel)))
        argv, cwd, syspath = sys.argv, os.getcwd(), list(sys.path)
        sys.argv = [path]                            # scripts parse their own arguments
        os.chdir(os.path.dirname(path))
        sys.path.insert(0, os.path.dirname(path))
        try:
            runpy.run_path(path, run_name="__main__")
        except SystemExit as e:                      # argparse or a missing input
            if e.code:
                failed.append((rel, f"exit {e.code}"))
        except Exception as e:                       # noqa: BLE001 -- report and go on
            failed.append((rel, f"{type(e).__name__}: {e}"))
        finally:
            sys.argv = argv
            os.chdir(cwd)
            sys.path[:] = syspath
            # figure scripts import each other (plot_throughput) and share module
            # names (style); drop them so every script starts from a clean import
            for name in [m for m, mod in sys.modules.items()
                         if getattr(mod, "__file__", None) and
                         os.path.abspath(mod.__file__).startswith(HERE + os.sep)]:
                del sys.modules[name]
    print("\n" + "=" * 68)
    if failed:
        for rel, why in failed:
            print(f"FAILED  {rel}: {why}")
        sys.exit(1)
    print(f"ran {len(todo)} script(s)")


if __name__ == "__main__":
    main()
