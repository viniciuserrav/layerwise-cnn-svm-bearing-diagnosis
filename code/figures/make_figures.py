# -*- coding: utf-8 -*-
"""Regenerate the result figures of this folder (SVG, then PDF through Inkscape).

    python make_figures.py            # all fig_*.py
    python make_figures.py name ...   # only the figures named

Each fig_<name>.py also runs on its own.
"""
import glob
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    wanted = sys.argv[1:]
    scripts = sorted(glob.glob(os.path.join(HERE, "fig_*.py")))
    if wanted:
        scripts = [s for s in scripts if os.path.basename(s)[4:-3] in wanted]
    for script in scripts:
        print("== %s" % os.path.basename(script))
        runpy.run_path(script, run_name="__main__")
    print("%d figures regenerated" % len(scripts))


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    main()
