# -*- coding: utf-8 -*-
"""Location of the result files the figures are built from and of the folder of the figures.

Every number shown in a figure is read from one of the files below.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))

# Folder of the figures: <name>.pdf, and svg/<name>.svg
IMAGES = os.path.join(ROOT, "figures")
# Single-partition comparison, written by code/core_single.py
RESULTS = os.path.join(ROOT, "results", "cwru", "single_run")
# Tables written by code/manuscript_numbers.py: 46-run ablation and disturbance curves
ABLATION = os.path.join(ROOT, "results", "cwru", "tables")


def result(name):
    path = os.path.join(RESULTS, name)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return path


def ablation(name):
    path = os.path.join(ABLATION, name)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return path
