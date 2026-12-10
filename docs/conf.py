"""Sphinx configuration for the SimRWMFW documentation."""

import os
import sys

sys.path.insert(0, os.path.abspath(".."))

project = "SimRWMFW"
author = "Paul Youssef"
copyright = "2023-2026, Paul Youssef"
release = "1.0.0"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
]

exclude_patterns = ["_build"]
html_theme = "furo"
html_title = "SimRWMFW"
html_static_path = ["_static"]

numfig = True
math_numfig = True
math_eqref_format = "({number})"

autodoc_member_order = "bysource"
autodoc_mock_imports = ["matplotlib"]

mathjax3_config = {
    "tex": {
        "macros": {
            "R": r"\mathbb{R}",
            "E": r"\mathbb{E}",
            "cK": r"\mathcal{K}",
            "cF": r"\mathcal{F}",
            "ip": [r"\left\langle #1, #2 \right\rangle", 2],
            "norm": [r"\left\lVert #1 \right\rVert", 1],
        }
    }
}
