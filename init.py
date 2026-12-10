#!/usr/bin/env python3
"""Check the dependencies and create the dataset/ and regrets/ folders."""
import importlib.util
import os
import subprocess
import sys

REQUIRED = {"numpy": "numpy", "pandas": "pandas", "matplotlib": "matplotlib"}

missing = [pkg for module, pkg in REQUIRED.items() if importlib.util.find_spec(module) is None]
if missing:
    answer = input(f"Missing packages: {', '.join(missing)}. Install them from requirements.txt? (y/n) ")
    if answer.strip().lower() != "y":
        sys.exit("Install them with: python -m pip install -r requirements.txt")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])

for folder in ("dataset", "regrets"):
    os.makedirs(folder, exist_ok=True)
print("Set up is ready.")
