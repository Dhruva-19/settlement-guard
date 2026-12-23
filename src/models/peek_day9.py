"""Prints data column names and function names. Changes nothing."""
from pathlib import Path

import pandas as pd

print("--- DATA FILES ---")
for path in sorted(Path("data").rglob("*")):
    if path.suffix == ".csv":
        table = pd.read_csv(path, nrows=4)
    elif path.suffix == ".parquet":
        table = pd.read_parquet(path).head(4)
    else:
        continue
    print()
    print(path)
    print(table.to_csv(index=False))

print("--- FUNCTIONS ---")
for path in sorted(Path("src").rglob("*.py")):
    print()
    print(path)
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("def ") or line.startswith("class "):
            print("   ", line)
