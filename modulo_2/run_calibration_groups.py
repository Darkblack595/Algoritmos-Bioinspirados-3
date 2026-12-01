"""Compara enlace simple vs completo. Uso: python modulo_2/run_calibration_groups.py"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.leakage import complete_linkage, cut_groups, group_duplicates, hamming_matrix
from src.utils import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="modulo_2/config.json")
    args = parser.parse_args()
    cfg = load_config(args.config)

    bits = np.load(Path(cfg["processed_data_dir"]) / f"phash_{cfg['hash_size']}.npy")
    dist = hamming_matrix(bits)
    n = len(bits)
    Z = complete_linkage(dist)

    rows = []
    for method in ("single", "complete"):
        for t in range(0, 13, 2):  # las distancias son siempre pares
            g = group_duplicates(dist, t) if method == "single" else cut_groups(Z, t)
            sizes = pd.Series(g).value_counts()
            rows.append({"method": method, "threshold": t, "n_groups": len(sizes),
                         "singletons": int((sizes == 1).sum()),
                         "largest_group": int(sizes.max()),
                         "largest_pct": round(100 * sizes.max() / n, 2)})
    table = pd.DataFrame(rows)
    table.to_csv(Path(cfg["results_dir"]) / "calibracion_grupos.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()