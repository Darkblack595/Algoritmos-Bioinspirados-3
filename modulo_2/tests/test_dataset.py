"""Pruebas de particiones y dataloaders. Uso: python -m unittest discover -s modulo_2/tests -v"""
import hashlib
import json
import sys
import unittest
from pathlib import Path

import pandas as pd
import torch

# Los scripts del módulo importan `src.*` con modulo_2 en la ruta; las pruebas hacen lo mismo.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import SPLITS, get_dataloaders, load_split, subsample_per_class
from src.utils import load_config

CFG = load_config("modulo_2/config.json")
PROCESSED = Path(CFG["processed_data_dir"])


class TestPartitions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dfs = {s: pd.read_csv(PROCESSED / f"{s}.csv") for s in SPLITS}

    def test_sha256_matches_metadata(self):
        meta = json.loads((PROCESSED / "metadata.json").read_text(encoding="utf-8"))
        for s in SPLITS:
            digest = hashlib.sha256((PROCESSED / f"{s}.csv").read_bytes()).hexdigest()
            self.assertEqual(digest, meta["sha256"][f"{s}.csv"], f"{s}.csv cambió")

    def test_no_path_or_group_shared_between_splits(self):
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            self.assertFalse(set(self.dfs[a]["path"]) & set(self.dfs[b]["path"]))
            self.assertFalse(set(self.dfs[a]["group"]) & set(self.dfs[b]["group"]))

    def test_class_proportions_preserved(self):
        props = {s: d["class"].value_counts(normalize=True) for s, d in self.dfs.items()}
        for s in ("val", "test"):
            diff = (props[s] - props["train"]).abs().max()
            self.assertLess(diff, 0.03, f"proporciones de {s} se alejan de train")

    def test_labels_alphabetical(self):
        df = pd.concat(self.dfs.values())
        mapping = df.drop_duplicates("class").set_index("class")["label"].sort_index()
        self.assertEqual(mapping.tolist(), list(range(5)))


class TestDataloaders(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = {**CFG, "num_workers": 0}
        cls.loaders = get_dataloaders(cfg, seed=100, per_class=8)

    def test_batch_shape(self):
        x, y = next(iter(self.loaders["train"]))
        self.assertEqual(tuple(x.shape), (32, 3, CFG["image_size"], CFG["image_size"]))
        self.assertEqual(x.dtype, torch.float32)
        self.assertEqual(tuple(y.shape), (32,))

    def test_shuffle_only_in_train(self):
        self.assertIsInstance(self.loaders["train"].sampler, torch.utils.data.RandomSampler)
        for s in ("val", "test"):
            self.assertIsInstance(self.loaders[s].sampler, torch.utils.data.SequentialSampler)

    def test_eval_is_deterministic(self):
        ds = self.loaders["val"].dataset
        self.assertTrue(torch.equal(ds[0][0], ds[0][0]))

    def test_cache_is_used(self):
        df = load_split("test", CFG)
        self.assertTrue(df["file"].str.startswith(CFG["cache_dir"]).all())

    def test_subsample_per_class(self):
        df = subsample_per_class(load_split("val", CFG), 5, seed=0)
        self.assertEqual(df["label"].value_counts().tolist(), [5] * 5)


if __name__ == "__main__":
    unittest.main()
