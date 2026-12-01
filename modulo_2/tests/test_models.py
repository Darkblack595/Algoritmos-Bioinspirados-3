"""Pruebas de la CNN y del bucle de entrenamiento. Uso: python -m unittest discover -s modulo_2/tests -v"""
import sys
import unittest
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models import CustomCNN, count_parameters  # noqa: E402
from src.training import fit, predict  # noqa: E402

CPU = torch.device("cpu")


class TestCustomCNN(unittest.TestCase):
    def test_output_shape(self):
        model = CustomCNN([8, 16], dropout=0.2).eval()
        self.assertEqual(tuple(model(torch.zeros(3, 3, 224, 224)).shape), (3, 5))

    def test_parameter_count(self):
        # Bloque: conv 3×3 sin sesgo (9·c_in·c_out) + BatchNorm (2·c_out); cabeza: 256·5 + 5
        chans, c_in, expected = [32, 64, 128, 256], 3, 0
        for c in chans:
            expected += 9 * c_in * c + 2 * c
            c_in = c
        expected += 256 * 5 + 5
        self.assertEqual(expected, 390_181)
        self.assertEqual(count_parameters(CustomCNN(chans, 0.2)), expected)


class TestTraining(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        x = torch.randn(40, 3, 32, 32)
        y = torch.arange(40) % 5
        ds = TensorDataset(x, y)
        self.loaders = {"train": DataLoader(ds, batch_size=8, shuffle=True),
                        "val": DataLoader(ds, batch_size=8)}

    def test_early_stopping_restores_best_epoch(self):
        model = CustomCNN([4], dropout=0.0)
        r = fit(model, self.loaders, CPU, lr=0.05, weight_decay=0.0, epochs=15, patience=2,
                amp=False, verbose=False)
        losses = [h["val_loss"] for h in r["history"]]
        self.assertEqual(r["best_epoch"], 1 + losses.index(min(losses)))
        _, _, val_loss = predict(model, self.loaders["val"], CPU, amp=False)
        self.assertAlmostEqual(val_loss, min(losses), places=4)

    def test_probabilities_sum_to_one(self):
        proba, y, _ = predict(CustomCNN([4], 0.0), self.loaders["val"], CPU, amp=False)
        self.assertEqual(proba.shape, (40, 5))
        self.assertTrue(torch.allclose(torch.tensor(proba.sum(axis=1)), torch.ones(40), atol=1e-5))


WEIGHTS = Path(__file__).resolve().parents[1] / "models" / "resnet18_imagenet1k_v1.pth"


@unittest.skipUnless(WEIGHTS.exists(), "faltan los pesos de ResNet18")
class TestTransferResNet18(unittest.TestCase):
    def setUp(self):
        from src.models import TransferResNet18
        torch.manual_seed(0)
        self.model = TransferResNet18(str(WEIGHTS), dropout=0.2)

    def test_parameters_and_output(self):
        self.assertEqual(count_parameters(self.model), 11_176_512 + 512 * 5 + 5)
        self.assertEqual(tuple(self.model.eval()(torch.zeros(2, 3, 64, 64)).shape), (2, 5))

    def test_freeze_and_param_groups(self):
        self.model.set_backbone_trainable(False)
        self.assertEqual(count_parameters(self.model), 512 * 5 + 5)
        self.model.set_backbone_trainable(True)
        groups = self.model.param_groups(1e-3, 0.1)
        self.assertAlmostEqual(groups[0]["lr"], 1e-4)
        self.assertEqual(groups[1]["lr"], 1e-3)

    def test_frozen_backbone_does_not_change(self):
        x, y = torch.randn(16, 3, 32, 32), torch.arange(16) % 5
        loaders = {"train": DataLoader(TensorDataset(x, y), batch_size=8),
                   "val": DataLoader(TensorDataset(x, y), batch_size=8)}
        before = self.model.backbone.conv1.weight.detach().clone()
        r = fit(self.model, loaders, CPU, 1e-3, 0.0, epochs=1, patience=5, amp=False,
                verbose=False, param_groups=self.model.param_groups(1e-3, 0.1), freeze_epochs=1)
        self.assertTrue(torch.equal(before, self.model.backbone.conv1.weight))
        self.assertTrue(r["history"][0]["backbone_frozen"])
        self.assertEqual(count_parameters(self.model), 11_176_512 + 2565)  # se descongela al final


if __name__ == "__main__":
    unittest.main()
