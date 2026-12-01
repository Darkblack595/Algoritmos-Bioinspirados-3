"""Redes neuronales del módulo 1: MLP con ventanas y LSTM/GRU.

Los modelos se entrenan con todas las rutas a la vez. La serie se normaliza por
la media de entrenamiento de cada ruta y la pérdida es Poisson (conteos) más
pinball para el cuantil 0.9.
"""
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import RouteSeries


@dataclass
class PooledData:
    seq_y: np.ndarray
    seq_d: np.ndarray
    static: np.ndarray
    target: np.ndarray
    scale: np.ndarray
    origin: np.ndarray


def build_pooled_dataset(
    series_map: dict[str, RouteSeries],
    route_ids: list[str],
    reference,
    window: int,
    horizon: int,
    route_onehot: dict[str, np.ndarray],
) -> PooledData:
    """Apila muestras de todas las rutas hasta la fecha de referencia."""
    seq_y, seq_d, static, target, scale, origin = [], [], [], [], [], []

    for route_id in route_ids:
        series = series_map[route_id]
        onehot = route_onehot[route_id]
        for sample in series.training_samples(reference, horizon, window):
            seq_y.append(sample["past_y"])
            seq_d.append(sample["past_d"])
            static.append(np.concatenate([sample["static"], onehot]))
            target.append(sample["target_y"])
            scale.append(series.scale)
            origin.append(np.datetime64(sample["origin"]))

    if not seq_y:
        raise RuntimeError("No hay muestras para entrenar la red neuronal.")

    return PooledData(
        seq_y=np.asarray(seq_y, dtype=np.float32),
        seq_d=np.asarray(seq_d, dtype=np.float32),
        static=np.asarray(static, dtype=np.float32),
        target=np.asarray(target, dtype=np.float32),
        scale=np.asarray(scale, dtype=np.float32),
        origin=np.asarray(origin),
    )


class Standardizer:
    def __init__(self, values: np.ndarray) -> None:
        self.mean = values.mean(axis=0)
        self.std = values.std(axis=0)
        self.std[self.std < 1e-6] = 1.0

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean) / self.std

    def state_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}


class MLPForecaster(nn.Module):
    def __init__(self, input_dim: int, horizon: int, hidden: int = 64) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.mean_head = nn.Linear(hidden, horizon)
        self.q90_head = nn.Linear(hidden, horizon)

    def forward(self, seq_y: torch.Tensor, seq_d: torch.Tensor, static: torch.Tensor):
        features = torch.cat([seq_y, seq_d, static], dim=1)
        hidden = self.trunk(features)
        log_rate = self.mean_head(hidden).clamp(-8.0, 8.0)
        q90 = F.softplus(self.q90_head(hidden))
        return log_rate, q90


class RNNForecaster(nn.Module):
    def __init__(
        self,
        static_dim: int,
        horizon: int,
        hidden: int = 48,
        cell: str = "lstm",
    ) -> None:
        super().__init__()
        rnn_class = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = rnn_class(
            input_size=2,
            hidden_size=hidden,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden + static_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        self.mean_head = nn.Linear(hidden, horizon)
        self.q90_head = nn.Linear(hidden, horizon)

    def forward(self, seq_y: torch.Tensor, seq_d: torch.Tensor, static: torch.Tensor):
        sequence = torch.stack([seq_y, seq_d], dim=-1)
        output, _ = self.rnn(sequence)
        hidden = output[:, -1, :]
        hidden = self.head(torch.cat([hidden, static], dim=1))
        log_rate = self.mean_head(hidden).clamp(-8.0, 8.0)
        q90 = F.softplus(self.q90_head(hidden))
        return log_rate, q90


def _pinball(prediction: torch.Tensor, target: torch.Tensor, q: float) -> torch.Tensor:
    difference = target - prediction
    return torch.maximum(q * difference, (q - 1.0) * difference).mean()


def _build_model(
    arch: str,
    input_dim: int,
    static_dim: int,
    horizon: int,
    config: dict,
) -> nn.Module:
    hidden = int(config["neural"]["hidden"])
    if arch == "mlp":
        return MLPForecaster(input_dim, horizon, hidden=hidden)
    cell = "lstm" if arch == "lstm" else "gru"
    return RNNForecaster(static_dim, horizon, hidden=hidden, cell=cell)


def train_neural(
    arch: str,
    data: PooledData,
    horizon: int,
    window: int,
    config: dict,
    seed: int,
) -> tuple[nn.Module, Standardizer]:
    """Entrena una red con pérdida Poisson + pinball y early stopping."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)

    order = np.argsort(data.origin, kind="stable")
    cut = max(1, int(len(order) * 0.85))
    train_idx = order[:cut]
    val_idx = order[cut:]
    if len(val_idx) == 0:
        val_idx = train_idx[-max(1, len(train_idx) // 10):]

    standardizer = Standardizer(data.static[train_idx])
    static_all = standardizer.transform(data.static).astype(np.float32)

    seq_y = torch.from_numpy(data.seq_y)
    seq_d = torch.from_numpy(data.seq_d)
    static = torch.from_numpy(static_all)
    target = torch.from_numpy(data.target / data.scale[:, None])

    input_dim = window * 2 + static_all.shape[1]
    model = _build_model(arch, input_dim, static_all.shape[1], horizon, config)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(config["neural"]["learning_rate"]),
        weight_decay=float(config["neural"]["weight_decay"]),
    )

    batch_size = int(config["neural"]["batch_size"])
    epochs = int(config["neural"]["epochs"])
    patience = int(config["neural"]["patience"])
    quantile_weight = float(config["neural"]["quantile_weight"])
    q90 = float(max(config["quantiles"]))

    def batch_loss(indices: torch.Tensor) -> torch.Tensor:
        log_rate, q90_pred = model(
            seq_y[indices],
            seq_d[indices],
            static[indices],
        )
        poisson = F.poisson_nll_loss(
            log_rate,
            target[indices],
            log_input=True,
            full=False,
        )
        pinball = _pinball(q90_pred, target[indices], q90)
        return poisson + quantile_weight * pinball

    best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    best_value = float("inf")
    stale = 0

    for _ in range(epochs):
        model.train()
        permutation = torch.randperm(len(train_idx))
        for start in range(0, len(permutation), batch_size):
            chunk = permutation[start : start + batch_size]
            indices = torch.from_numpy(train_idx)[chunk]
            optimizer.zero_grad()
            loss = batch_loss(indices)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            value = float(batch_loss(torch.from_numpy(val_idx)).item())
        if value < best_value - 1e-4:
            best_value = value
            stale = 0
            best_state = {
                key: item.detach().clone()
                for key, item in model.state_dict().items()
            }
        else:
            stale += 1
            if stale >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, standardizer


def predict_neural(
    model: nn.Module,
    standardizer: Standardizer,
    series_map: dict[str, RouteSeries],
    route_ids: list[str],
    origin,
    window: int,
    horizon: int,
    route_onehot: dict[str, np.ndarray],
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Predice media y cuantil 0.9 para cada ruta en una ventana."""
    predictions = {}
    for route_id in route_ids:
        series = series_map[route_id]
        ref_idx = series.reference_index(origin)
        sample = series.sample(ref_idx, horizon, window)
        static = np.concatenate(
            [sample["static"], route_onehot[route_id]]
        ).reshape(1, -1)
        static = standardizer.transform(static).astype(np.float32)

        with torch.no_grad():
            log_rate, q90 = model(
                torch.from_numpy(sample["past_y"]).reshape(1, -1),
                torch.from_numpy(sample["past_d"]).reshape(1, -1),
                torch.from_numpy(static),
            )
            mean = torch.exp(log_rate).numpy()[0] * series.scale
            upper = q90.numpy()[0] * series.scale
        predictions[route_id] = (
            np.clip(mean, 0, None),
            np.clip(upper, 0, None),
        )
    return predictions
