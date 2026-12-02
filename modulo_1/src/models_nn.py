"""Redes neuronales del módulo 1: MLP con ventanas de rezagos y LSTM/GRU.

Ambas redes se entrenan con todas las rutas a la vez (modelo global). La serie se
divide por la media de entrenamiento de cada ruta y la red produce dos salidas
para los 30 días del horizonte:

* ``log_rate``: logaritmo de la tasa de un modelo de Poisson (pronóstico puntual).
* ``q90``: cuantil 0.9 (``softplus`` para que sea positivo).

Pérdida = NLL de Poisson + ``quantile_weight`` × pérdida pinball(0.9).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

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
    history: int,
    horizon: int,
    route_onehot: dict[str, np.ndarray],
) -> PooledData:
    """Apila las muestras de todas las rutas disponibles en la fecha de referencia."""
    seq_y, seq_d, static, target, scale, origin = [], [], [], [], [], []

    for route_id in route_ids:
        series = series_map[route_id]
        onehot = route_onehot[route_id]
        for sample in series.training_samples(reference, horizon, history):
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
    def __init__(self, values: np.ndarray | None = None) -> None:
        if values is not None:
            self.mean = values.mean(axis=0)
            self.std = values.std(axis=0)
            self.std[self.std < 1e-6] = 1.0

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean) / self.std

    def state_dict(self) -> dict:
        return {"mean": np.asarray(self.mean).tolist(), "std": np.asarray(self.std).tolist()}

    @classmethod
    def from_state(cls, state: dict) -> "Standardizer":
        obj = cls()
        obj.mean = np.asarray(state["mean"], dtype=np.float32)
        obj.std = np.asarray(state["std"], dtype=np.float32)
        return obj


class MLPForecaster(nn.Module):
    """Perceptrón multicapa sobre la ventana de rezagos y las variables estáticas."""

    def __init__(
        self,
        input_dim: int,
        horizon: int,
        hidden: int = 64,
        layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        size = input_dim
        for _ in range(max(1, layers)):
            blocks += [nn.Linear(size, hidden), nn.ReLU(), nn.Dropout(dropout)]
            size = hidden
        self.trunk = nn.Sequential(*blocks)
        self.mean_head = nn.Linear(hidden, horizon)
        self.q90_head = nn.Linear(hidden, horizon)

    def forward(self, seq_y: torch.Tensor, seq_d: torch.Tensor, static: torch.Tensor):
        features = torch.cat([seq_y, seq_d, static], dim=1)
        hidden = self.trunk(features)
        log_rate = self.mean_head(hidden).clamp(-8.0, 8.0)
        q90 = F.softplus(self.q90_head(hidden))
        return log_rate, q90


class RNNForecaster(nn.Module):
    """LSTM (o GRU) sobre la secuencia diaria de pasajeros y despachos."""

    def __init__(
        self,
        static_dim: int,
        horizon: int,
        hidden: int = 64,
        layers: int = 1,
        dropout: float = 0.1,
        cell: str = "lstm",
    ) -> None:
        super().__init__()
        rnn_class = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = rnn_class(
            input_size=2,
            hidden_size=hidden,
            num_layers=max(1, layers),
            dropout=dropout if layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden + static_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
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


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def neural_params(arch: str, config: dict) -> dict:
    """Hiperparámetros de una familia: config.json o, si existe, el resultado de la búsqueda."""
    params = dict(config["neural"][arch])
    if config["neural"].get("use_search_results", False):
        from .data_analysis import resolve_path

        path = resolve_path(config["results_dir"]) / "busqueda" / "mejores_configuraciones.json"
        if path.exists():
            best = json.loads(path.read_text(encoding="utf-8"))
            if arch in best:
                params.update(best[arch])
    return params


def build_model(arch: str, static_dim: int, horizon: int, params: dict) -> nn.Module:
    seq_window = int(params["seq_window"])
    if arch == "mlp":
        return MLPForecaster(
            seq_window * 2 + static_dim,
            horizon,
            hidden=int(params["hidden"]),
            layers=int(params["layers"]),
            dropout=float(params["dropout"]),
        )
    cell = "lstm" if arch == "lstm" else "gru"
    return RNNForecaster(
        static_dim,
        horizon,
        hidden=int(params["hidden"]),
        layers=int(params["layers"]),
        dropout=float(params["dropout"]),
        cell=cell,
    )


def _pinball(prediction: torch.Tensor, target: torch.Tensor, q: float) -> torch.Tensor:
    difference = target - prediction
    return torch.maximum(q * difference, (q - 1.0) * difference).mean()


@dataclass
class TrainedNet:
    arch: str
    model: nn.Module
    standardizer: Standardizer
    params: dict
    seed: int
    history: list[dict]
    best_epoch: int
    epochs_run: int
    n_parameters: int
    seconds: float


def train_neural(
    arch: str,
    data: PooledData,
    horizon: int,
    config: dict,
    seed: int,
    params: dict | None = None,
    max_epochs: int | None = None,
) -> TrainedNet:
    """Entrena una red con pérdida Poisson + pinball y parada temprana.

    La validación interna para la parada temprana son las muestras más recientes
    (``validation_fraction``) del conjunto disponible en el origen.
    """
    start = time.perf_counter()
    params = dict(params or neural_params(arch, config))
    seq_window = int(params["seq_window"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(int(config.get("torch_threads", 1)))

    order = np.argsort(data.origin, kind="stable")
    cut = max(1, int(len(order) * (1 - float(config["neural"]["validation_fraction"]))))
    train_idx = order[:cut]
    val_idx = order[cut:]
    if len(val_idx) == 0:
        val_idx = train_idx[-max(1, len(train_idx) // 10):]

    standardizer = Standardizer(data.static[train_idx])
    static_all = standardizer.transform(data.static).astype(np.float32)

    seq_y = torch.from_numpy(data.seq_y[:, -seq_window:].copy())
    seq_d = torch.from_numpy(data.seq_d[:, -seq_window:].copy())
    static = torch.from_numpy(static_all)
    target = torch.from_numpy(data.target / data.scale[:, None])

    model = build_model(arch, static_all.shape[1], horizon, params)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(params["learning_rate"]),
        weight_decay=float(params["weight_decay"]),
    )

    batch_size = int(params["batch_size"])
    epochs = int(max_epochs or config["neural"]["max_epochs"])
    patience = int(config["neural"]["patience"])
    quantile_weight = float(config["neural"]["quantile_weight"])
    q90 = float(max(config["quantiles"]))

    def batch_loss(indices: torch.Tensor) -> torch.Tensor:
        log_rate, q90_pred = model(seq_y[indices], seq_d[indices], static[indices])
        poisson = F.poisson_nll_loss(log_rate, target[indices], log_input=True, full=False)
        pinball = _pinball(q90_pred, target[indices], q90)
        return poisson + quantile_weight * pinball

    best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    best_value = float("inf")
    best_epoch = 0
    stale = 0
    history: list[dict] = []
    train_tensor = torch.from_numpy(train_idx)
    val_tensor = torch.from_numpy(val_idx)

    for epoch in range(1, epochs + 1):
        model.train()
        permutation = torch.randperm(len(train_idx))
        losses = []
        for start_batch in range(0, len(permutation), batch_size):
            indices = train_tensor[permutation[start_batch : start_batch + batch_size]]
            optimizer.zero_grad()
            loss = batch_loss(indices)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.item()) * len(indices))

        model.eval()
        with torch.no_grad():
            value = float(batch_loss(val_tensor).item())
        history.append(
            {"epoch": epoch, "train_loss": float(np.sum(losses) / len(train_idx)), "val_loss": value}
        )
        if value < best_value - 1e-4:
            best_value = value
            best_epoch = epoch
            stale = 0
            best_state = {key: item.detach().clone() for key, item in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return TrainedNet(
        arch=arch,
        model=model,
        standardizer=standardizer,
        params=params,
        seed=int(seed),
        history=history,
        best_epoch=best_epoch,
        epochs_run=len(history),
        n_parameters=count_parameters(model),
        seconds=time.perf_counter() - start,
    )


def predict_neural(
    net: TrainedNet,
    series_map: dict[str, RouteSeries],
    route_ids: list[str],
    origin,
    history: int,
    horizon: int,
    route_onehot: dict[str, np.ndarray],
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Predice media y cuantil 0.9 para cada ruta a partir de un origen."""
    seq_window = int(net.params["seq_window"])
    predictions = {}
    for route_id in route_ids:
        series = series_map[route_id]
        ref_idx = series.reference_index(origin)
        sample = series.sample(ref_idx, horizon, history)
        if sample is None:
            raise RuntimeError(f"No se puede construir la muestra de {route_id} en {origin}.")
        static = np.concatenate([sample["static"], route_onehot[route_id]]).reshape(1, -1)
        static = net.standardizer.transform(static).astype(np.float32)

        with torch.no_grad():
            log_rate, q90 = net.model(
                torch.from_numpy(sample["past_y"][-seq_window:].copy()).reshape(1, -1),
                torch.from_numpy(sample["past_d"][-seq_window:].copy()).reshape(1, -1),
                torch.from_numpy(static),
            )
            mean = torch.exp(log_rate).numpy()[0] * series.scale
            upper = q90.numpy()[0] * series.scale
        predictions[route_id] = (np.clip(mean, 0, None), np.clip(upper, 0, None))
    return predictions


def save_net(net: TrainedNet, directory: Path, route_ids: list[str], extra: dict | None = None) -> Path:
    """Guarda pesos (``.pt``) y metadatos (``.json``) de una red entrenada."""
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"{net.arch}_seed{net.seed:02d}"
    torch.save(net.model.state_dict(), directory / f"{stem}.pt")
    meta = {
        "arch": net.arch,
        "seed": net.seed,
        "params": net.params,
        "route_ids": route_ids,
        "static_dim": int(len(net.standardizer.mean)),
        "standardizer": net.standardizer.state_dict(),
        "history": net.history,
        "best_epoch": net.best_epoch,
        "epochs_run": net.epochs_run,
        "n_parameters": net.n_parameters,
        "seconds": net.seconds,
    }
    meta.update(extra or {})
    (directory / f"{stem}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return directory / f"{stem}.pt"


def load_net(pt_path: Path, horizon: int) -> tuple[TrainedNet, dict]:
    """Carga una red guardada con :func:`save_net` sin reentrenar."""
    meta = json.loads(pt_path.with_suffix(".json").read_text(encoding="utf-8"))
    model = build_model(meta["arch"], meta["static_dim"], horizon, meta["params"])
    model.load_state_dict(torch.load(pt_path, map_location="cpu", weights_only=True))
    model.eval()
    net = TrainedNet(
        arch=meta["arch"],
        model=model,
        standardizer=Standardizer.from_state(meta["standardizer"]),
        params=meta["params"],
        seed=meta["seed"],
        history=meta["history"],
        best_epoch=meta["best_epoch"],
        epochs_run=meta["epochs_run"],
        n_parameters=meta["n_parameters"],
        seconds=meta["seconds"],
    )
    return net, meta
