"""Búsqueda de hiperparámetros con validación interna de origen rodante.

Método: búsqueda aleatoria (Bergstra y Bengio, 2012) sobre el espacio definido en
``config["search"]["space"]`` para el MLP y el LSTM, y búsqueda en malla para
los hiperparámetros de los modelos de referencia (``alpha`` del ridge y número
de rezagos del AR). Todas las familias se evalúan con los mismos orígenes
internos de 2023, usando solo datos de entrenamiento: ni la validación de 2025
ni la prueba intervienen en la selección.

Criterio: MASE medio sobre rutas, orígenes y días del horizonte.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from .baselines import baseline_predictions
from .data_analysis import ensure_directories
from .evaluation import make_route_onehot, window_target
from .features import build_route_series, load_processed
from .models_nn import build_pooled_dataset, predict_neural, train_neural


def _mase(predictions: dict, targets: dict, series_map: dict) -> float:
    values = []
    for route_id, (_, _, y_true, observed) in targets.items():
        prediction = predictions[route_id]
        mean = prediction[0] if isinstance(prediction, tuple) else prediction
        errors = np.abs(np.asarray(mean)[: len(y_true)] - y_true)[observed]
        values.append(errors / series_map[route_id].mase_denom)
    return float(np.mean(np.concatenate(values)))


def _train_jobs(jobs: list, workers: int) -> list:
    from .evaluation import _train_one

    if workers <= 1:
        return [_train_one(job) for job in jobs]
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_train_one, jobs))


def sample_configurations(config: dict, arch: str) -> list[dict]:
    """Configuraciones aleatorias; la primera es la configuración por defecto."""
    search = config["search"]
    rng = np.random.default_rng(int(search["seed"]) + (0 if arch == "mlp" else 1))
    space = {**search["space"], **search.get("space_overrides", {}).get(arch, {})}
    trials = [dict(config["neural"][arch])]
    seen = {json.dumps(trials[0], sort_keys=True)}
    attempts = 0
    while len(trials) < int(search["trials_per_family"]) and attempts < 10_000:
        attempts += 1
        candidate = {key: values[int(rng.integers(len(values)))] for key, values in space.items()}
        key = json.dumps(candidate, sort_keys=True)
        if key not in seen:
            seen.add(key)
            trials.append(candidate)
    return trials


def run_search(config: dict, families: list[str] | None = None, quick: bool = False) -> dict:
    """Ejecuta la búsqueda y guarda resultados, presupuesto y mejores configuraciones."""
    directories = ensure_directories(config)
    out_dir = directories["results_dir"] / "busqueda"
    if quick:
        out_dir = directories["results_dir"] / "demo" / "busqueda"
    out_dir.mkdir(parents=True, exist_ok=True)

    families = families or ["ridge", "ar", "mlp", "lstm"]
    horizon = int(config["horizon"])
    history = int(config["history_days"])
    search = config["search"]

    series_map = build_route_series(load_processed(config), config)
    route_ids = sorted(series_map)
    if quick:
        route_ids = route_ids[: int(config["demo"]["routes"])]
    onehot = make_route_onehot(route_ids)
    origins = [pd.Timestamp(o) for o in search["inner_origins"]]
    if quick:
        origins = origins[-2:]
    train_end = pd.Timestamp(config["split"]["train_end"])
    for origin in origins:
        if origin + pd.Timedelta(days=horizon) > train_end:
            raise ValueError(f"El origen interno {origin.date()} usa datos fuera de entrenamiento.")

    targets = {o: {r: window_target(series_map[r], o, horizon) for r in route_ids} for o in origins}
    datasets = {}
    best_path = out_dir / "mejores_configuraciones.json"
    best = json.loads(best_path.read_text(encoding="utf-8")) if best_path.exists() else {}
    budget_rows = []

    for family in families:
        rows = []
        started = time.perf_counter()
        n_fits = 0
        if family in ("ridge", "ar"):
            grid = search["ridge_alpha"] if family == "ridge" else search["ar_lags"]
            key = "ridge_alpha" if family == "ridge" else "ar_lags"
            for value in grid:
                params = {"ridge_alpha": 1.0, "ar_lags": 21, key: value}
                scores = []
                for origin in origins:
                    preds = baseline_predictions(family, series_map, route_ids, origin, history, horizon, params, onehot)
                    scores.append(_mase(preds, targets[origin], series_map))
                    n_fits += 1
                rows.append({key: value, "mase_validacion_interna": float(np.mean(scores))})
                print(f"  {family} {key}={value}: MASE {np.mean(scores):.4f}", flush=True)
        else:
            trials = sample_configurations(config, family)
            if quick:
                trials = trials[:3]
            seeds = list(range(int(search["seeds_per_trial"])))
            max_epochs = int(config["demo"]["max_epochs"]) if quick else None
            for origin in origins:
                if origin not in datasets:
                    datasets[origin] = build_pooled_dataset(series_map, route_ids, origin, history, horizon, onehot)
            # Resultados parciales: permiten reanudar la búsqueda si se interrumpe.
            partial_path = out_dir / f"resultados_{family}_parcial.csv"
            done = pd.read_csv(partial_path) if partial_path.exists() else pd.DataFrame()
            rows = done.to_dict("records")
            done_trials = set(done["trial"]) if not done.empty else set()
            for trial_id, params in enumerate(trials):
                if trial_id in done_trials:
                    continue
                jobs = [(family, datasets[o], horizon, config, seed, params, max_epochs) for o in origins for seed in seeds]
                nets = _train_jobs(jobs, int(config.get("workers", 1)))
                scores, epochs, seconds = [], [], 0.0
                for (_, _, _, _, _, _, _), origin, net in zip(jobs, [o for o in origins for _ in seeds], nets):
                    preds = predict_neural(net, series_map, route_ids, origin, history, horizon, onehot)
                    scores.append(_mase(preds, targets[origin], series_map))
                    epochs.append(net.best_epoch)
                    seconds += net.seconds
                    n_fits += 1
                row = {
                    "trial": trial_id,
                    **params,
                    "parametros_entrenables": nets[0].n_parameters,
                    "mejor_epoca_media": float(np.mean(epochs)),
                    "segundos": seconds,
                    "mase_validacion_interna": float(np.mean(scores)),
                    "mase_std_origenes": float(np.std(scores)),
                }
                rows.append(row)
                pd.DataFrame(rows).to_csv(partial_path, index=False)
                print(
                    f"  {family} trial {trial_id + 1}/{len(trials)}: MASE {row['mase_validacion_interna']:.4f} "
                    f"({row['parametros_entrenables']} parámetros, {seconds:.0f} s)",
                    flush=True,
                )
            n_fits = max(n_fits, len(rows) * len(origins) * len(seeds))

        table = pd.DataFrame(rows).sort_values("mase_validacion_interna").reset_index(drop=True)
        table.to_csv(out_dir / f"resultados_{family}.csv", index=False)
        winner = table.iloc[0].to_dict()
        if family in ("ridge", "ar"):
            key = "ridge_alpha" if family == "ridge" else "ar_lags"
            best[family] = {key: float(winner[key]) if family == "ridge" else int(winner[key])}
        else:
            best[family] = {
                k: (int(winner[k]) if k in ("seq_window", "hidden", "layers", "batch_size") else float(winner[k]))
                for k in config["search"]["space"]
            }
        budget_rows.append(
            {
                "familia": family,
                "configuraciones": int(len(table)),
                "ajustes": n_fits,
                "segundos": time.perf_counter() - started,
                "metodo": "malla" if family in ("ridge", "ar") else "aleatoria",
                "mejor_mase_interno": float(table["mase_validacion_interna"].iloc[0]),
            }
        )
        # Se vuelve a leer el archivo para no borrar familias escritas por otro proceso.
        current = json.loads(best_path.read_text(encoding="utf-8")) if best_path.exists() else {}
        current[family] = best[family]
        best = current
        best_path.write_text(json.dumps(best, indent=2), encoding="utf-8")

    budget = pd.DataFrame(budget_rows)
    budget_path = out_dir / "presupuesto_busqueda.csv"
    if budget_path.exists():
        previous = pd.read_csv(budget_path)
        budget = pd.concat([previous[~previous["familia"].isin(families)], budget], ignore_index=True)
    budget.to_csv(budget_path, index=False)
    print(f"\nMejores configuraciones: {best_path}")
    print(json.dumps(best, indent=2))
    return {"best": best, "budget": budget, "dir": out_dir}
