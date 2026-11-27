import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from matplotlib.patches import FancyBboxPatch

from src.data_analysis import (
    ROOT_DIR,
    load_config
)

from src.processed_data import (
    load_processed_data
)

from src.neural_model import (
    HybridNeuralRecommender
)

from src.evaluation_plots import (
    plot_ranking_metrics
)

#Diagrama de arquitectura
def plot_architecture(model, output_path):

    params = model.params_

    settings = model.settings

    du = settings["user_embedding_dim"]
    di = settings["item_embedding_dim"]
    h = settings["hidden_units"]

    n_users = len(
        model.encoder_.user_to_idx_
    )

    n_items = len(
        model.encoder_.item_to_idx_
    )

    input_dim = params["W1"].shape[0]

    fig, ax = plt.subplots(
        figsize=(13, 9)
    )

    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10)

    ax.axis("off")

    def node(x, y, width, height, label):

        patch = FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.08",
            facecolor="#E8F0FA",
            edgecolor="#426A9C"
        )

        ax.add_patch(patch)

        ax.text(
            x + width / 2,
            y + height / 2,
            label,
            ha="center",
            va="center",
            fontsize=10
        )

    def arrow(x1, y1, x2, y2):

        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops={
                "arrowstyle": "->",
                "color": "#666666"
            }
        )

    # Entradas.

    node(0.2, 8.6, 3, 0.8, "UserID")

    node(3.7, 8.6, 3, 0.8, "ItemID")

    node(
        7.2, 8.6, 3, 0.8,
        "Perfil del usuario"
    )

    node(
        10.7, 8.6, 3, 0.8,
        "Categoría del destino"
    )

    # Representaciones.

    node(
        0.2, 6.8, 3, 1.1,
        f"Embedding de usuario\n"
        f"{du} dimensiones\n"
        f"{n_users * du} parámetros"
    )

    node(
        3.7, 6.8, 3, 1.1,
        f"Embedding de destino\n"
        f"{di} dimensiones\n"
        f"{n_items * di} parámetros"
    )

    node(
        7.2, 6.8, 3, 1.1,
        "Multi-Hot: 5\n"
        "Adultos y niños: 2\n"
        "7 características"
    )

    node(
        10.7, 6.8, 3, 1.1,
        "One-Hot\n"
        "5 características"
    )

    for x in [1.7, 5.2, 8.7, 12.2]:

        arrow(x, 8.6, x, 7.9)
        arrow(x, 6.8, 7, 5.9)

    # Capas neuronales.

    node(
        4.3, 5.0, 5.4, 0.9,
        f"Concatenación: {input_dim} componentes"
    )

    arrow(7, 5.0, 7, 4.2)

    hidden_parameters = (
        params["W1"].size
        + params["b1"].size
    )

    node(
        4.3, 3.1, 5.4, 1.1,
        f"Capa oculta: {h} neuronas\n"
        f"ReLU\n"
        f"{hidden_parameters} parámetros"
    )

    arrow(7, 3.1, 7, 2.5)

    node(
        4.3, 1.5, 5.4, 1.0,
        f"Salida sigmoide\n"
        f"{h + 1} parámetros\n"
        "Puntuación de relevancia"
    )

    ax.text(
        7, 0.6,
        f"Total entrenable: "
        f"{model.count_parameters():,} parámetros",
        ha="center",
        fontsize=13,
        fontweight="bold"
    )

    ax.set_title(
        "Arquitectura neuronal híbrida seleccionada",
        fontsize=16
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

#Curvas de aprendizaje
def plot_learning(
    history,
    seed,
    k,
    output_path
):

    data = history[
        history["Seed"] == seed
    ].sort_values("Epoch")

    if data.empty:

        raise ValueError(
            "No existe historial de la semilla."
        )

    best_epoch = int(
        data["BestEpoch"].iloc[0]
    )

    stop_epoch = int(
        data["Epoch"].max()
    )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 5)
    )

    axes[0].plot(
        data["Epoch"],
        data["TrainLoss"],
        label="Función objetivo regularizada"
    )

    axes[0].plot(
        data["Epoch"],
        data["TrainBCE"],
        label="BCE sin ponderación"
    )

    axes[0].set_title(
        "Pérdida de entrenamiento"
    )

    axes[0].set_ylabel("Pérdida")

    axes[1].plot(
        data["Epoch"],
        data["WarmNDCG"],
        label="Warm start"
    )

    axes[1].plot(
        data["Epoch"],
        data["ColdNDCG"],
        label="Cold start"
    )

    axes[1].set_title(
        f"NDCG@{k} de validación"
    )

    axes[1].set_ylabel("NDCG")
    axes[1].set_ylim(0, 1)

    for ax in axes:

        ax.axvline(
            best_epoch,
            linestyle="--",
            color="green",
            label=f"Mejor época: {best_epoch}"
        )

        ax.axvline(
            stop_epoch,
            linestyle=":",
            color="black",
            label=f"Fin: {stop_epoch}"
        )

        ax.set_xlabel("Época")

        ax.legend()
        ax.grid(alpha=0.2)

    fig.suptitle(
        f"Aprendizaje neuronal — semilla {seed}"
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

#Resultado de la búsqueda
def plot_search(search, output_path):

    data = search.sort_values(
        "WarmNDCG",
        ascending=True
    ).reset_index(drop=True)

    positions = np.arange(len(data))

    labels = [
        f"Configuración {int(c)}"
        for c in data["Configuration"]
    ]

    fig, ax = plt.subplots(
        figsize=(10, 8)
    )

    ax.barh(
        positions - 0.18,
        data["WarmNDCG"],
        height=0.34,
        xerr=data[
            "WarmNDCGStd"
        ].fillna(0),
        label="Warm start",
        capsize=2
    )

    ax.barh(
        positions + 0.18,
        data["ColdNDCG"],
        height=0.34,
        xerr=data[
            "ColdNDCGStd"
        ].fillna(0),
        label="Cold start",
        capsize=2
    )

    ax.set_yticks(
        positions,
        labels=labels
    )

    ax.set_xlim(0, 1)

    ax.set_xlabel("NDCG medio")

    ax.set_title(
        "Búsqueda de hiperparámetros neuronales"
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

#Comparar variabilidad
def plot_variability(
    popularity,
    factorization,
    neural,
    k,
    output_path
):

    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 5)
    )

    for split, ax in zip(
        ["validation", "cold_validation"],
        axes
    ):

        def select(frame):

            return frame[
                (frame["Split"] == split)
                & (frame["Segment"] == "All")
                & (frame["K"] == k)
            ].copy()

        pop = select(popularity)
        mf = select(factorization)
        nn = select(neural)

        comparison = pd.concat(
            [
                mf[["Model", "NDCG"]],
                nn[["Model", "NDCG"]]
            ],
            ignore_index=True
        )

        sns.boxplot(
            data=comparison,
            x="Model",
            y="NDCG",
            ax=ax
        )

        sns.stripplot(
            data=comparison,
            x="Model",
            y="NDCG",
            jitter=False,
            alpha=0.4,
            ax=ax
        )

        ax.axhline(
            pop["NDCG"].iloc[0],
            linestyle="--",
            color="gray",
            label="Popularidad (determinista)"
        )

        ax.set_ylim(0, 1)

        ax.set_ylabel(f"NDCG@{k}")

        ax.set_xlabel("Modelo")

        ax.set_title(split)

        ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

#Proyección de los embeddings
def plot_item_embeddings(
    model,
    catalog,
    figures_dir,
    results_dir
):

    item_ids = sorted(
        model.encoder_.item_to_idx_,
        key=model.encoder_.item_to_idx_.get
    )

    embeddings = model.params_["Q"]

    centered = (
        embeddings
        - embeddings.mean(axis=0)
    )

    U, singular_values, Vt = np.linalg.svd(
        centered,
        full_matrices=False
    )

    # Obtener hasta dos componentes principales.
    components = min(
        2,
        len(singular_values)
    )

    projected = (
        U[:, :components]
        * singular_values[:components]
    )

    # Si el embedding tiene dimensión 1,
    # representar la segunda coordenada como cero.
    if projected.shape[1] == 1:

        projected = np.column_stack([
            projected[:, 0],
            np.zeros(len(projected))
        ])

    total_variance = np.sum(
        singular_values ** 2
    )

    explained = np.zeros(2)

    if total_variance > 0:

        explained[:components] = (
            singular_values[:components] ** 2
            / total_variance
        )

    table = pd.DataFrame({
        "ItemID": item_ids,
        "PC1": projected[:, 0],
        "PC2": projected[:, 1]
    })

    table = table.merge(
        catalog[["ItemID", "Name", "Type"]],
        on="ItemID",
        validate="one_to_one"
    )

    table.to_csv(
        results_dir /
        "proyeccion_embeddings_neuronal.csv",
        index=False
    )

    pd.DataFrame({
        "Component": ["PC1", "PC2"],
        "ExplainedVarianceRatio": explained
    }).to_csv(
        results_dir /
        "varianza_embeddings_neuronal.csv",
        index=False
    )

    fig, ax = plt.subplots(
        figsize=(9, 7)
    )

    ax.scatter(
        table["PC1"],
        table["PC2"],
        s=100
    )

    for _, row in table.iterrows():

        ax.annotate(
            row["Name"],
            (row["PC1"], row["PC2"]),
            xytext=(6, 6),
            textcoords="offset points"
        )

    ax.set_xlabel(
        f"PC1 ({explained[0]:.1%})"
    )

    ax.set_ylabel(
        f"PC2 ({explained[1]:.1%})"
    )

    ax.set_title(
        "Proyección PCA de embeddings de destinos"
    )

    ax.grid(alpha=0.3)
    ax.margins(0.25)

    fig.tight_layout()

    fig.savefig(
        figures_dir /
        "embeddings_neuronal_pca.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

def main():

    config = load_config()

    results_dir = (
        ROOT_DIR / config["results_dir"]
    )

    figures_dir = (
        ROOT_DIR / config["figures_dir"]
    )

    models_dir = (
        ROOT_DIR / config["models_dir"]
    )

    figures_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    model = HybridNeuralRecommender.load(
        models_dir / "hybrid_neural.json"
    )

    catalog = load_processed_data(
        "train"
    )["catalog"]

    seed = model.settings["seed"]

    k = config["top_k"]

    # 1. Arquitectura.

    plot_architecture(
        model,
        figures_dir /
        "arquitectura_neuronal.png"
    )

    # 2. Curvas de aprendizaje.

    history = pd.read_csv(
        results_dir /
        "aprendizaje_neuronal.csv"
    )

    plot_learning(
        history,
        seed,
        k,
        figures_dir /
        "aprendizaje_neuronal.png"
    )

    # 3. Búsqueda de hiperparámetros.

    search = pd.read_csv(
        results_dir /
        "busqueda_neuronal.csv"
    )

    plot_search(
        search,
        figures_dir /
        "busqueda_neuronal.png"
    )

    # 4. Comparación de modelos.

    popularity = pd.read_csv(
        results_dir /
        "metricas_popularidad.csv"
    )

    factorization = pd.read_csv(
        results_dir /
        "metricas_factorizacion.csv"
    )

    neural = pd.read_csv(
        results_dir /
        "metricas_neuronal.csv"
    )

    comparison = pd.concat(
        [popularity, factorization, neural],
        ignore_index=True
    )

    for split in [
        "validation",
        "cold_validation"
    ]:

        plot_ranking_metrics(
            comparison,
            split,
            figures_dir /
            f"comparacion_modelos_{split}.png"
        )

    # 5. Variabilidad.

    mf_seeds = pd.read_csv(
        results_dir /
        "metricas_factorizacion_semillas.csv"
    )

    nn_seeds = pd.read_csv(
        results_dir /
        "metricas_neuronal_semillas.csv"
    )

    plot_variability(
        popularity,
        mf_seeds,
        nn_seeds,
        k,
        figures_dir /
        "variabilidad_modelos.png"
    )

    # 6. Proyección de embeddings.

    plot_item_embeddings(
        model,
        catalog,
        figures_dir,
        results_dir
    )

    print(
        "Figuras neuronales generadas correctamente."
    )


if __name__ == "__main__":
    main()