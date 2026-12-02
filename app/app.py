"""Aplicación web integrada: demanda, conducción distractiva y recomendación.

Ejecutar desde la raíz del repositorio:

    streamlit run app/app.py

La aplicación solo carga resultados y modelos guardados; nunca reentrena.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
APP_CONFIG = json.loads((Path(__file__).parent / "config.json").read_text(encoding="utf-8"))

st.set_page_config(page_title="Sistema inteligente de transporte", page_icon="🚌", layout="wide")


# ---------------------------------------------------------------------------
# Utilidades comunes
# ---------------------------------------------------------------------------
def ruta_absoluta(relativa: str) -> Path:
    return ROOT / relativa


def barra_lateral() -> None:
    links = APP_CONFIG["links"]
    st.sidebar.title("🚌 Transporte inteligente")
    st.sidebar.markdown(
        "Pronóstico de demanda, detección de conducción distractiva y "
        "recomendación de destinos, integrados en una sola herramienta."
    )
    st.sidebar.markdown("### Enlaces")
    st.sidebar.markdown(f"- [Reporte técnico]({links['reporte']})")
    st.sidebar.markdown(f"- [Repositorio]({links['repositorio']})")
    st.sidebar.markdown(f"- [Video promocional]({links['video_promocional']})")
    st.sidebar.markdown("**Videos de contribución individual**")
    for nombre, url in links["videos_individuales"].items():
        st.sidebar.markdown(f"- [{nombre}]({url})")


# ---------------------------------------------------------------------------
# Módulo 1: demanda y operación
# ---------------------------------------------------------------------------
# Se reutilizan las fórmulas del módulo 1 para que la app y el reporte coincidan.
import copy  # noqa: E402
import sys  # noqa: E402

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from modulo_1.src.sizing import drivers_needed, pair_frames, size_pair  # noqa: E402


@st.cache_data
def cargar_config_modulo1() -> dict:
    return json.loads(ruta_absoluta(APP_CONFIG["demanda"]["config_modulo"]).read_text(encoding="utf-8"))


@st.cache_data
def cargar_pronosticos(nombre: str) -> pd.DataFrame:
    ruta = ruta_absoluta(APP_CONFIG["demanda"][nombre])
    if not ruta.exists():
        return pd.DataFrame()
    return pd.read_csv(ruta, parse_dates=["fecha"])


def nombre_ruta(route_id: str) -> str:
    municipios = cargar_config_modulo1()["divipola"]["municipios"]
    origen, destino = route_id.split("->")
    return f"{municipios.get(origen, origen)} → {municipios.get(destino, destino)}"


def clave_par(route_id: str) -> str:
    return "-".join(sorted(route_id.split("->")))


def pestana_demanda() -> None:
    st.header("Demanda y operación")
    cfg1 = cargar_config_modulo1()
    futuro = cargar_pronosticos("futuro_csv")
    prueba = cargar_pronosticos("forecasts_csv")

    opciones = []
    if not futuro.empty:
        opciones.append("Próximos 30 días (1-30 dic. 2025)")
    if not prueba.empty:
        opciones.append("Periodo de prueba (con demanda real)")
    if not opciones:
        st.warning("No hay pronósticos guardados. Ejecuta `python modulo_1/run_forecast.py`.")
        return
    periodo = st.radio("Periodo", opciones, horizontal=True)
    es_futuro = periodo.startswith("Próximos")
    datos = futuro if es_futuro else prueba[prueba["split"] == "test"]

    c1, c2, c3 = st.columns(3)
    pares = sorted({clave_par(r) for r in datos["route_id"].unique()})
    par = c1.selectbox("Ruta (ida y regreso)", pares, format_func=lambda p: nombre_ruta(p.replace("-", "->")).replace(" → ", " ↔ "))
    modelos = sorted(datos["model"].unique())
    preferido = "lstm" if "lstm" in modelos else modelos[0]
    modelo = c2.selectbox("Modelo", modelos, index=modelos.index(preferido))
    base = c3.radio("Dimensionar con", ["Cuantil P90", "Pronóstico puntual"], horizontal=True)
    columna = "q90" if base == "Cuantil P90" else "y_pred"

    op = copy.deepcopy(cfg1["operacion"])
    st.subheader("Parámetros operativos")
    p1, p2, p3, p4 = st.columns(4)
    op["ocupacion_objetivo"] = p1.slider("Ocupación objetivo", 0.50, 1.00, float(op["ocupacion_objetivo"]), 0.05)
    variacion = p2.slider("Variación de la demanda frente al pronóstico (%)", -30, 30, 0, 5) / 100
    op["capacidad_vehiculo"] = p3.number_input("Sillas por vehículo", 10, 60, int(op["capacidad_vehiculo"]))
    op["reserva_flota"] = p4.slider("Flota de reserva", 0.0, 0.30, float(op["reserva_flota"]), 0.01)
    q1, q2, q3 = st.columns(3)
    op["rutas"][par]["duracion_viaje_h"] = q1.number_input(
        "Duración de un viaje (h)", 0.5, 24.0, float(op["rutas"][par]["duracion_viaje_h"]), 0.5
    )
    op["horas_operacion_dia"] = q2.number_input("Horas de operación por día", 4.0, 24.0, float(op["horas_operacion_dia"]), 1.0)
    op["ausentismo"] = q3.slider("Ausentismo", 0.0, 0.20, float(op["ausentismo"]), 0.01)

    seleccion = datos[(datos["model"] == modelo) & (datos["route_id"].map(clave_par) == par)].copy()
    tablas = pair_frames(seleccion, columna, factor=1 + variacion)
    if par not in tablas:
        st.warning("No hay pronósticos para esa combinación.")
        return
    tabla = size_pair(tablas[par], par, op)
    flota = int(np.ceil(tabla["vehiculos_operacion"].max() * (1 + op["reserva_flota"])))
    conductores = drivers_needed(tabla, op)

    # Gráficas de pronóstico por sentido, con banda hasta el P90.
    cols = st.columns(2)
    for col, route_id in zip(cols, sorted(seleccion["route_id"].unique())):
        serie = seleccion[seleccion["route_id"] == route_id].sort_values("fecha")
        figura = go.Figure()
        figura.add_trace(go.Scatter(x=serie["fecha"], y=serie["q90"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
        figura.add_trace(go.Scatter(
            x=serie["fecha"], y=serie["y_pred"], fill="tonexty", fillcolor="rgba(192,57,43,0.18)",
            line=dict(color="#c0392b", width=2), name="Pronóstico (banda hasta P90)",
        ))
        figura.add_trace(go.Scatter(x=serie["fecha"], y=serie["q90"], line=dict(color="#c0392b", dash="dot"), name="P90"))
        if "y_true" in serie:
            figura.add_trace(go.Scatter(x=serie["fecha"], y=serie["y_true"], line=dict(color="black"), name="Demanda real"))
        figura.update_layout(title=nombre_ruta(route_id), yaxis_title="Pasajeros por día", height=360,
                             margin=dict(t=50, b=30), legend=dict(orientation="h"))
        col.plotly_chart(figura)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Flota requerida (con reserva)", f"{flota} vehículos")
    m2.metric("Conductores en nómina", f"{conductores}")
    m3.metric("Tiempo de ciclo", f"{2 * (op['rutas'][par]['duracion_viaje_h'] + op['rutas'][par]['alistamiento_h']):.1f} h")
    m4.metric("Despachos en el periodo", f"{int(tabla['despachos_ida'].sum() + tabla['despachos_regreso'].sum()):,}".replace(",", "."))

    figura = go.Figure()
    figura.add_trace(go.Bar(x=tabla["fecha"], y=tabla["vehiculos_operacion"], name="Vehículos en operación"))
    figura.add_trace(go.Scatter(x=tabla["fecha"], y=tabla["conductores_turno"], name="Conductores en turno", mode="lines+markers"))
    figura.update_layout(title="Flota y conductores por día", height=340, margin=dict(t=50, b=30), legend=dict(orientation="h"))
    st.plotly_chart(figura)

    if not es_futuro:
        capacidad = op["capacidad_vehiculo"]
        real = pair_frames(seleccion, "y_true")[par]
        sin_atender = ((real["demanda_ida"] - tabla["despachos_ida"] * capacidad).clip(lower=0).sum()
                       + (real["demanda_regreso"] - tabla["despachos_regreso"] * capacidad).clip(lower=0).sum())
        necesarios = size_pair(real, par, op)["vehiculos_operacion"]
        sobrantes = (tabla["vehiculos_operacion"] - necesarios).clip(lower=0).sum()
        c1, c2 = st.columns(2)
        c1.metric("Pasajeros sin atender frente a la demanda real", f"{int(sin_atender):,}".replace(",", "."))
        c2.metric("Vehículos-día sobrantes", f"{int(sobrantes):,}".replace(",", "."))

    with st.expander("Fórmulas y fuentes"):
        st.markdown(
            "- Despachos: `ceil(demanda / (sillas × ocupación))` por sentido.\n"
            "- Vehículos: `ceil(max(despachos ida, regreso) × ciclo / horas de operación)`; ida y regreso comparten flota.\n"
            "- Conductores: horas de conducción contra 42 h semanales y 9 h diarias, con un día de descanso, "
            "ajustado por ausentismo.\n"
            f"- Norma: {op['jornada']['fuente']}"
        )
    with st.expander("Ver tabla diaria"):
        st.dataframe(tabla, hide_index=True)


# ---------------------------------------------------------------------------
# Módulo 2: conducción distractiva
# ---------------------------------------------------------------------------
@st.cache_resource
def cargar_clasificador():
    """Carga el mejor modelo del módulo 2 y su metadato.

    best_model.json debe contener, por ejemplo:
    {"architecture": "resnet18", "classes": [...], "alert_classes": [...],
     "image_size": 224, "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
     "target_layer": "layer4"}
    best_model.pt es el state_dict de la red con la cabeza ya ajustada a las clases.
    """
    cfg = APP_CONFIG["conduccion"]
    ruta_pt, ruta_json = ruta_absoluta(cfg["modelo_pt"]), ruta_absoluta(cfg["modelo_json"])
    if not ruta_pt.exists() or not ruta_json.exists():
        return None, None

    import torch
    import torchvision

    meta = json.loads(ruta_json.read_text(encoding="utf-8"))
    n_clases = len(meta["classes"])
    arquitectura = meta["architecture"]
    modelo = getattr(torchvision.models, arquitectura)(weights=None)
    if hasattr(modelo, "fc"):
        modelo.fc = torch.nn.Linear(modelo.fc.in_features, n_clases)
    else:
        ultima = modelo.classifier[-1]
        modelo.classifier[-1] = torch.nn.Linear(ultima.in_features, n_clases)
    estado = torch.load(ruta_pt, map_location="cpu", weights_only=True)
    modelo.load_state_dict(estado)
    modelo.eval()
    return modelo, meta


def grad_cam(modelo, tensor, capa: str, clase: int) -> np.ndarray:
    """Grad-CAM (Selvaraju et al., 2017) sobre la capa indicada."""
    import torch

    activaciones, gradientes = {}, {}
    modulo = modelo.get_submodule(capa)

    def guardar(_, __, salida):
        activaciones["a"] = salida
        salida.register_hook(lambda g: gradientes.__setitem__("g", g))

    manejador = modulo.register_forward_hook(guardar)
    try:
        modelo.zero_grad()
        salida = modelo(tensor)
        salida[0, clase].backward()
    finally:
        manejador.remove()
    pesos = gradientes["g"].mean(dim=(2, 3), keepdim=True)
    mapa = torch.relu((pesos * activaciones["a"]).sum(dim=1)).squeeze(0)
    mapa = mapa - mapa.min()
    if mapa.max() > 0:
        mapa = mapa / mapa.max()
    return mapa.detach().numpy()


def superponer(imagen, mapa: np.ndarray):
    from matplotlib import colormaps
    from PIL import Image

    mapa_img = Image.fromarray(np.uint8(mapa * 255)).resize(imagen.size, Image.BILINEAR)
    color = colormaps["jet"](np.asarray(mapa_img) / 255.0)[..., :3]
    base = np.asarray(imagen.convert("RGB"), dtype=float) / 255.0
    mezcla = 0.55 * base + 0.45 * color
    return Image.fromarray(np.uint8(mezcla * 255))


def pestana_conduccion() -> None:
    st.header("Conducción distractiva")
    modelo, meta = cargar_clasificador()
    if modelo is None:
        cfg = APP_CONFIG["conduccion"]
        st.warning(
            f"Todavía no hay un modelo guardado en `{cfg['modelo_pt']}` y `{cfg['modelo_json']}`. "
            "Entrena el módulo 2 y guarda el mejor modelo con ese formato."
        )
        st.code(
            "torch.save(model.state_dict(), 'modulo_2/models/best_model.pt')\n"
            "json.dump({'architecture': 'resnet18', 'classes': clases, 'alert_classes': clases_alerta,\n"
            "           'image_size': 224, 'mean': [0.485, 0.456, 0.406], 'std': [0.229, 0.224, 0.225],\n"
            "           'target_layer': 'layer4'}, open('modulo_2/models/best_model.json', 'w'))",
            language="python",
        )
        return

    import torch
    from PIL import Image
    from torchvision import transforms

    umbral = st.slider(
        "Umbral de alerta: probabilidad total de las clases con alerta",
        0.05, 0.95, float(APP_CONFIG["conduccion"]["umbral_alerta"]), 0.05,
    )
    archivo = st.file_uploader("Sube una imagen del conductor", type=["jpg", "jpeg", "png"])
    if archivo is None:
        st.info("Sube una imagen para clasificarla.")
        return

    imagen = Image.open(archivo).convert("RGB")
    transformacion = transforms.Compose([
        transforms.Resize((meta["image_size"], meta["image_size"])),
        transforms.ToTensor(),
        transforms.Normalize(meta["mean"], meta["std"]),
    ])
    tensor = transformacion(imagen).unsqueeze(0)
    with torch.no_grad():
        probabilidades = torch.softmax(modelo(tensor), dim=1)[0].numpy()
    clases = meta["classes"]
    clase_pred = int(probabilidades.argmax())
    alerta_idx = [clases.index(c) for c in meta["alert_classes"]]
    p_alerta = float(probabilidades[alerta_idx].sum())

    col_a, col_b = st.columns(2)
    col_a.image(imagen, caption="Imagen original", width="stretch")
    mapa = grad_cam(modelo, tensor.clone().requires_grad_(True), meta["target_layer"], clase_pred)
    col_b.image(superponer(imagen, mapa), caption=f"Grad-CAM para «{clases[clase_pred]}»", width="stretch")

    if p_alerta >= umbral:
        st.error(f"🚨 ALERTA: probabilidad de conducción distractiva {p_alerta:.1%} (umbral {umbral:.0%})")
    else:
        st.success(f"✅ Sin alerta: probabilidad de conducción distractiva {p_alerta:.1%} (umbral {umbral:.0%})")

    tabla = pd.DataFrame({"Clase": clases, "Probabilidad": probabilidades})
    tabla["Genera alerta"] = tabla["Clase"].isin(meta["alert_classes"])
    figura = go.Figure(go.Bar(
        x=tabla["Probabilidad"], y=tabla["Clase"], orientation="h",
        marker_color=["#d62728" if a else "#2ca02c" for a in tabla["Genera alerta"]],
    ))
    figura.update_layout(title=f"Clase asignada: {clases[clase_pred]}", xaxis_range=[0, 1], height=300, margin=dict(t=50, b=30))
    st.plotly_chart(figura)


# ---------------------------------------------------------------------------
# Módulo 3: recomendación de destinos
# ---------------------------------------------------------------------------
PREFERENCIAS = {
    "Aventura": "Pref_adventure",
    "Playa": "Pref_beach",
    "Ciudad": "Pref_city",
    "Histórico": "Pref_historical",
    "Naturaleza": "Pref_nature",
}


@st.cache_resource
def cargar_recomendador():
    cfg = APP_CONFIG["recomendacion"]
    # Se importa por ruta para no chocar con el paquete `src` de otros módulos.
    spec = importlib.util.spec_from_file_location("neural_model_m3", ruta_absoluta(cfg["codigo_modelo"]))
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo.HybridNeuralRecommender.load(ruta_absoluta(cfg["modelo_json"]))


@st.cache_data
def cargar_datos_recomendacion():
    directorio = ruta_absoluta(APP_CONFIG["recomendacion"]["datos_dir"])
    usuarios = pd.read_csv(directorio / "users.csv")
    catalogo = pd.read_csv(directorio / "catalog.csv")
    historial = pd.read_csv(directorio / "train.csv")
    return usuarios, catalogo, historial


def mostrar_recomendaciones(puntajes: np.ndarray, candidatos: list[int], catalogo: pd.DataFrame, k: int) -> None:
    resultado = pd.DataFrame({"ItemID": candidatos, "Puntaje": puntajes}).sort_values("Puntaje", ascending=False).head(k)
    resultado = resultado.merge(catalogo[["ItemID", "Name", "State", "Type", "BestTimeToVisit"]], on="ItemID")
    resultado.insert(0, "Posición", range(1, len(resultado) + 1))
    resultado = resultado.rename(columns={
        "Name": "Destino", "State": "Estado", "Type": "Tipo", "BestTimeToVisit": "Mejor época",
    })
    st.dataframe(resultado.drop(columns="ItemID"), hide_index=True)


def pestana_recomendacion() -> None:
    st.header("Recomendación de destinos")
    st.caption("Recomendador neuronal híbrido (`modulo_3/models/hybrid_neural.json`), sin reentrenar.")
    modelo = cargar_recomendador()
    usuarios, catalogo, historial = cargar_datos_recomendacion()
    todos = sorted(catalogo["ItemID"].tolist())

    k = st.slider("Número de destinos a mostrar (K)", 1, len(todos), int(APP_CONFIG["recomendacion"]["k"]))
    modo = st.radio("Tipo de cliente", ["Usuario existente", "Perfil nuevo"], horizontal=True)

    if modo == "Usuario existente":
        user_id = st.selectbox("Usuario", usuarios["UserID"].tolist())
        perfil = usuarios.set_index("UserID").loc[user_id]
        gustos = [n for n, c in PREFERENCIAS.items() if perfil[c] == 1]
        st.markdown(
            f"**Preferencias declaradas:** {', '.join(gustos) or 'ninguna'} · "
            f"**Adultos:** {int(perfil['NumberOfAdults'])} · **Niños:** {int(perfil['NumberOfChildren'])}"
        )
        visto = historial[historial["UserID"] == user_id].merge(catalogo[["ItemID", "Name", "Type"]], on="ItemID")
        st.markdown("**Historial (entrenamiento)**")
        if visto.empty:
            st.info("Este usuario no tiene historial en entrenamiento.")
        else:
            st.dataframe(
                visto[["Name", "Type", "Rating", "EventCount"]].rename(columns={
                    "Name": "Destino", "Type": "Tipo", "Rating": "Calificación media", "EventCount": "Visitas",
                }),
                hide_index=True,
            )
        excluir = st.checkbox("Excluir destinos ya visitados", value=True)
        candidatos = [i for i in todos if not (excluir and i in set(visto["ItemID"]))]
        if not candidatos:
            st.warning("El usuario ya visitó todos los destinos del catálogo.")
            return
        puntajes = modelo.score(int(user_id), candidatos)
    else:
        gustos = st.multiselect("¿Qué tipo de viaje te interesa?", list(PREFERENCIAS), default=["Playa"])
        c1, c2 = st.columns(2)
        adultos = c1.number_input("Adultos", 1, 10, 2)
        ninos = c2.number_input("Niños", 0, 10, 0)
        perfil = [1.0 if nombre in gustos else 0.0 for nombre in PREFERENCIAS] + [float(adultos), float(ninos)]
        candidatos = todos
        puntajes = modelo.score_new(perfil, candidatos)

    st.subheader(f"Top {min(k, len(candidatos))} destinos recomendados")
    mostrar_recomendaciones(np.asarray(puntajes), candidatos, catalogo, k)


# ---------------------------------------------------------------------------
def main() -> None:
    barra_lateral()
    st.title("Sistema inteligente para una empresa de transporte intermunicipal")
    tab1, tab2, tab3 = st.tabs(["📈 Demanda y operación", "📷 Conducción distractiva", "🌏 Recomendación de destinos"])
    with tab1:
        pestana_demanda()
    with tab2:
        pestana_conduccion()
    with tab3:
        pestana_recomendacion()


if __name__ == "__main__":
    main()
