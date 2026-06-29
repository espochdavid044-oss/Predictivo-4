import io
import re
import socket
import textwrap

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import PolynomialFeatures

try:
    import qrcode
except ImportError:
    qrcode = None


APP_TITLE = "Predictivo 4.0: Analisis de Vida Util y Desgaste"
SULZER_RADIAL_SPLIT_URL = "https://www.sulzer.com/en/products/pumps/between-bearing-pumps/radial-split-pumps"
SULZER_API610_URL = "https://www.sulzer.com/en/products/pumps/end-suction-and-overhung-pumps/api-610-and-iso-13709-pumps"
API_610_URL = "https://www.api.org/products-and-services/standards/important-standards-announcements/standard-610"


def obtener_ip_local():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def generar_datos_referencia_sulzer():
    """Perfil didactico: tendencia de deterioro + ruido de medicion de campo."""
    rng = np.random.default_rng(610)
    horas = np.array(
        [
            800, 1900, 2700, 4100, 5200, 6800, 7600, 9300, 10400, 11800,
            13500, 14900, 16300, 18100, 19700, 21400, 22800, 24500, 26200,
            27900, 29500, 31400, 33100, 34700, 36600, 38300, 39900, 41800,
            43400, 45200, 46800, 48600, 50100, 51800, 53500, 55200, 56800,
            58600, 60200,
        ],
        dtype=float,
    )
    h_k = horas / 1000.0

    tendencia = 0.72 + 0.030 * h_k + 0.00108 * h_k**2 + 0.000012 * h_k**3
    ruido_heterogeneo = rng.normal(0.0, 0.16 + 0.0048 * h_k)
    variacion_operativa = 0.16 * np.sin(h_k * 0.72) + 0.10 * np.sin(h_k * 1.85)
    vibracion = np.maximum(0.35, tendencia + ruido_heterogeneo + variacion_operativa)

    return horas, np.round(vibracion, 2)


def valores_a_texto(valores, decimales):
    return ", ".join(f"{valor:.{decimales}f}" for valor in valores)


def parsear_serie_numerica(texto):
    piezas = re.split(r"[,;\n\t ]+", texto.strip())
    return np.array([float(p.replace(",", ".")) for p in piezas if p.strip() != ""], dtype=float)


def preparar_datos(x_vals, y_vals):
    df = pd.DataFrame({"horas": x_vals, "vibracion": y_vals})
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    df = df.sort_values("horas")
    df = df[df["horas"] >= 0]
    return df["horas"].to_numpy().reshape(-1, 1), df["vibracion"].to_numpy()


def ajustar_modelo_polinomial(x_horas, y_vals, degree):
    x_khoras = x_horas / 1000.0
    poly_features = PolynomialFeatures(degree=degree, include_bias=False)
    x_poly = poly_features.fit_transform(x_khoras)
    model = LinearRegression()
    model.fit(x_poly, y_vals)
    return model, poly_features


def predecir(model, poly_features, horas):
    horas_array = np.asarray(horas, dtype=float).reshape(-1, 1)
    pred = model.predict(poly_features.transform(horas_array / 1000.0))
    return np.maximum(pred, 0.0)


def aplicar_tendencia_acumulativa(y_pred):
    return np.maximum.accumulate(np.maximum(y_pred, 0.0))


def encontrar_cruce_umbral(x_range, y_range, limite):
    cruces = np.where(y_range >= limite)[0]
    if len(cruces) == 0:
        return None
    idx = cruces[0]
    return float(x_range[idx])


def construir_figura_tendencia(
    x_vals, y_vals, x_range, y_range, limite_alarma, unidad, equipo_nombre,
):
    fig = go.Figure()
    ymax = max(float(np.max(y_vals)) * 1.12, float(np.max(y_range)) * 1.05, limite_alarma * 1.45)

    fig.add_hrect(y0=0, y1=limite_alarma * 0.75, line_width=0, fillcolor="#2ca25f", opacity=0.11)
    fig.add_hrect(
        y0=limite_alarma * 0.75, y1=limite_alarma, line_width=0, fillcolor="#ffd166", opacity=0.18,
    )
    fig.add_hrect(y0=limite_alarma, y1=ymax, line_width=0, fillcolor="#ef476f", opacity=0.13)

    fig.add_trace(
        go.Scatter(
            x=x_range, y=y_range, mode="lines", name="Ajuste polinomico",
            line=dict(color="#0077ff", width=4),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_vals.flatten(), y=y_vals, mode="markers", name="Mediciones ingresadas",
            marker=dict(color="#e60000", size=9, opacity=0.88, line=dict(width=0.7, color="white")),
        )
    )
    fig.add_hline(
        y=limite_alarma, line_dash="dash", line_color="black",
        annotation_text=f"Umbral critico ({limite_alarma:.2f} {unidad})", annotation_position="top right",
    )
    fig.update_layout(
        title=dict(text=f"Proyección: {equipo_nombre}", x=0.02, xanchor="left"),
        xaxis_title="Horas de funcionamiento",
        yaxis_title=f"Vibracion global ({unidad})",
        template="plotly_white",
        height=450,
        legend=dict(orientation="h", x=0, y=1.1),
        margin=dict(l=20, r=20, t=60, b=30),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)'
    )
    fig.update_xaxes(tickformat=",d")
    fig.update_yaxes(range=[0, ymax])
    return fig


def construir_figura_medidor(valor, limite_alarma, unidad, horas):
    rango_maximo = max(limite_alarma * 1.55, valor * 1.18, 1.0)
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=valor,
            number={"suffix": f" {unidad}", "valueformat": ".2f"},
            title={"text": f"Estado a {horas:,.0f} h", "font": {"size": 18}},
            gauge={
                "axis": {"range": [0, rango_maximo], "tickwidth": 1},
                "bar": {"color": "black", "thickness": 0.18},
                "steps": [
                    {"range": [0, limite_alarma * 0.75], "color": "#9bd59b"},
                    {"range": [limite_alarma * 0.75, limite_alarma], "color": "#ffb65c"},
                    {"range": [limite_alarma, rango_maximo], "color": "#e31a1c"},
                ],
                "threshold": {
                    "line": {"color": "black", "width": 4},
                    "thickness": 0.75,
                    "value": limite_alarma,
                },
            },
        )
    )
    fig.update_layout(
        height=300, 
        margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor='rgba(0,0,0,0)'
    )
    return fig


def construir_waterfall(horas_max, modelo, poly_features, rpm):
    horas_evolucion = np.linspace(0, horas_max, 72)
    freqs_khz = np.linspace(0.0, 3.0, 220)
    severidad_mm_s = predecir(modelo, poly_features, horas_evolucion)
    severidad_mm_s = aplicar_tendencia_acumulativa(severidad_mm_s)
    severidad_norm = severidad_mm_s / max(float(np.max(severidad_mm_s)), 1.0)

    f_1x = max(rpm / 60.0 / 1000.0, 0.01)
    picos = [
        (f_1x, 0.18, 0.010, "1X desbalanceo"),
        (2.0 * f_1x, 0.10, 0.012, "2X desalineacion"),
        (7.0 * f_1x, 0.22, 0.018, "paso de alabes"),
        (18.0 * f_1x, 0.45, 0.024, "rodamiento"),
        (36.0 * f_1x, 0.82, 0.030, "alta frecuencia"),
        (45.0 * f_1x, 0.48, 0.034, "armonico severo"),
    ]

    base_shape = 0.010 + 0.006 * np.sin(freqs_khz * 17.0) ** 2 + 0.004 * np.sin(freqs_khz * 43.0) ** 2
    detalle_espectral = []
    for sev in severidad_norm:
        espectro = base_shape * (0.7 + 1.8 * sev)
        for freq, ganancia, ancho, _ in picos:
            crecimiento = 0.12 + sev**1.65
            espectro += ganancia * crecimiento * np.exp(-((freqs_khz - freq) ** 2) / (2 * ancho**2))
        detalle_espectral.append(espectro)

    detalle_espectral = np.array(detalle_espectral)
    detalle_espectral = detalle_espectral / max(float(np.max(detalle_espectral)), 1.0)

    piso_acumulado = 0.45 + 7.8 * severidad_norm**1.28
    z_grid = piso_acumulado[:, None] + (0.25 + 1.25 * severidad_norm[:, None]) * detalle_espectral
    z_grid = np.maximum.accumulate(z_grid, axis=0)

    x_grid, y_grid = np.meshgrid(horas_evolucion, freqs_khz, indexing="ij")

    fig = go.Figure(
        data=[
            go.Surface(
                x=x_grid, y=y_grid, z=z_grid, colorscale="Turbo", showscale=True,
                colorbar=dict(title="Severidad"),
                contours=dict(
                    x=dict(show=True, color="rgba(255,255,255,0.35)", width=1),
                    y=dict(show=True, color="rgba(255,255,255,0.25)", width=1),
                    z=dict(show=True, color="rgba(0,0,0,0.18)", width=1),
                ),
                hovertemplate="Horas: %{x:,.0f}<br>Frecuencia: %{y:.2f} kHz<br>Indice: %{z:.2f}<extra></extra>",
            )
        ]
    )

    for freq, _, _, etiqueta in picos:
        if 0 <= freq <= 3.0:
            idx_freq = int(np.argmin(np.abs(freqs_khz - freq)))
            fig.add_trace(
                go.Scatter3d(
                    x=horas_evolucion, y=np.full_like(horas_evolucion, freqs_khz[idx_freq]),
                    z=z_grid[:, idx_freq] + 0.035, mode="lines",
                    line=dict(color="rgba(0,0,0,0.72)", width=5), name=etiqueta, showlegend=False,
                    hovertemplate=f"{etiqueta}<br>Horas: %{{x:,.0f}}<br>Frecuencia: {freqs_khz[idx_freq]:.2f} kHz<br>Indice: %{{z:.2f}}<extra></extra>",
                )
            )

    for horas_guia in np.linspace(0, horas_max, 6)[1:]:
        idx_hora = int(np.argmin(np.abs(horas_evolucion - horas_guia)))
        fig.add_trace(
            go.Scatter3d(
                x=np.full_like(freqs_khz, horas_evolucion[idx_hora]), y=freqs_khz,
                z=z_grid[idx_hora] + 0.02, mode="lines",
                line=dict(color="rgba(255,255,255,0.70)", width=3), showlegend=False, hoverinfo="skip",
            )
        )

    fig.update_layout(
        template="plotly_white", height=620, margin=dict(l=0, r=0, b=0, t=20),
        scene=dict(
            xaxis=dict(title="Horas de funcionamiento", range=[0, horas_max], tickformat=",d"),
            yaxis=dict(title="Frecuencia (kHz)", range=[0, 3.0]),
            zaxis=dict(title="Indice acumulado de severidad", rangemode="tozero"),
            camera=dict(eye=dict(x=1.75, y=-1.45, z=1.05)),
            aspectratio=dict(x=1.55, y=1.15, z=0.75),
        ),
        paper_bgcolor='rgba(0,0,0,0)'
    )
    return fig, picos


# -------------------------------------------------------------
# CONFIGURACIÓN DE PÁGINA Y CSS
# -------------------------------------------------------------
st.set_page_config(page_title=APP_TITLE, layout="wide", initial_sidebar_state="expanded")

if "nav_selection" not in st.session_state:
    st.session_state.nav_selection = "🏠 Pantalla Principal"

def go_to_simulador():
    st.session_state.nav_selection = "⚙️ Simulador Predictivo"

# CSS Global: Fondo vibrante y colorido para la app
st.markdown("""
<style>
/* Fondo general con degradado suave pero vivo (inspirado en ondas abstractas) */
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, rgba(255,235,59,0.18) 0%, rgba(156,39,176,0.12) 30%, rgba(0,188,212,0.15) 70%, rgba(76,175,80,0.15) 100%);
}

/* Estilos de la Hero Section (Portada) con colores más vivos */
.hero-container {
    background: linear-gradient(135deg, #7F00FF 0%, #E100FF 50%, #00D2FF 100%);
    padding: 4rem 2rem;
    border-radius: 12px;
    color: white;
    text-align: center;
    margin-bottom: 2rem;
    box-shadow: 0 10px 15px -3px rgba(0,0,0,0.2), 0 4px 6px -2px rgba(0,0,0,0.1);
}
.hero-title {
    font-size: 4rem;
    font-weight: 900;
    margin-bottom: 0.5rem;
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    letter-spacing: -1px;
}
.hero-subtitle {
    font-size: 1.5rem;
    font-weight: 300;
    opacity: 0.95;
}

/* Contenedor del Reporte Técnico (Siempre legible, negro sobre celeste claro) */
.reporte-tecnico {
    background-color: #eaf3fc !important;
    border: 1px solid #cce0ff !important;
    border-left: 8px solid #0055ff !important;
    border-radius: 8px !important;
    padding: 2rem !important;
    color: #000000 !important; 
    font-family: 'Segoe UI', Arial, sans-serif;
    box-shadow: 0 4px 6px rgba(0,0,0,0.05);
}
.reporte-tecnico h1, .reporte-tecnico h2, .reporte-tecnico h3, .reporte-tecnico h4 {
    color: #003399 !important;
    margin-top: 1rem;
    margin-bottom: 0.5rem;
    border-bottom: 1px solid #cce0ff;
    padding-bottom: 0.2rem;
}
.reporte-tecnico p, .reporte-tecnico li, .reporte-tecnico strong, .reporte-tecnico b {
    color: #000000 !important;
    line-height: 1.6;
    font-size: 1.05rem;
}
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------------------
# NAVEGACIÓN LATERAL
# -------------------------------------------------------------
st.sidebar.radio("Navegación", ["🏠 Pantalla Principal", "⚙️ Simulador Predictivo"], key="nav_selection")
st.sidebar.divider()

if st.session_state.nav_selection == "🏠 Pantalla Principal":
    # --- PANTALLA PRINCIPAL ---
    st.markdown("""
    <div class="hero-container">
        <div class="hero-title">Predictivo 4.0</div>
        <div class="hero-subtitle">Análisis de Vida Útil y Desgaste Industrial</div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### Bienvenido al Sistema de Mantenimiento Predictivo")
    st.write(
        "Este simulador es el resultado de nuestro proyecto integrador, combinando áreas como "
        "álgebra lineal, cálculo, comunicación, metodología de la investigación y programación. "
        "Nuestro objetivo es demostrar el uso de la **regresión polinomial** para la detección de fallas "
        "en el mantenimiento industrial."
    )
    
    st.info(
        "**Objeto de Estudio:**\n"
        "Bomba centrífuga multietapa Sulzer HPcp / API 610 tipo BB5. Este equipo es utilizado en el "
        "sector petrolero, trabajando bajo condiciones severas de alta presión. Su deterioro se monitorea a "
        "través de la medición de vibraciones globales (mm/s)."
    )
    
    st.success(
        "**¿Por qué medimos en mm/s?**\n"
        "La medición de la vibración global en **mm/s (velocidad RMS)** es el estándar dictado por normas "
        "como la **ISO 20816** (antigua ISO 10816). La velocidad de vibración representa directamente la "
        "*energía destructiva* o de fatiga en la máquina, siendo ideal para detectar problemas comunes como "
        "desbalanceos, desalineaciones y solturas mecánicas en equipos industriales rotativos."
    )
    
    st.write("---")
    col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
    with col_btn2:
        st.button("⚙️ Ingresar al Simulador Predictivo", type="primary", use_container_width=True, on_click=go_to_simulador)

elif st.session_state.nav_selection == "⚙️ Simulador Predictivo":
    # --- SIMULADOR PREDICTIVO ---
    st.title("Simulador Predictivo: Regresión Polinomial")
    
    st.sidebar.header("1. Parametros del equipo")
    equipo_nombre = st.sidebar.text_input("Nombre de la maquinaria", value="Bomba Sulzer HPcp / BB5")
    unidad = st.sidebar.text_input("Unidad de medida global", value="mm/s")
    limite_alarma = st.sidebar.number_input(f"Umbral critico de vibracion ({unidad})", min_value=0.1, value=7.5, step=0.5)
    rpm_nominal = st.sidebar.number_input("Velocidad nominal para espectro (rpm)", min_value=300, value=3600, step=100)

    st.sidebar.header("2. Ingreso de datos historicos")
    tab_manual, tab_excel = st.sidebar.tabs(["Manual", "Cargar Excel"])

    default_x, default_y = generar_datos_referencia_sulzer()
    x_vals_final = None
    y_vals_final = None
    datos_validos = False

    with tab_manual:
        st.caption("Datos de referencia simulados: tendencia creciente + ruido de sensores.")
        x_input = st.text_area("Horas de funcionamiento (X)", valores_a_texto(default_x, 0), height=150)
        y_input = st.text_area(f"Nivel de vibracion ({unidad})", valores_a_texto(default_y, 2), height=150)

        try:
            x_parseado = parsear_serie_numerica(x_input)
            y_parseado = parsear_serie_numerica(y_input)
            if len(x_parseado) == len(y_parseado) and len(x_parseado) > 2:
                x_vals_final, y_vals_final = preparar_datos(x_parseado, y_parseado)
                datos_validos = len(x_vals_final) > 2
            else:
                st.warning("La cantidad de horas y mediciones debe coincidir.")
        except Exception as exc:
            st.warning(f"No se pudieron leer los datos manuales: {exc}")

    with tab_excel:
        archivo_subido = st.file_uploader("Seleccionar archivo .csv o .xlsx", type=["csv", "xlsx"])
        if archivo_subido is not None:
            try:
                if archivo_subido.name.lower().endswith(".csv"):
                    df = pd.read_csv(archivo_subido)
                else:
                    df = pd.read_excel(archivo_subido)

                col_x = st.selectbox("Columna de horas (X):", df.columns)
                col_y = st.selectbox("Columna de medicion (Y):", df.columns)
                x_vals_final, y_vals_final = preparar_datos(df[col_x].to_numpy(), df[col_y].to_numpy())
                datos_validos = len(x_vals_final) > 2
            except Exception as exc:
                st.error(f"Error al leer el archivo: {exc}")

    st.sidebar.header("3. Parametros del modelo")
    degree = st.sidebar.slider("Grado del polinomio", min_value=1, max_value=5, value=3)
    forzar_monotonia = st.sidebar.checkbox("Forzar tendencia acumulativa no decreciente", value=True)

    with st.sidebar.expander("Acceso publico (codigo QR)"):
        ip_local = obtener_ip_local()
        link_app = st.text_input("URL de la aplicacion:", value=f"http://{ip_local}:8501")
        if qrcode is not None:
            qr = qrcode.QRCode(version=1, box_size=8, border=2)
            qr.add_data(link_app)
            qr.make(fit=True)
            img_qr = qr.make_image(fill_color="black", back_color="white")
            buf = io.BytesIO()
            img_qr.save(buf, format="PNG")
            st.image(buf, caption="Escanea para abrir el simulador")

    if not datos_validos:
        st.warning("Esperando datos validos en la barra lateral.")
    else:
        try:
            x_vals = x_vals_final
            y_vals = y_vals_final

            model, poly_features = ajustar_modelo_polinomial(x_vals, y_vals, degree)

            max_x = float(x_vals.max())
            x_range = np.linspace(0, max_x * 1.35, 600)
            y_range_pred = predecir(model, poly_features, x_range)
            if forzar_monotonia:
                y_range_plot = aplicar_tendencia_acumulativa(y_range_pred)
            else:
                y_range_plot = y_range_pred

            y_pred_actual = predecir(model, poly_features, x_vals.flatten())
            r2 = r2_score(y_vals, y_pred_actual)
            mse = mean_squared_error(y_vals, y_pred_actual)
            cruce_umbral = encontrar_cruce_umbral(x_range, y_range_plot, limite_alarma)

            # Contenedor para Ajuste Matemático
            with st.container():
                st.subheader("1. Ecuación Matemática del Modelo")
                st.latex(r"y = \beta_0 + \beta_1 x + \beta_2 x^2 + \beta_3 x^3 + ... + \beta_n x^n + \epsilon")
                
                col_plot, col_metrics = st.columns([2, 1])
                with col_plot:
                    fig_trend = construir_figura_tendencia(x_vals, y_vals, x_range, y_range_plot, limite_alarma, unidad, equipo_nombre)
                    st.plotly_chart(fig_trend, use_container_width=True)
                with col_metrics:
                    st.metric("Grado del Polinomio", degree)
                    st.metric("R² (Bondad de Ajuste)", f"{r2:.4f}")
                    st.metric("MSE (Error Cuadrático)", f"{mse:.4f}")
                    if cruce_umbral is not None:
                        st.metric("Cruce de Umbral Estimado", f"{cruce_umbral:,.0f} h")
                    else:
                        st.metric("Cruce de Umbral Estimado", "No alcanzado")

            st.divider()
            
            # Contenedor para Predicción
            with st.container():
                st.subheader("2. Simulación de Falla (Tacómetro)")
                
                col_pred_input, col_gauge = st.columns([1, 1])
                with col_pred_input:
                    future_x = st.number_input(
                        "Predecir estado del equipo a las X horas:",
                        min_value=0.0,
                        value=float(max_x + 2000),
                        step=1000.0,
                    )
                    raw_future = float(predecir(model, poly_features, [future_x])[0])
                    if forzar_monotonia:
                        historial_pred = predecir(model, poly_features, np.linspace(0, future_x, 500))
                        future_pred = float(np.max(historial_pred))
                    else:
                        future_pred = raw_future

                    porcentaje = (future_pred / limite_alarma) * 100

                    if future_pred >= limite_alarma:
                        st.error(f"**ALERTA DE FALLA:** a las {future_x:,.0f} h se estima {future_pred:.2f} {unidad}. ({porcentaje:.1f}%)")
                    elif future_pred >= limite_alarma * 0.75:
                        st.warning(f"**PRECAUCIÓN:** a las {future_x:,.0f} h se estima {future_pred:.2f} {unidad}. ({porcentaje:.1f}%)")
                    else:
                        st.success(f"**ESTABLE:** a las {future_x:,.0f} h se estima {future_pred:.2f} {unidad}. ({porcentaje:.1f}%)")
                        
                with col_gauge:
                    fig_gauge = construir_figura_medidor(future_pred, limite_alarma, unidad, future_x)
                    st.plotly_chart(fig_gauge, use_container_width=True)

            st.divider()

            # Contenedor para Cascada
            with st.container():
                st.subheader("3. Análisis de Frecuencias (Cascada 3D)")
                horas_waterfall = max(max_x * 1.15, future_x)
                fig_waterfall, picos = construir_waterfall(horas_waterfall, model, poly_features, rpm_nominal)
                st.plotly_chart(fig_waterfall, use_container_width=True)
                
            st.divider()

            # -------------------------------------------------------------
            # BOTÓN Y REPORTE TÉCNICO (Sin indentación de Markdown)
            # -------------------------------------------------------------
            if st.button("📄 Generar Informe Técnico de Resultados", type="primary", use_container_width=True):
                
                estado_conclusion = ""
                if porcentaje >= 100:
                    estado_conclusion = "CRÍTICO. Se requiere detención inmediata y mantenimiento correctivo para evitar daños mayores en componentes mecánicos como álabes y rodamientos."
                elif porcentaje >= 75:
                    estado_conclusion = "ALERTA. El equipo se encuentra en zona de precaución. Se recomienda planificar un mantenimiento preventivo a corto plazo."
                else:
                    estado_conclusion = "ESTABLE. La proyección indica que la bomba opera dentro de márgenes mecánicos seguros."

                # Utilizamos textwrap.dedent para evitar que los 4 espacios en blanco
                # conviertan el texto en un bloque de código (lo cual evita el desbordamiento horizontal).
                informe_texto = textwrap.dedent(f"""
                <div class="reporte-tecnico">
                <h2>INFORME TÉCNICO: Análisis Predictivo de Vibraciones</h2>
                <hr>
                
                <h4>1. Objetivo y Metodología</h4>
                <p>El presente informe técnico evalúa el comportamiento vibracional de la maquinaria <b>{equipo_nombre}</b> (tipo API 610 BB5). 
                El análisis se realiza mediante la aplicación de <b>regresión polinomial (álgebra y cálculo multivariable)</b> sobre una muestra de <b>{len(x_vals)} lecturas históricas</b> de campo. 
                El objetivo es determinar la vida útil restante antes de que el nivel de vibración global (en {unidad}) alcance la zona de falla mecánica.</p>
                
                <h4>2. Ajuste Matemático y Varianza</h4>
                <p>El modelo predictivo actual emplea un polinomio de grado <b>{degree}</b>. El ajuste estadístico a los datos históricos revela un <b>Coeficiente de Determinación (R²) de {r2:.4f}</b> y un <b>Error Cuadrático Medio (MSE) de {mse:.4f}</b>.</p>
                <p>{"La alta correlación (R² > 0.9) valida el modelo matemático para efectuar proyecciones de vida útil seguras." if r2 > 0.9 else "Se aconseja recalibrar los datos muestrales o el grado del polinomio, puesto que la dispersión afecta la certidumbre de la proyección."}</p>
                
                <h4>3. Proyección Predictiva</h4>
                <p>Tomando como base un límite operacional de seguridad establecido en <b>{limite_alarma} {unidad}</b>:</p>
                <ul>
                    <li><b>Proyección de Ruptura Matemática:</b> {"El modelo calcula el cruce del umbral crítico a las <b>{:,.0f} horas</b> de funcionamiento continuo.".format(cruce_umbral) if cruce_umbral is not None else "En el periodo evaluado, la tendencia no alcanza el límite de ruptura geométrica."}</li>
                    <li><b>Simulación a Escala ({future_x:,.0f} hrs):</b> Se anticipa una amplitud de vibración de <b>{future_pred:.2f} {unidad}</b>, representando un consumo de <b>{porcentaje:.1f}%</b> del margen dinámico.</li>
                </ul>

                <h4>4. Análisis Espectral (Espectro Waterfall)</h4>
                <p>La extrapolación matemática 3D muestra que las componentes de falla dominante evolucionarán según las RPM del eje ({rpm_nominal} rpm). Los picos de alta severidad están modelados sobre armónicos como:</p>
                <ul>
                    <li>Frecuencia de paso de álabes (Blade Pass Frequency)</li>
                    <li>Frecuencias fundamentales 1X (desbalanceo) y 2X (desalineación)</li>
                    <li>Altas frecuencias asociadas a deterioro microscópico en pistas de rodamientos</li>
                </ul>

                <h4>5. Conclusión y Dictamen de Mantenimiento</h4>
                <p><b>Estado Actual de la Simulación:</b> {estado_conclusion}</p>
                </div>
                """)
                
                st.markdown(informe_texto, unsafe_allow_html=True)
                
                # Se oculta el globo aerostático al presionar el botón por estética (opcional)
                st.balloons()

        except Exception as exc:
            st.error(f"Error procesando la grafica matematica. Revisa los datos. Detalle: {exc}")
            # Esto va justo después de calcular el cruce_umbral
            cruce_umbral = encontrar_cruce_umbral(x_range, y_range_plot, limite_alarma)

            st.info(
                "**Contexto del equipo:** La Sulzer HPcp / BB5 es una bomba centrifuga multietapa de carcasa tipo barril, "
                "usada en servicios de alta presion como inyeccion de agua, transporte de crudo offshore y lineas remotas. "
                "Funciona convirtiendo energia mecanica del eje en energia hidraulica mediante varios impulsores; por eso, el aumento "
                "de vibracion en mm/s puede asociarse con desgaste, desbalanceo, desalineacion, holguras o deterioro de rodamientos. "
                "En esta app, las horas de operacion son la variable de carga acumulada y la vibracion es el indicador que permite "
                "estimar tendencia de deterioro."
            )

            # Contenedor para Ajuste Matemático
            with st.container():
                st.subheader("1. Ecuación Matemática del Modelo")

