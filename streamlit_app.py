# ==============================================================================
# INTERFAZ WEB EN STREAMLIT - TEACHYR4 MULTIMODAL AI
# Conecta con la API REST en Flask (Local o expuesta con Cloudflare Tunnel)
# Matrícula: AL07300286 Claudia Yadira Rivas Arreola
# ==============================================================================

import os
import json
import requests
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Teachyr4 | Asistente IA Docente",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Estilos suaves orientados al dominio escolar
st.markdown(
    """
    <style>
    .header-box {
        background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 100%);
        padding: 1.2rem 1.6rem;
        border-radius: 14px;
        color: white;
        margin-bottom: 1.2rem;
    }
    .header-box h1 { margin: 0; font-size: 1.75rem; color: white; }
    .header-box p { margin: 0.3rem 0 0 0; font-size: 0.95rem; opacity: 0.92; }
    .badge-ok { background:#DCFCE7; color:#166534; padding:4px 10px; border-radius:12px; font-weight:700; font-size:0.82rem; }
    .badge-err { background:#FEE2E2; color:#991B1B; padding:4px 10px; border-radius:12px; font-weight:700; font-size:0.82rem; }
    .trace-card {
        background: #F8FAFC;
        border-left: 4px solid #2563EB;
        padding: 0.75rem 1rem;
        border-radius: 8px;
        font-size: 0.88rem;
        margin-top: 0.4rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# URL inicial desde secrets de Streamlit Cloud o entorno local
URL_POR_DEFECTO = "http://127.0.0.1:5000"
try:
    if "API_FLASK_URL" in st.secrets:
        URL_POR_DEFECTO = st.secrets["API_FLASK_URL"].rstrip("/")
except Exception:
    pass

# Inicialización de estado de sesión
if "api_url" not in st.session_state:
    st.session_state.api_url = URL_POR_DEFECTO
if "id_profesor" not in st.session_state:
    st.session_state.id_profesor = "1"
if "mensajes" not in st.session_state:
    st.session_state.mensajes = [
        {
            "rol": "assistant",
            "texto": (
                "¡Hola, colega! Soy el **Agente Inteligente Híbrido Teachyr4**. "
                "Puedo registrar tareas o indisciplinas paso a paso en tu base de datos, "
                "evaluar alertas de riesgo escolar y clasificar evidencias fotográficas con **ResNet50**."
            ),
            "intencion": "saludo",
            "confianza": 1.0,
            "latencia_ms": 0.0,
            "traza_agente": {
                "capa_activada": "Reactiva (Inicio de sesión)",
                "percepcion": "Apertura de interfaz docente Streamlit",
                "decision": "Presentar capacidades del sistema multimodal",
                "nivel_riesgo": "N/A",
            },
        }
    ]
if "ultima_traza" not in st.session_state:
    st.session_state.ultima_traza = st.session_state.mensajes[0]["traza_agente"]


# ------------------------------------------------------------------------------
# CLIENTE HTTP CON MANEJO DE ERRORES AMIGABLE PARA EL DOCENTE
# ------------------------------------------------------------------------------
def consultar_health(base_url: str):
    try:
        r = requests.get(f"{base_url}/health", timeout=8)
        if r.status_code == 200:
            return True, r.json()
        return False, {"error": f"HTTP {r.status_code}"}
    except requests.exceptions.ConnectionError:
        return False, {"error": "No se pudo conectar con la API Flask. Verifica que esté activa o revisa la URL del túnel."}
    except requests.exceptions.Timeout:
        return False, {"error": "Tiempo de espera agotado al consultar /health."}
    except Exception as e:
        return False, {"error": str(e)}


def enviar_mensaje_chat(texto: str):
    texto = (texto or "").strip()
    if not texto:
        st.warning("Escribe un mensaje antes de enviar.")
        return

    st.session_state.mensajes.append({"rol": "user", "texto": texto})
    payload = {
        "session_id": f"docente_{st.session_state.id_profesor}",
        "id_profesor": st.session_state.id_profesor,
        "mensaje": texto,
    }

    try:
        r = requests.post(f"{st.session_state.api_url}/chat", json=payload, timeout=40)
        if r.status_code == 200:
            data = r.json()
            st.session_state.mensajes.append({
                "rol": "assistant",
                "texto": data.get("respuesta", "Sin respuesta."),
                "intencion": data.get("intencion", "desconocida"),
                "confianza": data.get("confianza", 0.0),
                "latencia_ms": data.get("latencia_ms", 0.0),
                "traza_agente": data.get("traza_agente", {}),
            })
            st.session_state.ultima_traza = data.get("traza_agente", {})
        else:
            detalle = r.json().get("error", r.text) if r.headers.get("Content-Type", "").startswith("application/json") else r.text
            st.session_state.mensajes.append({
                "rol": "assistant",
                "texto": f"⚠️ **Error controlado por la API (HTTP {r.status_code}):** {detalle}",
                "intencion": "error_http",
            })
    except requests.exceptions.ConnectionError:
        st.session_state.mensajes.append({
            "rol": "assistant",
            "texto": "⚠️ **Sin conexión con la API REST (Flask).** Verifica que el servidor local o Cloudflare Tunnel esté encendido.",
            "intencion": "error_conexion",
        })
    except requests.exceptions.Timeout:
        st.session_state.mensajes.append({
            "rol": "assistant",
            "texto": "⚠️ **Tiempo de espera excedido.** El servidor de inferencia o la base de datos tardó demasiado en responder; intenta nuevamente.",
            "intencion": "error_timeout",
        })
    except Exception as e:
        st.session_state.mensajes.append({
            "rol": "assistant",
            "texto": f"⚠️ **Error inesperado en el cliente web:** {str(e)}",
            "intencion": "error_cliente",
        })


# ------------------------------------------------------------------------------
# BARRA LATERAL: CONFIGURACIÓN, CONEXIÓN Y ESTADO DEL AGENTE
# ------------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Configuración de Conexión")
    url_input = st.text_input(
        "URL de la API REST (Flask / Cloudflare Tunnel)",
        value=st.session_state.api_url,
        help="En local usa http://127.0.0.1:5000. En la nube pega la URL https://xxxx.trycloudflare.com",
    ).strip().rstrip("/")
    if url_input:
        st.session_state.api_url = url_input

    st.session_state.id_profesor = st.text_input(
        "ID del Profesor (maestros_db)",
        value=st.session_state.id_profesor,
        help="ID registrado en la tabla profesores de Teachyr4.",
    ).strip()

    ok_health, info_health = consultar_health(st.session_state.api_url)
    if ok_health:
        st.markdown('<span class="badge-ok">🟢 API Flask en línea</span>', unsafe_allow_html=True)
        comps = info_health.get("componentes", {})
        st.caption(f"NLP: {comps.get('nlp', '-')}")
        st.caption(f"Visión: {comps.get('vision', '-')}")
        st.caption(f"Agente: {comps.get('agente', '-')}")
        st.caption(f"Uptime: {info_health.get('uptime_segundos', 0)} s")
    else:
        st.markdown('<span class="badge-err">🔴 API sin conexión</span>', unsafe_allow_html=True)
        st.error(info_health.get("error", "Error de conexión"))

    st.divider()
    st.markdown("### 🧠 Última Traza del Agente")
    traza = st.session_state.ultima_traza or {}
    st.markdown(
        f"""
        <div class="trace-card">
            <b>Capa:</b> {traza.get('capa_activada', 'N/A')}<br>
            <b>Percepción:</b> {traza.get('percepcion', 'N/A')}<br>
            <b>Decisión:</b> {traza.get('decision', 'N/A')}<br>
            <b>Riesgo:</b> {traza.get('nivel_riesgo', 'N/A')}
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    if st.button("🔄 Reiniciar conversación", use_container_width=True):
        st.session_state.mensajes = st.session_state.mensajes[:1]
        st.rerun()


# ------------------------------------------------------------------------------
# ENCABEZADO PRINCIPAL
# ------------------------------------------------------------------------------
st.markdown(
    """
    <div class="header-box">
        <h1>🤖 Teachyr4 — Plataforma Inteligente de Apoyo Docente</h1>
        <p>Integración Multimodal: Procesamiento de Lenguaje Natural (TF-IDF + SVM) • Visión por Computadora (CNN ResNet50) • Agente Inteligente Híbrido</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_chat, tab_vision, tab_agente, tab_monitoreo = st.tabs([
    "💬 Chatbot y Agente Híbrido",
    "📷 Clasificador Visual (ResNet50)",
    "🧠 Alertas de Riesgo Escolar",
    "📈 Monitoreo y Métricas",
])

# ------------------------------------------------------------------------------
# PESTAÑA 1: CHAT MULTITURNO + AGENTE HÍBRIDO
# ------------------------------------------------------------------------------
with tab_chat:
    st.caption("Acciones rápidas del aula:")
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        if st.button("📝 Falta de tarea", use_container_width=True):
            enviar_mensaje_chat("Quiero registrar una falta de tarea")
            st.rerun()
    with c2:
        if st.button("⚠️ Indisciplina", use_container_width=True):
            enviar_mensaje_chat("Anotar indisciplina a un alumno")
            st.rerun()
    with c3:
        if st.button("📊 Estadísticas", use_container_width=True):
            enviar_mensaje_chat("Ver estadisticas grupales")
            st.rerun()
    with c4:
        if st.button("🛠️ Soporte", use_container_width=True):
            enviar_mensaje_chat("Como puedo exportar el archivo a pdf o excel")
            st.rerun()
    with c5:
        if st.button("🧪 Prueba fuera de dominio", use_container_width=True):
            enviar_mensaje_chat("A que hora tocan el timbre del receso")
            st.rerun()

    st.divider()

    for msg in st.session_state.mensajes:
        with st.chat_message(msg["rol"]):
            if msg.get("imagen_bytes"):
                st.image(msg["imagen_bytes"], width=220, caption=msg.get("imagen_nombre", "Evidencia"))
            st.markdown(msg["texto"])
            if msg["rol"] == "assistant" and msg.get("intencion"):
                conf_txt = f" • Confianza: {msg['confianza']*100:.0f}%" if msg.get("confianza") else ""
                lat_txt = f" • Latencia: {msg['latencia_ms']:.1f} ms" if msg.get("latencia_ms") else ""
                st.caption(f"Intención: `{msg['intencion']}`{conf_txt}{lat_txt}")

    entrada_usuario = st.chat_input("Escribe tu solicitud docente (ej. 'Anotar reporte de conducta' o el nombre del alumno)...")
    if entrada_usuario:
        enviar_mensaje_chat(entrada_usuario)
        st.rerun()


# ------------------------------------------------------------------------------
# PESTAÑA 2: CLASIFICADOR VISUAL (ResNet50) INTEGRADO AL AGENTE
# ------------------------------------------------------------------------------
with tab_vision:
    st.subheader("Clasificación Automática de Evidencias Escolares (CNN ResNet50)")
    st.write(
        "Sube la fotografía de un cuaderno, un reporte de conducta o un justificante escolar. "
        "El modelo **ResNet50** en Flask clasificará la evidencia y el **Agente Híbrido** abrirá automáticamente un folio en el chat para vincularla al alumno."
    )

    col_izq, col_der = st.columns([1, 1])

    with col_izq:
        archivo_img = st.file_uploader(
            "Selecciona una imagen escolar (JPG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
        )
        if archivo_img is not None:
            st.image(archivo_img, caption=f"Vista previa: {archivo_img.name}", use_container_width=True)

            if st.button("🔍 Analizar imagen y enviar al Agente", type="primary", use_container_width=True):
                with st.spinner("Ejecutando inferencia con ResNet50 en Flask..."):
                    try:
                        img_bytes = archivo_img.getvalue()
                        files = {"archivo": (archivo_img.name, img_bytes, archivo_img.type or "image/jpeg")}
                        data_form = {
                            "session_id": f"docente_{st.session_state.id_profesor}",
                            "id_profesor": st.session_state.id_profesor,
                        }
                        r = requests.post(
                            f"{st.session_state.api_url}/clasificar-imagen",
                            files=files,
                            data=data_form,
                            timeout=45,
                        )
                        if r.status_code == 200:
                            res = r.json()
                            st.session_state.ultimo_resultado_visual = res
                            st.session_state.ultima_traza = res.get("traza_agente", {})

                            # Inyectar resultado multimodal al historial del chat
                            st.session_state.mensajes.append({
                                "rol": "user",
                                "texto": f"📎 Evidencia enviada: `{archivo_img.name}`",
                                "imagen_bytes": img_bytes,
                                "imagen_nombre": archivo_img.name,
                            })
                            st.session_state.mensajes.append({
                                "rol": "assistant",
                                "texto": res.get("respuesta", ""),
                                "intencion": res.get("intencion", "clasificacion_visual_multimodal"),
                                "confianza": res.get("confianza_visual", 0.0),
                                "latencia_ms": res.get("latencia_ms", 0.0),
                                "traza_agente": res.get("traza_agente", {}),
                            })
                            st.success("✅ Imagen clasificada e integrada al flujo del chat. Ve a la pestaña 'Chatbot y Agente Híbrido' para escribir el nombre del alumno.")
                        else:
                            err_msg = r.json().get("error", r.text) if r.headers.get("Content-Type", "").startswith("application/json") else r.text
                            st.error(f"Error HTTP {r.status_code}: {err_msg}")
                    except requests.exceptions.ConnectionError:
                        st.error("No se pudo conectar con la API REST en Flask.")
                    except Exception as e:
                        st.error(f"Error al procesar la imagen: {str(e)}")

    with col_der:
        res_v = st.session_state.get("ultimo_resultado_visual")
        if res_v:
            st.markdown("#### Resultado de Inferencia Visual")
            m1, m2, m3 = st.columns(3)
            m1.metric("Clase detectada", res_v.get("clase_visual", "-"))
            m2.metric("Confianza", f"{res_v.get('confianza_visual', 0)*100:.1f}%")
            m3.metric("Latencia", f"{res_v.get('latencia_ms', 0):.1f} ms")
            st.info(f"**Etiqueta:** {res_v.get('etiqueta_visual', '-')}\n\n**Motor:** `{res_v.get('motor_visual', '-')}`")

            dist = res_v.get("distribucion_visual", {})
            if dist:
                st.markdown("**Distribución de probabilidades (Softmax):**")
                df_dist = pd.DataFrame({
                    "Categoría": list(dist.keys()),
                    "Probabilidad": [v * 100 for v in dist.values()],
                }).set_index("Categoría")
                st.bar_chart(df_dist)

            st.markdown("**Coordinación con el Agente Híbrido:**")
            st.json(res_v.get("traza_agente", {}))
        else:
            st.info("Sube una imagen de prueba (por ejemplo desde tu carpeta `dataset_imagenes_final`) para ver el resultado de ResNet50 y su coordinación con el Agente.")


# ------------------------------------------------------------------------------
# PESTAÑA 3: PANEL DELIBERATIVO DEL AGENTE (ALERTAS DE RIESGO)
# ------------------------------------------------------------------------------
with tab_agente:
    st.subheader("Razonamiento Deliberativo: Detección Temprana de Riesgo Escolar")
    st.write(
        "El agente consulta las incidencias históricas del docente en `maestros_db` y clasifica a cada estudiante "
        "según su reincidencia: **ALTO** (≥ 3 reportes), **MODERADO** (2 reportes) o **BAJO** (1 reporte)."
    )

    if st.button("🔄 Actualizar diagnóstico desde la base de datos", type="primary"):
        with st.spinner("Consultando incidencias reales en maestros_db..."):
            try:
                r = requests.get(
                    f"{st.session_state.api_url}/agente/diagnostico/{st.session_state.id_profesor}",
                    timeout=35,
                )
                if r.status_code == 200:
                    st.session_state.diagnostico_agente = r.json()
                else:
                    st.error(f"Error HTTP {r.status_code}: {r.text}")
            except Exception as e:
                st.error(f"No se pudo obtener el diagnóstico del agente: {str(e)}")

    diag = st.session_state.get("diagnostico_agente")
    if diag:
        k1, k2, k3 = st.columns(3)
        k1.metric("Incidencias totales en BD", diag.get("total_incidencias", 0))
        k2.metric("Alumnos en Riesgo ALTO", len(diag.get("alumnos_riesgo_alto", [])))
        k3.metric("Alumnos en Riesgo MODERADO", len(diag.get("alumnos_riesgo_moderado", [])))

        resumen = diag.get("resumen_completo", [])
        if resumen:
            st.markdown("#### Ranking de Seguimiento Sugerido por el Agente")
            st.dataframe(pd.DataFrame(resumen), use_container_width=True, hide_index=True)
        else:
            st.success("No se registran incidencias activas para este ID de profesor.")
    else:
        st.info("Presiona el botón superior para ejecutar el análisis deliberativo sobre tus incidencias actuales.")


# ------------------------------------------------------------------------------
# PESTAÑA 4: MONITOREO EN VIVO Y MÉTRICAS DE MODELOS
# ------------------------------------------------------------------------------
with tab_monitoreo:
    st.subheader("Monitoreo Operativo de la API REST y Métricas de Evaluación")

    col_btn, _ = st.columns([1, 3])
    with col_btn:
        st.button("🔄 Refrescar telemetría", use_container_width=True)

    datos_metrics = None
    try:
        r_m = requests.get(f"{st.session_state.api_url}/metrics", timeout=10)
        if r_m.status_code == 200:
            datos_metrics = r_m.json()
    except Exception:
        st.warning("No se pudo consultar `/metrics` en vivo. Mostrando métricas locales guardadas si existen.")

    if datos_metrics:
        op = datos_metrics.get("operacion_en_vivo", {})
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Peticiones totales", op.get("total_peticiones", 0))
        c2.metric("Latencia promedio", f"{op.get('latencia_promedio_ms', 0)} ms")
        c3.metric("Tasa de error", f"{op.get('tasa_error_pct', 0)}%")
        c4.metric("Tasa de fallback", f"{op.get('tasa_fallback_pct', 0)}%")

        eventos = op.get("eventos_recientes", [])
        if eventos:
            st.markdown("#### Bitácora de eventos recientes (API Flask)")
            st.dataframe(pd.DataFrame(eventos), use_container_width=True, hide_index=True)

    # Métricas de entrenamiento (desde API o archivo local)
    eval_mod = (datos_metrics or {}).get("evaluacion_modelos", {})
    if not eval_mod and os.path.exists("modelos/metricas_resumen.json"):
        with open("modelos/metricas_resumen.json", "r", encoding="utf-8") as f:
            eval_mod = json.load(f)

    if eval_mod:
        st.divider()
        st.markdown("#### Métricas Oficiales de los Clasificadores (Conjuntos de Prueba Independientes)")
        nlp_m = eval_mod.get("nlp", {})
        vis_m = eval_mod.get("vision", {})

        df_comp = pd.DataFrame([
            {
                "Módulo": "Clasificador Textual (TF-IDF + SVM)",
                "Dataset (Prueba)": f"{nlp_m.get('total_dataset', 0)} ({nlp_m.get('test_size', 0)})",
                "Accuracy": f"{nlp_m.get('accuracy', 0)*100:.2f}%",
                "Precision": f"{nlp_m.get('precision', 0)*100:.2f}%",
                "Recall": f"{nlp_m.get('recall', 0)*100:.2f}%",
                "F1-Score": f"{nlp_m.get('f1_score', 0)*100:.2f}%",
                "Latencia": f"{nlp_m.get('latencia_ms', 0)} ms",
            },
            {
                "Módulo": "Clasificador Visual (CNN ResNet50)",
                "Dataset (Prueba)": f"{vis_m.get('total_dataset', 0)} ({vis_m.get('test_size', 0)})",
                "Accuracy": f"{vis_m.get('accuracy', 0)*100:.2f}%",
                "Precision": f"{vis_m.get('precision', 0)*100:.2f}%",
                "Recall": f"{vis_m.get('recall', 0)*100:.2f}%",
                "F1-Score": f"{vis_m.get('f1_score', 0)*100:.2f}%",
                "Latencia": f"{vis_m.get('latencia_ms', 0)} ms",
            },
        ])
        st.dataframe(df_comp, use_container_width=True, hide_index=True)

    g1, g2 = st.columns(2)
    with g1:
        if os.path.exists("graficas/roc_y_matriz_texto.png"):
            st.image("graficas/roc_y_matriz_texto.png", caption="Matriz de Confusión y Curva ROC - NLP (SVM)", use_container_width=True)
    with g2:
        if os.path.exists("graficas/roc_y_matriz_visual.png"):
            st.image("graficas/roc_y_matriz_visual.png", caption="Matriz de Confusión y Curva ROC - Visión (ResNet50)", use_container_width=True)