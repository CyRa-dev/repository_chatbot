# ==============================================================================
# API REST EN FLASK CON MONITOREO Y MANEJO ESTRUCTURADO DE ERRORES
# Proyecto Final MBIA2602 - Teachyr4
# Matrícula: AL07300286 Claudia Yadira Rivas Arreola
# ==============================================================================

import os
import json
import time
import logging
from collections import deque
from datetime import datetime
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import UnidentifiedImageError

from agente_hibrido import AgenteHibridoTeachyr4

# Configuración de logging estructurado
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("monitoreo_api.log", encoding="utf-8")
    ]
)
logger = logging.getLogger("Teachyr4FlaskAPI")

app = Flask(__name__)
CORS(app)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # Límite seguro: 8 MB por imagen

INICIO_SERVIDOR = time.time()
agente = AgenteHibridoTeachyr4(ruta_modelos="modelos")

# Estado de telemetría y monitoreo en memoria
monitoreo = {
    "total_peticiones": 0,
    "peticiones_chat": 0,
    "peticiones_imagen": 0,
    "total_errores": 0,
    "total_fallbacks": 0,
    "latencias_ms": deque(maxlen=200),
    "conteo_intenciones": {},
    "eventos_recientes": deque(maxlen=30),
}

EXTENSIONES_PERMITIDAS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def registrar_evento(endpoint: str, estado_http: int, latencia_ms: float, detalle: str):
    monitoreo["total_peticiones"] += 1
    monitoreo["latencias_ms"].append(round(latencia_ms, 2))
    if estado_http >= 400:
        monitoreo["total_errores"] += 1

    evento = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "endpoint": endpoint,
        "status": estado_http,
        "latencia_ms": round(latencia_ms, 2),
        "detalle": detalle,
    }
    monitoreo["eventos_recientes"].appendleft(evento)
    logger.info(f"{endpoint} | HTTP {estado_http} | {latencia_ms:.1f} ms | {detalle}")


# ------------------------------------------------------------------------------
# MANEJADORES GLOBALES DE ERRORES HTTP
# ------------------------------------------------------------------------------
@app.errorhandler(404)
def ruta_no_encontrada(e):
    return jsonify({"error": "Ruta no encontrada en la API REST de Teachyr4.", "codigo": 404}), 404


@app.errorhandler(413)
def archivo_demasiado_grande(e):
    return jsonify({"error": "La imagen supera el límite permitido de 8 MB.", "codigo": 413}), 413


@app.errorhandler(500)
def error_interno(e):
    logger.exception("Error interno no controlado")
    return jsonify({"error": "Error interno del servidor de inferencia.", "codigo": 500}), 500


# ------------------------------------------------------------------------------
# ENDPOINT 1: SALUD DEL SERVICIO (/health)
# ------------------------------------------------------------------------------
@app.route("/", methods=["GET"])
@app.route("/health", methods=["GET"])
def health_check():
    uptime_seg = int(time.time() - INICIO_SERVIDOR)
    return jsonify({
        "status": "online",
        "servicio": "Teachyr4 API REST (Flask)",
        "uptime_segundos": uptime_seg,
        "componentes": {
            "nlp": "TF-IDF + SVM (GridSearchCV)",
            "vision": agente.modo_visual,
            "agente": "Agente Inteligente Híbrido (Reactivo + Deliberativo)",
        },
    }), 200


# ------------------------------------------------------------------------------
# ENDPOINT 2: MONITOREO Y MÉTRICAS (/metrics)
# ------------------------------------------------------------------------------
@app.route("/metrics", methods=["GET"])
def obtener_metricas():
    latencias = list(monitoreo["latencias_ms"])
    lat_prom = round(sum(latencias) / len(latencias), 2) if latencias else 0.0
    tasa_error = round(
        (monitoreo["total_errores"] / monitoreo["total_peticiones"]) * 100, 2
    ) if monitoreo["total_peticiones"] > 0 else 0.0
    tasa_fallback = round(
        (monitoreo["total_fallbacks"] / monitoreo["peticiones_chat"]) * 100, 2
    ) if monitoreo["peticiones_chat"] > 0 else 0.0

    metricas_entrenamiento = {}
    ruta_json = os.path.join("modelos", "metricas_resumen.json")
    if os.path.exists(ruta_json):
        with open(ruta_json, "r", encoding="utf-8") as f:
            metricas_entrenamiento = json.load(f)

    return jsonify({
        "operacion_en_vivo": {
            "total_peticiones": monitoreo["total_peticiones"],
            "peticiones_chat": monitoreo["peticiones_chat"],
            "peticiones_imagen": monitoreo["peticiones_imagen"],
            "total_errores": monitoreo["total_errores"],
            "tasa_error_pct": tasa_error,
            "tasa_fallback_pct": tasa_fallback,
            "latencia_promedio_ms": lat_prom,
            "conteo_intenciones": monitoreo["conteo_intenciones"],
            "eventos_recientes": list(monitoreo["eventos_recientes"]),
        },
        "evaluacion_modelos": metricas_entrenamiento,
    }), 200


# ------------------------------------------------------------------------------
# ENDPOINT 3: CHAT CONVERSACIONAL + AGENTE HÍBRIDO (/chat)
# ------------------------------------------------------------------------------
@app.route("/chat", methods=["POST"])
def endpoint_chat():
    t0 = time.perf_counter()
    datos = request.get_json(silent=True)

    if not datos or not isinstance(datos, dict):
        lat = (time.perf_counter() - t0) * 1000
        registrar_evento("/chat", 400, lat, "Cuerpo JSON inválido o ausente")
        return jsonify({"error": "Debes enviar un cuerpo JSON válido con el campo 'mensaje'."}), 400

    mensaje = str(datos.get("mensaje", "")).strip()
    if not mensaje:
        lat = (time.perf_counter() - t0) * 1000
        registrar_evento("/chat", 400, lat, "Mensaje vacío")
        return jsonify({"error": "El campo 'mensaje' no puede estar vacío."}), 400

    session_id = str(datos.get("session_id", "docente_1"))
    id_profesor = datos.get("id_profesor")

    try:
        resultado = agente.procesar_mensaje(session_id, mensaje, id_profesor=id_profesor)
        lat = (time.perf_counter() - t0) * 1000

        monitoreo["peticiones_chat"] += 1
        intencion = resultado.get("intencion", "desconocida")
        monitoreo["conteo_intenciones"][intencion] = monitoreo["conteo_intenciones"].get(intencion, 0) + 1
        if intencion == "desconocida":
            monitoreo["total_fallbacks"] += 1

        resultado["latencia_ms"] = round(lat, 2)
        registrar_evento("/chat", 200, lat, f"intencion={intencion}")
        return jsonify(resultado), 200

    except Exception as e:
        lat = (time.perf_counter() - t0) * 1000
        registrar_evento("/chat", 500, lat, f"Excepción: {str(e)}")
        return jsonify({"error": f"No se pudo procesar el mensaje: {str(e)}"}), 500


# ------------------------------------------------------------------------------
# ENDPOINT 4: CLASIFICACIÓN VISUAL MULTIMODAL (/clasificar-imagen)
# ------------------------------------------------------------------------------
@app.route("/clasificar-imagen", methods=["POST"])
def endpoint_clasificar_imagen():
    t0 = time.perf_counter()

    archivo = request.files.get("archivo") or request.files.get("imagen") or request.files.get("file")
    if archivo is None or not archivo.filename:
        lat = (time.perf_counter() - t0) * 1000
        registrar_evento("/clasificar-imagen", 400, lat, "No se adjuntó imagen")
        return jsonify({"error": "Debes adjuntar un archivo de imagen en el campo 'archivo'."}), 400

    ext = os.path.splitext(archivo.filename.lower())[1]
    if ext not in EXTENSIONES_PERMITIDAS:
        lat = (time.perf_counter() - t0) * 1000
        registrar_evento("/clasificar-imagen", 415, lat, f"Formato no soportado: {ext}")
        return jsonify({
            "error": f"Formato '{ext}' no permitido. Usa JPG, PNG o WEBP."
        }), 415

    session_id = request.form.get("session_id", "docente_1")
    id_profesor = request.form.get("id_profesor")

    try:
        contenido = archivo.read()
        if not contenido:
            lat = (time.perf_counter() - t0) * 1000
            registrar_evento("/clasificar-imagen", 400, lat, "Archivo vacío")
            return jsonify({"error": "El archivo de imagen está vacío."}), 400

        resultado = agente.procesar_evidencia_visual(
            session_id=session_id,
            bytes_imagen=contenido,
            nombre_archivo=archivo.filename,
            id_profesor=id_profesor,
        )
        lat = (time.perf_counter() - t0) * 1000
        monitoreo["peticiones_imagen"] += 1
        resultado["latencia_ms"] = round(lat, 2)
        registrar_evento("/clasificar-imagen", 200, lat, f"clase={resultado['clase_visual']}")
        return jsonify(resultado), 200

    except UnidentifiedImageError:
        lat = (time.perf_counter() - t0) * 1000
        registrar_evento("/clasificar-imagen", 400, lat, "Archivo corrupto o no es imagen")
        return jsonify({"error": "El archivo enviado no corresponde a una imagen válida o está dañado."}), 400
    except Exception as e:
        lat = (time.perf_counter() - t0) * 1000
        registrar_evento("/clasificar-imagen", 500, lat, f"Excepción visual: {str(e)}")
        return jsonify({"error": f"Error al analizar la evidencia visual: {str(e)}"}), 500


# ------------------------------------------------------------------------------
# ENDPOINT 5: DIAGNÓSTICO DELIBERATIVO DEL AGENTE (/agente/diagnostico/<id>)
# ------------------------------------------------------------------------------
@app.route("/agente/diagnostico/<id_profesor>", methods=["GET"])
def endpoint_diagnostico(id_profesor):
    t0 = time.perf_counter()
    try:
        diag = agente.diagnostico_general_profesor(id_profesor)
        lat = (time.perf_counter() - t0) * 1000
        registrar_evento("/agente/diagnostico", 200, lat, f"profesor={id_profesor}")
        return jsonify(diag), 200
    except Exception as e:
        lat = (time.perf_counter() - t0) * 1000
        registrar_evento("/agente/diagnostico", 500, lat, str(e))
        return jsonify({"error": f"Error generando diagnóstico del agente: {str(e)}"}), 500


if __name__ == "__main__":
    puerto = int(os.environ.get("PORT", 5000))
    logger.info(f"Iniciando Teachyr4 API REST en Flask (puerto {puerto}) | Visión: {agente.modo_visual}")
    app.run(host="0.0.0.0", port=puerto, debug=False)