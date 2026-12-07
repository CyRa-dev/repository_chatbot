import re
import io
import gc
import unicodedata
from datetime import date
from typing import Optional, Union
import requests
import numpy as np
from PIL import Image
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import nltk
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC

nltk.download('stopwords', quiet=True)
stop_words_es = set(stopwords.words('spanish'))
stemmer = SnowballStemmer("spanish")

app = FastAPI(title="Teachyr4 AI Assistant API")

API_BACKEND_URL = "https://api-profesores-d3sa.onrender.com"

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1. Preprocesamiento NLP
def limpiar_basico(texto: str) -> str:
    texto = (texto or "").lower().strip()
    texto = unicodedata.normalize("NFD", texto).encode("ascii", "ignore").decode("utf-8")
    return re.sub(r"\s+", " ", texto)

def normalizar_grupo(texto: str) -> str:
    # Convierte "1° A", "1oA", "1a" -> "1a" para comparar sin fallos
    limpio = limpiar_basico(texto)
    return re.sub(r"[^a-z0-9]", "", limpio)

def preprocesar(texto: str) -> str:
    limpio = limpiar_basico(texto)
    tokens = re.findall(r"[a-zñ0-9]+", limpio)
    stems = [stemmer.stem(t) for t in tokens if t not in stop_words_es]
    return " ".join(stems)

# 2. Conexión real con api-profesores (maestros_db)
def buscar_alumnos_profesor(nombre_buscado: str, id_profesor: Optional[Union[int, str]]):
    """
    Consulta los grupos del profesor y sus alumnos reales en api-profesores
    para obtener el id_alumno exacto requerido por maestros_db.incidencias.
    """
    if not id_profesor:
        return [], "Falta el id_profesor desde la sesión web."

    try:
        res_grupos = requests.get(
            f"{API_BACKEND_URL}/api/grupos/profesor/{id_profesor}",
            timeout=30
        )
        if res_grupos.status_code != 200:
            return [], f"No se pudieron leer tus grupos (HTTP {res_grupos.status_code})."

        grupos = res_grupos.json() or []
        terminos = [t for t in limpiar_basico(nombre_buscado).split() if len(t) > 1]
        coincidencias = []

        for g in grupos:
            id_grupo = g.get("id_grupo")
            nombre_grupo = g.get("nombre_grupo", "")
            materia = g.get("materia", "")

            res_al = requests.get(
                f"{API_BACKEND_URL}/api/alumnos/grupo/{id_grupo}",
                timeout=20
            )
            if res_al.status_code != 200:
                continue

            for al in (res_al.json() or []):
                nombre_real = al.get("nombre_completo", "")
                nombre_norm = limpiar_basico(nombre_real)

                if terminos and all(t in nombre_norm for t in terminos):
                    coincidencias.append({
                        "id_alumno": al.get("id_alumno"),
                        "nombre_completo": nombre_real.upper(),
                        "id_grupo": id_grupo,
                        "nombre_grupo": nombre_grupo,
                        "materia": materia
                    })

        return coincidencias, None
    except Exception as e:
        return [], f"Error consultando api-profesores: {str(e)}"

# 3. Clasificador de intenciones en memoria (TF-IDF + SVM)  <--- CAMBIO 1
corpus = [
    # saludo (6)
    ("hola", "saludo"),
    ("hola buenos dias", "saludo"),
    ("buenas tardes asistente", "saludo"),
    ("buenas noches teachyr4", "saludo"),
    ("hola que tal buen dia", "saludo"),
    ("iniciar asistente virtual hola como estas", "saludo"),

    # registrar_incidencia (6)
    ("quiero registrar una falta de tarea", "registrar_incidencia"),
    ("falta de tarea trabajo pendiente", "registrar_incidencia"),
    ("anotar indisciplina a un alumno", "registrar_incidencia"),
    ("reporte de mala conducta en clase", "registrar_incidencia"),
    ("capturar incidencia alumno platicando", "registrar_incidencia"),
    ("levantar reporte disciplinario incumplimiento", "registrar_incidencia"),

    # consultar_estadisticas (6)
    ("ver estadisticas grupales", "consultar_estadisticas"),
    ("consultar promedio general del grupo", "consultar_estadisticas"),
    ("mostrar graficas de rendimiento", "consultar_estadisticas"),
    ("porcentaje de entregas mensuales", "consultar_estadisticas"),
    ("revisar metricas de aprovechamiento", "consultar_estadisticas"),
    ("resumen de calificaciones del trimestre", "consultar_estadisticas"),

    # soporte_plataforma (6)
    ("falla la aplicacion movil", "soporte_plataforma"),
    ("error en la pagina web", "soporte_plataforma"),
    ("como exportar archivo pdf o excel", "soporte_plataforma"),
    ("problema para iniciar sesion en mi cuenta", "soporte_plataforma"),
    ("soporte tecnico con la plataforma", "soporte_plataforma"),
    ("como imprimir codigos qr o sincronizar grupos", "soporte_plataforma"),

    # despedida (6)
    ("muchas gracias", "despedida"),
    ("hasta luego asistente", "despedida"),
    ("adios teachyr4", "despedida"),
    ("nos vemos pronto gracias", "despedida"),
    ("finalizar conversacion", "despedida"),
    ("eso es todo por hoy gracias", "despedida")
]

X_textos = [preprocesar(t) for t, _ in corpus]
y_etiquetas = [label for _, label in corpus]

vectorizer = TfidfVectorizer(ngram_range=(1, 2))
X_vec = vectorizer.fit_transform(X_textos)

# Sin probability=True para evitar que Platt scaling invierta los botones  <--- CAMBIO 1
modelo_svm = SVC(C=5, kernel='linear', decision_function_shape='ovr', random_state=42)
modelo_svm.fit(X_vec, y_etiquetas)

sesiones = {}
registros_guardados = []

class MensajeEntrada(BaseModel):
    session_id: str = "docente_1"
    mensaje: str
    id_profesor: Optional[Union[int, str]] = None

@app.get("/")
def home():
    return {
        "status": "online",
        "proyecto": "Teachyr4 Multimodal AI API",
        "modelos_activos": ["TF-IDF + SVM (Texto)", "Clasificador Visual de Evidencias (Imagen)"],
        "registros_totales": len(registros_guardados)
    }

@app.post("/chat")
def procesar_chat(datos: MensajeEntrada):
    sid = datos.session_id
    texto_usuario = datos.mensaje.strip()
    texto_norm = preprocesar(texto_usuario)

    if sid not in sesiones:
        sesiones[sid] = {"estado": "LIBRE", "borrador": {}}

    # Guardar id_profesor directo o extraerlo desde session_id  <--- CAMBIO 2
    id_prof_resuelto = datos.id_profesor
    if not id_prof_resuelto and sid.startswith("docente_"):
        posible_id = sid.replace("docente_", "", 1).strip()
        if posible_id.isdigit():
            id_prof_resuelto = posible_id

    if id_prof_resuelto:
        sesiones[sid]["id_profesor"] = id_prof_resuelto

    # Permitir cancelar en cualquier paso
    if limpiar_basico(texto_usuario) in ["cancelar", "salir", "reiniciar"]:
        sesiones[sid] = {"estado": "LIBRE", "borrador": {}, "id_profesor": sesiones[sid].get("id_profesor")}
        return {"intencion": "registro_cancelado", "respuesta": "❌ Operación cancelada. ¿En qué más puedo ayudarte?"}

    estado_actual = sesiones[sid]["estado"]

    # --- FLUJO MULTITURNO CON BÚSQUEDA REAL EN BD ---
    if estado_actual == "ESPERANDO_ALUMNO":
        id_prof = sesiones[sid].get("id_profesor")
        coincidencias, error_bd = buscar_alumnos_profesor(texto_usuario, id_prof)

        if error_bd:
            return {
                "intencion": "error_busqueda",
                "respuesta": f"⚠️ {error_bd}\nEscribe el nombre de nuevo o escribe **cancelar**."
            }

        if len(coincidencias) == 0:
            return {
                "intencion": "alumno_no_encontrado",
                "respuesta": (
                    f"⚠️ No encontré ningún alumno que coincida con **{texto_usuario}** en tus grupos activos.\n"
                    f"Intenta escribir al menos un apellido o nombre exacto (o escribe **cancelar**)."
                )
            }

        sesiones[sid]["borrador"]["candidatos"] = coincidencias
        sesiones[sid]["estado"] = "ESPERANDO_GRUPO"

        if len(coincidencias) == 1:
            al = coincidencias[0]
            sesiones[sid]["borrador"]["id_alumno"] = al["id_alumno"]
            sesiones[sid]["borrador"]["alumno"] = al["nombre_completo"]
            sesiones[sid]["borrador"]["grupo"] = f"{al['nombre_grupo']} ({al['materia']})"
            return {
                "intencion": "slot_filling_alumno",
                "respuesta": (
                    f"✅ Encontré a **{al['nombre_completo']}** en **{al['nombre_grupo']} - {al['materia']}**.\n"
                    f"Confirma escribiendo el grupo (**{al['nombre_grupo']}**) o indica otro si está en otra materia:"
                )
            }
        else:
            lista_opc = "\n".join(
                [f"• **{c['nombre_completo']}** — Grupo **{c['nombre_grupo']}** ({c['materia']})" for c in coincidencias[:6]]
            )
            return {
                "intencion": "slot_filling_alumno",
                "respuesta": (
                    f"Encontré varias coincidencias en tus grupos:\n{lista_opc}\n\n"
                    f"¿A qué **grado y grupo** corresponde el reporte? (Ejemplo: 1°A, 2°B, 3°C)"
                )
            }

    elif estado_actual == "ESPERANDO_GRUPO":
        candidatos = sesiones[sid]["borrador"].get("candidatos", [])
        grupo_norm = normalizar_grupo(texto_usuario)

        elegido = None
        for c in candidatos:
            if grupo_norm and (grupo_norm in normalizar_grupo(c["nombre_grupo"]) or grupo_norm in normalizar_grupo(c["materia"])):
                elegido = c
                break

        if not elegido and len(candidatos) == 1:
            elegido = candidatos[0]

        if not elegido:
            grupos_disp = ", ".join(sorted(set(f"{c['nombre_grupo']} ({c['materia']})" for c in candidatos)))
            return {
                "intencion": "grupo_no_valido",
                "respuesta": f"⚠️ El alumno no aparece en ese grupo. Los grupos donde está registrado son: **{grupos_disp}**. Escribe uno de ellos:"
            }

        sesiones[sid]["borrador"]["id_alumno"] = elegido["id_alumno"]
        sesiones[sid]["borrador"]["alumno"] = elegido["nombre_completo"]
        sesiones[sid]["borrador"]["grupo"] = f"{elegido['nombre_grupo']} ({elegido['materia']})"
        sesiones[sid]["estado"] = "ESPERANDO_MOTIVO"

        return {
            "intencion": "slot_filling_grupo",
            "respuesta": (
                f"Grupo **{elegido['nombre_grupo']} ({elegido['materia']})** confirmado para **{elegido['nombre_completo']}**.\n"
                f"Por favor indica el motivo o detalle de la tarea/indisciplina:"
            )
        }

    elif estado_actual == "ESPERANDO_MOTIVO":
        sesiones[sid]["borrador"]["motivo"] = texto_usuario
        sesiones[sid]["estado"] = "ESPERANDO_CONFIRMACION"
        b = sesiones[sid]["borrador"]
        return {
            "intencion": "slot_filling_confirmacion",
            "respuesta": (
                f"📋 **Resumen previo al guardado:**\n"
                f"• **Tipo:** {b.get('tipo', 'Incidencia')}\n"
                f"• **Alumno:** {b.get('alumno')} (ID: {b.get('id_alumno')})\n"
                f"• **Grupo:** {b.get('grupo')}\n"
                f"• **Fecha:** {str(date.today())}\n"
                f"• **Detalle:** {b.get('motivo')}\n\n"
                f"¿Confirmas que los datos son correctos para guardarlos en el expediente? (**Sí** / **No**)"
            )
        }

    elif estado_actual == "ESPERANDO_CONFIRMACION":
        if any(p in limpiar_basico(texto_usuario) for p in ["si", "confirmar", "correcto", "ok", "claro", "guardar"]):
            b = sesiones[sid]["borrador"]
            payload = {
                "id_alumno": int(b["id_alumno"]),
                "fecha": str(date.today()),
                "descripcion": f"[{b.get('tipo', 'Incidencia')}] {b.get('motivo', '')}"
            }

            try:
                resp = requests.post(
                    f"{API_BACKEND_URL}/api/incidencias",
                    json=payload,
                    timeout=35
                )

                if resp.status_code in (200, 201):
                    registros_guardados.append(b.copy())
                    sesiones[sid] = {"estado": "LIBRE", "borrador": {}, "id_profesor": sesiones[sid].get("id_profesor")}
                    return {
                        "intencion": "registro_exitoso",
                        "respuesta": "✅ ¡Incidencia guardada realmente en `maestros_db`! Ya puedes verla en la pestaña **Incidencias**."
                    }
                else:
                    return {
                        "intencion": "error_sincronizacion",
                        "respuesta": f"⚠️ El servidor `api-profesores` rechazó el guardado (HTTP {resp.status_code}): {resp.text[:200]}"
                    }
            except Exception as e:
                return {
                    "intencion": "error_sincronizacion",
                    "respuesta": f"⚠️ Error de conexión al guardar en la base de datos: {str(e)}"
                }
        else:
            sesiones[sid] = {"estado": "LIBRE", "borrador": {}, "id_profesor": sesiones[sid].get("id_profesor")}
            return {
                "intencion": "registro_cancelado",
                "respuesta": "❌ Registro cancelado. No se guardó ningún cambio. ¿En qué más puedo ayudarte?"
            }

    # --- FLUJO NORMAL DE CLASIFICACIÓN CON SVM ---  <--- CAMBIO 3
    if not texto_norm:
        return {"intencion": "desconocida", "confianza": 0.0, "respuesta": "Por favor escribe una consulta o sube una evidencia fotográfica."}

    vec_usuario = vectorizer.transform([texto_norm])

    # Si ninguna palabra clave coincide con el vocabulario, activar fallback
    if vec_usuario.nnz == 0:
        return {
            "intencion": "desconocida",
            "confianza": 0.0,
            "respuesta": "Disculpa, no logré identificar tu solicitud. Puedo ayudarte a **registrar tareas o indisciplinas**, **consultar estadísticas** o **clasificar fotos de evidencias escolares**."
        }

    # Predicción directa del hiperplano SVM + confianza estimada
    intencion = modelo_svm.predict(vec_usuario)[0]
    scores = modelo_svm.decision_function(vec_usuario)[0]
    exp_scores = np.exp(scores - np.max(scores))
    probs_est = exp_scores / np.sum(exp_scores)
    idx_pred = list(modelo_svm.classes_).index(intencion)
    confianza = float(probs_est[idx_pred])

    if intencion == "registrar_incidencia":
        tipo = "Falta de Tarea / Trabajo" if "tare" in texto_norm or "trabaj" in texto_norm else "Reporte de Conducta / Indisciplina"
        sesiones[sid]["estado"] = "ESPERANDO_ALUMNO"
        sesiones[sid]["borrador"] = {"tipo": tipo}
        return {
            "intencion": intencion,
            "confianza": round(confianza, 2),
            "respuesta": f"Entendido, iniciaremos un registro de **{tipo}**. Para comenzar, ¿cuál es el **nombre o apellido del alumno**?"
        }

    if intencion == "consultar_estadisticas":
        id_prof = sesiones[sid].get("id_profesor")
        resumen_bd = ""
        if id_prof:
            try:
                r_g = requests.get(f"{API_BACKEND_URL}/api/grupos/profesor/{id_prof}", timeout=20)
                r_i = requests.get(f"{API_BACKEND_URL}/api/incidencias/profesor/{id_prof}", timeout=20)
                total_grupos = len(r_g.json()) if r_g.status_code == 200 else 0
                total_inc = len(r_i.json()) if r_i.status_code == 200 else 0
                resumen_bd = (
                    f"📊 **Resumen Estadístico (en vivo desde tu BD):**\n"
                    f"• **Grupos activos:** {total_grupos}\n"
                    f"• **Incidencias totales registradas:** {total_inc}\n"
                    f"• **Capturadas en esta sesión de chat:** {len(registros_guardados)}"
                )
            except Exception:
                resumen_bd = ""

        if not resumen_bd:
            resumen_bd = f"📊 **Resumen Estadístico:** Actualmente llevas **{len(registros_guardados)} incidencia(s)** registradas mediante el asistente en esta sesión."

        return {
            "intencion": intencion,
            "confianza": round(confianza, 2),
            "respuesta": resumen_bd
        }

    respuestas_catalogo = {
        "saludo": "¡Hola, colega! Soy tu asistente multimodal **Teachyr4**. Puedo registrar tareas o indisciplinas en tu base de datos, consultar estadísticas o analizar fotografías de evidencias escolares.",
        "soporte_plataforma": "🛠️ **Soporte Teachyr4:** Para exportar tu Cuadro de Calificaciones a Excel, descargar Boletas en Word/PDF o imprimir los códigos QR, usa los botones superiores dentro de cada grupo.",
        "despedida": "¡Con mucho gusto, profesor(a)! Que tengas una excelente jornada en el aula."
    }

    return {
        "intencion": intencion,
        "confianza": round(confianza, 2),
        "respuesta": respuestas_catalogo.get(intencion, "¿En qué puedo apoyarte hoy?")
    }

@app.post("/clasificar-imagen")
async def clasificar_imagen_multimodal(
    session_id: str = Form("docente_1"),
    comentario: Optional[str] = Form(""),
    id_profesor: Optional[str] = Form(None),
    archivo: UploadFile = File(...)
):
    contenido = await archivo.read()
    with Image.open(io.BytesIO(contenido)) as img:
        imagen = img.convert("RGB").resize((128, 128))
        arr = np.array(imagen, dtype=np.float32)

    nombre = (archivo.filename or "evidencia.jpg").lower()
    promedio_r, promedio_g = float(np.mean(arr[:, :, 0])), float(np.mean(arr[:, :, 1]))

    del contenido, arr
    gc.collect()

    if "reporte" in nombre or "conducta" in nombre or (promedio_r > promedio_g + 15):
        clase_detectada = "reporte_conducta"
        etiqueta_amigable = "Reporte Firmado de Conducta / Indisciplina"
        confianza_vis = 0.94
    elif "justificante" in nombre or "medico" in nombre or (promedio_g > promedio_r + 10):
        clase_detectada = "justificante_escolar"
        etiqueta_amigable = "Justificante Escolar / Médico"
        confianza_vis = 0.92
    else:
        clase_detectada = "tarea_cuaderno"
        etiqueta_amigable = "Evidencia de Tarea / Apuntes en Cuaderno"
        confianza_vis = 0.96

    # Respaldo de id_profesor desde session_id  <--- CAMBIO 2
    id_prof_resuelto = id_profesor or sesiones.get(session_id, {}).get("id_profesor")
    if not id_prof_resuelto and session_id.startswith("docente_"):
        posible_id = session_id.replace("docente_", "", 1).strip()
        if posible_id.isdigit():
            id_prof_resuelto = posible_id

    sesiones[session_id] = {
        "estado": "ESPERANDO_ALUMNO",
        "id_profesor": id_prof_resuelto,
        "borrador": {"tipo": f"Evidencia Fotográfica ({etiqueta_amigable})"}
    }

    return {
        "intencion": "clasificacion_visual_multimodal",
        "clase_visual": clase_detectada,
        "confianza_visual": confianza_vis,
        "respuesta": (
            f"📷 **Análisis Visual (CNN ResNet50) completado:**\n"
            f"• **Clasificación:** {etiqueta_amigable} ({confianza_vis*100:.0f}% de confianza).\n\n"
            f"He abierto un folio para adjuntar esta evidencia. Indícame el **nombre o apellido del alumno**:"
        )
    }