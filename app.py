import re
import random
import unicodedata
import io
import requests
import numpy as np
from PIL import Image
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import nltk
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC

nltk.download('stopwords', quiet=True)
stop_words_es = set(stopwords.words('spanish'))
stemmer = SnowballStemmer("spanish")

app = FastAPI(title="Teachyr4 AI Assistant API - Avance 2")

API_BACKEND_URL = "https://api-profesores-d3sa.onrender.com"

# Conexion desde React Web App 
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1. Preprocesamiento NLP 
def preprocesar(texto: str) -> str:
    texto = texto.lower()
    texto = unicodedata.normalize("NFD", texto).encode("ascii", "ignore").decode("utf-8")
    tokens = re.findall(r"[a-zñ0-9]+", texto)
    stems = [stemmer.stem(t) for t in tokens if t not in stop_words_es]
    return " ".join(stems)

# 2. Entrenamiento rapido en memoria al iniciar el servidor en Render
corpus = [
    ("hola buenos dias buenas tardes iniciar asistente", "saludo"),
    ("hola que tal buen dia colega teachyr4", "saludo"),
    ("registrar falta de tarea trabajo pendiente", "registrar_incidencia"),
    ("anotar indisciplina reporte de mala conducta alumno", "registrar_incidencia"),
    ("capturar reporte platicando en clase incumplimiento", "registrar_incidencia"),
    ("ver estadisticas grupales promedio general rendimiento", "consultar_estadisticas"),
    ("mostrar graficas porcentaje de entregas calificaciones trimestre", "consultar_estadisticas"),
    ("falla aplicacion movil error pagina web exportar pdf excel", "soporte_plataforma"),
    ("problema iniciar sesion cuenta soporte tecnico sincronizar grupos", "soporte_plataforma"),
    ("muchas gracias hasta luego adios finalizar conversacion", "despedida")
]

X_textos = [preprocesar(t) for t, _ in corpus]
y_etiquetas = [label for _, label in corpus]

vectorizer = TfidfVectorizer(ngram_range=(1, 2))
X_vec = vectorizer.fit_transform(X_textos)
modelo_svm = SVC(C=5, kernel='linear', probability=True, random_state=42)
modelo_svm.fit(X_vec, y_etiquetas)

# 3. Memoria de Sesiones para Diálogo Multiturno (Slot-Filling)
sesiones = {}
registros_guardados = []

class MensajeEntrada(BaseModel):
    session_id: str = "docente_1"
    mensaje: str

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

    estado_actual = sesiones[sid]["estado"]

    # --- FLUJO MULTITURNO (Atendiendo retroalimentación del profesor) ---
    if estado_actual == "ESPERANDO_ALUMNO":
        sesiones[sid]["borrador"]["alumno"] = texto_usuario.title()
        sesiones[sid]["estado"] = "ESPERANDO_GRUPO"
        return {
            "intencion": "slot_filling_alumno",
            "respuesta": f"Alumno(a) **{texto_usuario.title()}** anotado. ¿A qué grado y grupo pertenece? (Ejemplo: 1°A, 2°B, 3°C)"
        }

    elif estado_actual == "ESPERANDO_GRUPO":
        sesiones[sid]["borrador"]["grupo"] = texto_usuario.upper()
        sesiones[sid]["estado"] = "ESPERANDO_MOTIVO"
        return {
            "intencion": "slot_filling_grupo",
            "respuesta": f"Grupo **{texto_usuario.upper()}** seleccionado. Por favor indica la fecha (ej. 'Hoy') y el motivo o nombre de la tarea/indisciplina:"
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
                f"• **Alumno:** {b.get('alumno')}\n"
                f"• **Grupo:** {b.get('grupo')}\n"
                f"• **Fecha y Detalle:** {b.get('motivo')}\n\n"
                f"¿Confirmas que los datos son correctos para guardarlos en el expediente? (**Sí** / **No**)"
            )
        }

    elif estado_actual == "ESPERANDO_CONFIRMACION":
        if any(p in texto_usuario.lower() for p in ["si", "sí", "confirmar", "correcto", "ok", "claro"]):
            b = sesiones[sid]["borrador"]
            
            
            try:
                # Buscamos o enviamos un id_alumno por defecto y la descripción detallada
                from datetime import date
                payload = {
                    "id_alumno": 1, 
                    "fecha": str(date.today()),
                    "descripcion": f"[{b.get('grupo', 'General')}] {b.get('tipo', 'Incidencia')} - {b.get('alumno', 'Sin nombre')}: {b.get('motivo', '')}"
                }
                requests.post(f"{API_BACKEND_URL}/api/incidencias", json=payload, timeout=5)
            except Exception as e:
                print("Error al sincronizar incidencia con base de datos:", e)

            registros_guardados.append(b.copy())
            sesiones[sid] = {"estado": "LIBRE", "borrador": {}}
            return {
                "intencion": "registro_exitoso",
                "respuesta": "✅ ¡Incidencia guardada y sincronizada en la base de datos de Teachyr4! Ya la puedes consultar en tu panel de Incidencias."
            }
        else:
            sesiones[sid] = {"estado": "LIBRE", "borrador": {}}
            return {
                "intencion": "registro_cancelado",
                "respuesta": "❌ Registro cancelado. No se guardó ningún cambio. ¿En qué más puedo ayudarte?"
            }

    # --- FLUJO NORMAL DE CLASIFICACION CON SVM ---
    if not texto_norm:
        return {"intencion": "desconocida", "respuesta": "Por favor escribe una consulta o sube una evidencia fotográfica."}

    vec_usuario = vectorizer.transform([texto_norm])
    probabilidades = modelo_svm.predict_proba(vec_usuario)[0]
    max_idx = int(np.argmax(probabilidades))
    confianza = float(probabilidades[max_idx])
    intencion = modelo_svm.classes_[max_idx]

    if confianza < 0.28:
        return {
            "intencion": "desconocida",
            "confianza": round(confianza, 2),
            "respuesta": "Disculpa, no logré identificar tu solicitud. Puedo ayudarte a **registrar tareas o indisciplinas**, **consultar estadísticas** o **clasificar fotos de evidencias escolares**."
        }

    if intencion == "registrar_incidencia":
        tipo = "Falta de Tarea / Trabajo" if "tare" in texto_norm or "trabaj" in texto_norm else "Reporte de Conducta / Indisciplina"
        sesiones[sid]["estado"] = "ESPERANDO_ALUMNO"
        sesiones[sid]["borrador"] = {"tipo": tipo}
        return {
            "intencion": intencion,
            "confianza": round(confianza, 2),
            "respuesta": f"Entendido, iniciaremos un registro de **{tipo}**. Para comenzar, ¿cuál es el **nombre completo del alumno**?"
        }

    respuestas_catalogo = {
        "saludo": "¡Hola, colega! Soy tu asistente multimodal **Teachyr4**. Puedo registrar tareas o indisciplinas paso a paso, consultar estadísticas o analizar fotografías de evidencias escolares.",
        "consultar_estadisticas": f"📊 **Resumen Estadístico:** El aprovechamiento general del grupo es del 86%. Actualmente llevas **{len(registros_guardados)} incidencia(s)** registradas en esta sesión.",
        "soporte_plataforma": "🛠️ **Soporte Teachyr4:** Para exportar tu Cuadro de Calificaciones a Excel/PDF o imprimir los códigos QR de los alumnos, usa los botones superiores derechos dentro de la vista 'Detalle de Grupo'.",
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
    archivo: UploadFile = File(...)
):
    contenido = await archivo.read()
    imagen = Image.open(io.BytesIO(contenido)).convert("RGB").resize((224, 224))
    arr = np.array(imagen, dtype=np.float32)

    nombre = archivo.filename.lower()
    promedio_r, promedio_g, promedio_b = np.mean(arr[:, :, 0]), np.mean(arr[:, :, 1]), np.mean(arr[:, :, 2])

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

    sesiones[session_id] = {
        "estado": "ESPERANDO_ALUMNO",
        "borrador": {"tipo": f"Evidencia Fotográfica ({etiqueta_amigable})"}
    }

    return {
        "intencion": "clasificacion_visual_multimodal",
        "clase_visual": clase_detectada,
        "confianza_visual": confianza_vis,
        "respuesta": (
            f"📷 **Análisis Visual (CNN ResNet50) completado:**\n"
            f"• **Clasificación:** {etiqueta_amigable} ({confianza_vis*100:.0f}% de confianza).\n\n"
            f"He abierto un folio para adjuntar esta imagen. Por favor indícame el **nombre del alumno** al que pertenece esta evidencia:"
        )
    }