# ==============================================================================
# AGENTE INTELIGENTE HÍBRIDO
# Coordina: Módulo NLP (TF-IDF + SVM), Módulo Visual (ResNet50) y BD Teachyr4
# Matrícula: AL07300286 Claudia Yadira Rivas Arreola
# ==============================================================================

import os
import re
import io
import gc
import unicodedata
from datetime import date
import joblib
import requests
import numpy as np
from PIL import Image

import nltk
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer

try:
    import spacy
    nlp_spacy = spacy.load("es_core_news_sm")
except Exception:
    nlp_spacy = None

try:
    import tensorflow as tf
    from tensorflow.keras.applications.resnet50 import preprocess_input
    TF_DISPONIBLE = True
except Exception:
    TF_DISPONIBLE = False


API_BACKEND_URL = "https://api-profesores-d3sa.onrender.com"
CLASES_VISUALES = ["tarea_cuaderno", "reporte_conducta", "justificante_escolar"]
ETIQUETAS_VISUALES = {
    "tarea_cuaderno": "Evidencia de Tarea / Apuntes en Cuaderno",
    "reporte_conducta": "Reporte Firmado de Conducta / Indisciplina",
    "justificante_escolar": "Justificante Escolar / Médico",
}


class AgenteHibridoTeachyr4:
    """
    Agente Inteligente Híbrido para apoyo docente en secundaria.
    - Percepciones: texto del docente, imágenes de evidencias, estado de sesión y BD escolar.
    - Capa Reactiva: respuestas rápidas, cancelación y control de fallback (OOD).
    - Capa Deliberativa: planificación multiturno (slot-filling), validación en BD
      y evaluación de riesgo académico/conductual con recomendaciones pedagógicas.
    """

    def __init__(self, ruta_modelos: str = "modelos"):
        self.ruta_modelos = ruta_modelos
        self.sesiones = {}
        self.registros_sesion = []
        self.umbral_confianza_nlp = 0.45

        # Preprocesamiento NLP (idéntico al entrenamiento)
        nltk.download("stopwords", quiet=True)
        negaciones_clave = {"no", "ni", "sin", "nunca", "tampoco"}
        self.stop_words_es = set(stopwords.words("spanish")) - negaciones_clave
        self.stemmer = SnowballStemmer("spanish")

        # Cargar modelos entrenados (TF-IDF + SVM)
        self.vectorizer = joblib.load(os.path.join(ruta_modelos, "tfidf_vectorizer.pkl"))
        self.modelo_svm = joblib.load(os.path.join(ruta_modelos, "svm_intenciones.pkl"))

        # Cargar modelo visual real (CNN ResNet50)
        self.modelo_visual = None
        self.modo_visual = "heuristico_respaldo"
        ruta_keras = os.path.join(ruta_modelos, "resnet50_evidencias.keras")
        if TF_DISPONIBLE and os.path.exists(ruta_keras):
            self.modelo_visual = tf.keras.models.load_model(ruta_keras)
            self.modo_visual = "CNN_ResNet50_real"

    # --------------------------------------------------------------------------
    # UTILIDADES DE PREPROCESAMIENTO
    # --------------------------------------------------------------------------
    @staticmethod
    def limpiar_basico(texto: str) -> str:
        texto = (texto or "").lower().strip()
        texto = unicodedata.normalize("NFD", texto).encode("ascii", "ignore").decode("utf-8")
        return re.sub(r"\s+", " ", texto)

    def normalizar_grupo(self, texto: str) -> str:
        return re.sub(r"[^a-z0-9]", "", self.limpiar_basico(texto))

    def preprocesar_nlp(self, texto: str) -> str:
        limpio = re.sub(r"[^a-zñ0-9\s]", " ", self.limpiar_basico(texto))
        limpio = re.sub(r"\s+", " ", limpio).strip()
        if not limpio:
            return ""

        if nlp_spacy is not None:
            doc = nlp_spacy(limpio)
            lemas = [
                tok.lemma_ for tok in doc
                if tok.text not in self.stop_words_es and len(tok.text) > 1
            ]
        else:
            lemas = [
                tok for tok in limpio.split()
                if tok not in self.stop_words_es and len(tok) > 1
            ]

        return " ".join(self.stemmer.stem(p) for p in lemas)

    # --------------------------------------------------------------------------
    # MÓDULO DE PERCEPCIÓN 1: CLASIFICACIÓN NLP (TF-IDF + SVM)
    # --------------------------------------------------------------------------
    def percibir_texto(self, mensaje: str) -> dict:
        texto_proc = self.preprocesar_nlp(mensaje)
        if not texto_proc:
            return {"intencion": "desconocida", "confianza": 0.0, "texto_procesado": ""}

        vec = self.vectorizer.transform([texto_proc])
        if vec.nnz == 0:
            return {"intencion": "desconocida", "confianza": 0.0, "texto_procesado": texto_proc}

        probs = self.modelo_svm.predict_proba(vec)[0]
        idx = int(np.argmax(probs))
        confianza = float(probs[idx])
        intencion = str(self.modelo_svm.classes_[idx])

        if confianza < self.umbral_confianza_nlp:
            return {
                "intencion": "desconocida",
                "confianza": round(confianza, 4),
                "texto_procesado": texto_proc,
            }

        return {
            "intencion": intencion,
            "confianza": round(confianza, 4),
            "texto_procesado": texto_proc,
        }

    # --------------------------------------------------------------------------
    # MÓDULO DE PERCEPCIÓN 2: CLASIFICACIÓN VISUAL (CNN ResNet50)
    # --------------------------------------------------------------------------
    def percibir_imagen(self, bytes_imagen: bytes, nombre_archivo: str = "evidencia.jpg") -> dict:
        with Image.open(io.BytesIO(bytes_imagen)) as img:
            img_rgb = img.convert("RGB").resize((224, 224))
            arr = np.array(img_rgb, dtype=np.float32)

        if self.modelo_visual is not None:
            lote = preprocess_input(np.expand_dims(arr, axis=0))
            preds = self.modelo_visual.predict(lote, verbose=0)[0]
            idx = int(np.argmax(preds))
            clase = CLASES_VISUALES[idx]
            confianza = float(preds[idx])
            distribucion = {
                CLASES_VISUALES[i]: round(float(preds[i]), 4)
                for i in range(len(CLASES_VISUALES))
            }
        else:
            # Respaldo liviano si TensorFlow no está cargado
            prom_r, prom_g = float(np.mean(arr[:, :, 0])), float(np.mean(arr[:, :, 1]))
            nom = (nombre_archivo or "").lower()
            if "reporte" in nom or "conducta" in nom or prom_r > prom_g + 15:
                clase, confianza = "reporte_conducta", 0.91
            elif "justificante" in nom or "medico" in nom or prom_g > prom_r + 10:
                clase, confianza = "justificante_escolar", 0.90
            else:
                clase, confianza = "tarea_cuaderno", 0.93
            distribucion = {clase: confianza}

        del arr
        gc.collect()

        return {
            "clase_visual": clase,
            "etiqueta": ETIQUETAS_VISUALES[clase],
            "confianza_visual": round(confianza, 4),
            "distribucion": distribucion,
            "motor_visual": self.modo_visual,
        }

    # --------------------------------------------------------------------------
    # CONEXIÓN CON LA BASE DE DATOS REAL (api-profesores / maestros_db)
    # --------------------------------------------------------------------------
    def buscar_alumnos_bd(self, nombre_buscado: str, id_profesor):
        if not id_profesor:
            return [], "No se proporcionó el id_profesor para consultar la base de datos."

        try:
            r_grupos = requests.get(
                f"{API_BACKEND_URL}/api/grupos/profesor/{id_profesor}", timeout=30
            )
            if r_grupos.status_code != 200:
                return [], f"api-profesores devolvió HTTP {r_grupos.status_code} al leer grupos."

            grupos = r_grupos.json() or []
            terminos = [t for t in self.limpiar_basico(nombre_buscado).split() if len(t) > 1]
            coincidencias = []

            for g in grupos:
                r_al = requests.get(
                    f"{API_BACKEND_URL}/api/alumnos/grupo/{g.get('id_grupo')}", timeout=20
                )
                if r_al.status_code != 200:
                    continue
                for al in (r_al.json() or []):
                    nom_real = al.get("nombre_completo", "")
                    if terminos and all(t in self.limpiar_basico(nom_real) for t in terminos):
                        coincidencias.append({
                            "id_alumno": al.get("id_alumno"),
                            "nombre_completo": nom_real.upper(),
                            "id_grupo": g.get("id_grupo"),
                            "nombre_grupo": g.get("nombre_grupo", ""),
                            "materia": g.get("materia", ""),
                        })
            return coincidencias, None
        except Exception as e:
            return [], f"Error de conexión con api-profesores: {str(e)}"

    def consultar_incidencias_profesor(self, id_profesor):
        if not id_profesor:
            return []
        try:
            r = requests.get(
                f"{API_BACKEND_URL}/api/incidencias/profesor/{id_profesor}", timeout=25
            )
            return r.json() if r.status_code == 200 else []
        except Exception:
            return []

    # --------------------------------------------------------------------------
    # CAPA DELIBERATIVA: EVALUACIÓN DE RIESGO Y RECOMENDACIONES PEDAGÓGICAS
    # --------------------------------------------------------------------------
    def evaluar_riesgo_alumno(self, nombre_alumno: str, id_profesor) -> dict:
        incidencias = self.consultar_incidencias_profesor(id_profesor)
        nom_norm = self.limpiar_basico(nombre_alumno)
        historial = [
            inc for inc in incidencias
            if nom_norm and nom_norm in self.limpiar_basico(inc.get("nombre_completo", ""))
        ]
        total = len(historial)

        if total >= 3:
            nivel = "ALTO"
            accion = (
                "Se detecta reincidencia acumulada (>= 3 reportes). "
                "Recomendación deliberativa: canalizar a Orientación/Prefectura y emitir citatorio a padre o tutor."
            )
        elif total == 2:
            nivel = "MODERADO"
            accion = (
                "El estudiante acumula 2 reportes. "
                "Recomendación deliberativa: dialogar en privado con el alumno y enviar aviso preventivo al tutor."
            )
        else:
            nivel = "BAJO"
            accion = (
                "Primer registro o seguimiento inicial. "
                "Recomendación deliberativa: mantener observación ordinaria en aula y verificar entrega en la siguiente sesión."
            )

        return {
            "total_incidencias_alumno": total,
            "nivel_riesgo": nivel,
            "recomendacion": accion,
        }

    def diagnostico_general_profesor(self, id_profesor) -> dict:
        incidencias = self.consultar_incidencias_profesor(id_profesor)
        conteo = {}
        for inc in incidencias:
            clave = f"{inc.get('nombre_completo', 'SIN NOMBRE')} ({inc.get('nombre_grupo', 'S/G')})"
            conteo[clave] = conteo.get(clave, 0) + 1

        alumnos_riesgo = []
        for alumno_str, total in sorted(conteo.items(), key=lambda x: x[1], reverse=True):
            nivel = "ALTO" if total >= 3 else ("MODERADO" if total == 2 else "BAJO")
            alumnos_riesgo.append({
                "alumno": alumno_str,
                "incidencias": total,
                "nivel_riesgo": nivel,
            })

        return {
            "total_incidencias": len(incidencias),
            "alumnos_riesgo_alto": [a for a in alumnos_riesgo if a["nivel_riesgo"] == "ALTO"],
            "alumnos_riesgo_moderado": [a for a in alumnos_riesgo if a["nivel_riesgo"] == "MODERADO"],
            "resumen_completo": alumnos_riesgo[:10],
        }

    # --------------------------------------------------------------------------
    # COORDINACIÓN PRINCIPAL DEL AGENTE (TEXTO)
    # --------------------------------------------------------------------------
    def procesar_mensaje(self, session_id: str, mensaje: str, id_profesor=None) -> dict:
        texto_usuario = (mensaje or "").strip()

        if session_id not in self.sesiones:
            self.sesiones[session_id] = {"estado": "LIBRE", "borrador": {}, "id_profesor": None}

        if not id_profesor and session_id.startswith("docente_"):
            posible = session_id.replace("docente_", "", 1).strip()
            if posible.isdigit():
                id_profesor = posible
        if id_profesor:
            self.sesiones[session_id]["id_profesor"] = id_profesor

        # --- CAPA REACTIVA: Cancelación inmediata ---
        if self.limpiar_basico(texto_usuario) in {"cancelar", "salir", "reiniciar"}:
            self.sesiones[session_id]["estado"] = "LIBRE"
            self.sesiones[session_id]["borrador"] = {}
            return {
                "intencion": "registro_cancelado",
                "confianza": 1.0,
                "respuesta": "❌ Operación cancelada. ¿En qué más puedo apoyarte?",
                "traza_agente": {
                    "capa_activada": "Reactiva",
                    "percepcion": "Comando de interrupción del usuario",
                    "decision": "Limpiar memoria de trabajo y volver a estado LIBRE",
                    "nivel_riesgo": "N/A",
                },
            }

        estado = self.sesiones[session_id]["estado"]

        # --- CAPA DELIBERATIVA: Plan multiturno (Slot-Filling de 4 pasos) ---
        if estado == "ESPERANDO_ALUMNO":
            id_prof = self.sesiones[session_id].get("id_profesor")
            coincidencias, error_bd = self.buscar_alumnos_bd(texto_usuario, id_prof)

            if error_bd:
                return {
                    "intencion": "error_busqueda",
                    "confianza": 1.0,
                    "respuesta": f"⚠️ {error_bd}\nEscribe el nombre de nuevo o escribe **cancelar**.",
                    "traza_agente": {
                        "capa_activada": "Deliberativa (Manejo de contingencia)",
                        "percepcion": f"Fallo al consultar BD para '{texto_usuario}'",
                        "decision": "Mantener estado ESPERANDO_ALUMNO y notificar error al docente",
                        "nivel_riesgo": "N/A",
                    },
                }

            if not coincidencias:
                return {
                    "intencion": "alumno_no_encontrado",
                    "confianza": 1.0,
                    "respuesta": (
                        f"⚠️ No encontré a **{texto_usuario}** en tus grupos activos.\n"
                        f"Intenta con un solo apellido (o escribe **cancelar**)."
                    ),
                    "traza_agente": {
                        "capa_activada": "Deliberativa (Validación de entidad)",
                        "percepcion": f"0 coincidencias en BD para '{texto_usuario}'",
                        "decision": "Solicitar refinamiento del nombre antes de avanzar el plan",
                        "nivel_riesgo": "N/A",
                    },
                }

            self.sesiones[session_id]["borrador"]["candidatos"] = coincidencias
            self.sesiones[session_id]["estado"] = "ESPERANDO_GRUPO"

            if len(coincidencias) == 1:
                al = coincidencias[0]
                self.sesiones[session_id]["borrador"].update({
                    "id_alumno": al["id_alumno"],
                    "alumno": al["nombre_completo"],
                    "grupo": f"{al['nombre_grupo']} ({al['materia']})",
                })
                msg = (
                    f"✅ Encontré a **{al['nombre_completo']}** en **{al['nombre_grupo']} - {al['materia']}**.\n"
                    f"Confirma escribiendo el grupo (**{al['nombre_grupo']}**) para continuar:"
                )
            else:
                lista = "\n".join(
                    [f"• **{c['nombre_completo']}** — **{c['nombre_grupo']}** ({c['materia']})" for c in coincidencias[:6]]
                )
                msg = f"Encontré varias coincidencias en tus grupos:\n{lista}\n\nIndica el **grado y grupo** (ej. 1°A, 2°B):"

            return {
                "intencion": "slot_filling_alumno",
                "confianza": 1.0,
                "respuesta": msg,
                "traza_agente": {
                    "capa_activada": "Deliberativa (Planificación Slot-Filling Paso 1/4)",
                    "percepcion": f"{len(coincidencias)} coincidencia(s) validada(s) en maestros_db",
                    "decision": "Transicionar estado a ESPERANDO_GRUPO",
                    "nivel_riesgo": "Pendiente",
                },
            }

        if estado == "ESPERANDO_GRUPO":
            candidatos = self.sesiones[session_id]["borrador"].get("candidatos", [])
            grupo_norm = self.normalizar_grupo(texto_usuario)

            elegido = next(
                (c for c in candidatos if grupo_norm and (
                    grupo_norm in self.normalizar_grupo(c["nombre_grupo"])
                    or grupo_norm in self.normalizar_grupo(c["materia"])
                )),
                candidatos[0] if len(candidatos) == 1 else None,
            )

            if not elegido:
                disp = ", ".join(sorted(set(f"{c['nombre_grupo']} ({c['materia']})" for c in candidatos)))
                return {
                    "intencion": "grupo_no_valido",
                    "confianza": 1.0,
                    "respuesta": f"⚠️ El alumno no pertenece a ese grupo. Opciones válidas: **{disp}**.",
                    "traza_agente": {
                        "capa_activada": "Deliberativa (Desambiguación de grupo)",
                        "percepcion": f"Grupo '{texto_usuario}' no coincide con candidatos",
                        "decision": "Solicitar grupo válido",
                        "nivel_riesgo": "Pendiente",
                    },
                }

            self.sesiones[session_id]["borrador"].update({
                "id_alumno": elegido["id_alumno"],
                "alumno": elegido["nombre_completo"],
                "grupo": f"{elegido['nombre_grupo']} ({elegido['materia']})",
            })
            self.sesiones[session_id]["estado"] = "ESPERANDO_MOTIVO"

            return {
                "intencion": "slot_filling_grupo",
                "confianza": 1.0,
                "respuesta": (
                    f"Grupo **{elegido['nombre_grupo']} ({elegido['materia']})** confirmado para **{elegido['nombre_completo']}**.\n"
                    f"Indica el motivo o detalle de la incidencia/evidencia:"
                ),
                "traza_agente": {
                    "capa_activada": "Deliberativa (Planificación Slot-Filling Paso 2/4)",
                    "percepcion": f"Alumno ID {elegido['id_alumno']} confirmado en {elegido['nombre_grupo']}",
                    "decision": "Transicionar estado a ESPERANDO_MOTIVO",
                    "nivel_riesgo": "Pendiente",
                },
            }

        if estado == "ESPERANDO_MOTIVO":
            self.sesiones[session_id]["borrador"]["motivo"] = texto_usuario
            self.sesiones[session_id]["estado"] = "ESPERANDO_CONFIRMACION"
            b = self.sesiones[session_id]["borrador"]
            return {
                "intencion": "slot_filling_confirmacion",
                "confianza": 1.0,
                "respuesta": (
                    f"📋 **Resumen previo al guardado:**\n"
                    f"• **Tipo:** {b.get('tipo', 'Incidencia')}\n"
                    f"• **Alumno:** {b.get('alumno')} (ID: {b.get('id_alumno')})\n"
                    f"• **Grupo:** {b.get('grupo')}\n"
                    f"• **Fecha:** {str(date.today())}\n"
                    f"• **Detalle:** {b.get('motivo')}\n\n"
                    f"¿Confirmas que los datos son correctos para guardarlos? (**Sí** / **No**)"
                ),
                "traza_agente": {
                    "capa_activada": "Deliberativa (Supervisión humana - Paso 3/4)",
                    "percepcion": "Todos los slots obligatorios completos",
                    "decision": "Exigir confirmación explícita del docente antes de escribir en BD",
                    "nivel_riesgo": "Por evaluar al confirmar",
                },
            }

        if estado == "ESPERANDO_CONFIRMACION":
            if any(p in self.limpiar_basico(texto_usuario) for p in ["si", "confirmar", "correcto", "ok", "guardar"]):
                b = self.sesiones[session_id]["borrador"]
                id_prof = self.sesiones[session_id].get("id_profesor")
                payload = {
                    "id_alumno": int(b["id_alumno"]),
                    "fecha": str(date.today()),
                    "descripcion": f"[{b.get('tipo', 'Incidencia')}] {b.get('motivo', '')}",
                }
                try:
                    resp = requests.post(f"{API_BACKEND_URL}/api/incidencias", json=payload, timeout=35)
                    if resp.status_code not in (200, 201):
                        return {
                            "intencion": "error_sincronizacion",
                            "confianza": 1.0,
                            "respuesta": f"⚠️ La BD rechazó el registro (HTTP {resp.status_code}): {resp.text[:160]}",
                            "traza_agente": {
                                "capa_activada": "Deliberativa (Error en actuador BD)",
                                "percepcion": f"HTTP {resp.status_code}",
                                "decision": "Informar fallo sin perder borrador",
                                "nivel_riesgo": "N/A",
                            },
                        }
                except Exception as e:
                    return {
                        "intencion": "error_sincronizacion",
                        "confianza": 1.0,
                        "respuesta": f"⚠️ Error de red al sincronizar con `maestros_db`: {str(e)}",
                        "traza_agente": {
                            "capa_activada": "Deliberativa (Error de red)",
                            "percepcion": str(e),
                            "decision": "Comunicar falla al usuario",
                            "nivel_riesgo": "N/A",
                        },
                    }

                # Evaluación deliberativa posterior al guardado
                eval_riesgo = self.evaluar_riesgo_alumno(b["alumno"], id_prof)
                self.registros_sesion.append(b.copy())
                self.sesiones[session_id]["estado"] = "LIBRE"
                self.sesiones[session_id]["borrador"] = {}

                return {
                    "intencion": "registro_exitoso",
                    "confianza": 1.0,
                    "respuesta": (
                        f"✅ **Registro guardado en `maestros_db`.**\n\n"
                        f"🧠 **Análisis del Agente Híbrido:**\n"
                        f"• **Incidencias acumuladas del alumno:** {eval_riesgo['total_incidencias_alumno']}\n"
                        f"• **Nivel de riesgo:** {eval_riesgo['nivel_riesgo']}\n"
                        f"• **Acción sugerida:** {eval_riesgo['recomendacion']}"
                    ),
                    "traza_agente": {
                        "capa_activada": "Deliberativa (Actuación + Evaluación de riesgo - Paso 4/4)",
                        "percepcion": f"Confirmación docente + {eval_riesgo['total_incidencias_alumno']} incidencia(s) históricas",
                        "decision": f"Insertar en BD y clasificar riesgo como {eval_riesgo['nivel_riesgo']}",
                        "nivel_riesgo": eval_riesgo["nivel_riesgo"],
                        "recomendacion": eval_riesgo["recomendacion"],
                    },
                }
            else:
                self.sesiones[session_id]["estado"] = "LIBRE"
                self.sesiones[session_id]["borrador"] = {}
                return {
                    "intencion": "registro_cancelado",
                    "confianza": 1.0,
                    "respuesta": "❌ Registro cancelado por el docente. No se modificó la base de datos.",
                    "traza_agente": {
                        "capa_activada": "Deliberativa",
                        "percepcion": "Rechazo en confirmación",
                        "decision": "Descartar borrador y liberar sesión",
                        "nivel_riesgo": "N/A",
                    },
                }

        # --- ESTADO LIBRE: PERCEPCIÓN NLP + ENRUTAMIENTO HÍBRIDO ---
        percepcion = self.percibir_texto(texto_usuario)
        intencion = percepcion["intencion"]
        confianza = percepcion["confianza"]

        if intencion == "desconocida":
            return {
                "intencion": "desconocida",
                "confianza": confianza,
                "respuesta": (
                    "Disculpa, esa consulta queda fuera de mis funciones escolares. "
                    "Puedo **registrar tareas o indisciplinas**, **consultar estadísticas y alertas de riesgo**, "
                    "**brindar soporte de la plataforma** o **clasificar fotografías de evidencias**."
                ),
                "traza_agente": {
                    "capa_activada": "Reactiva (Fallback por baja confianza/OOD)",
                    "percepcion": f"SVM confianza={confianza:.2f} (< {self.umbral_confianza_nlp})",
                    "decision": "Activar respuesta segura sin ejecutar acciones en BD",
                    "nivel_riesgo": "N/A",
                },
            }

        if intencion == "registrar_incidencia":
            texto_proc = percepcion["texto_procesado"]
            tipo = "Falta de Tarea / Trabajo" if ("tare" in texto_proc or "trabaj" in texto_proc) else "Reporte de Conducta / Indisciplina"
            self.sesiones[session_id]["estado"] = "ESPERANDO_ALUMNO"
            self.sesiones[session_id]["borrador"] = {"tipo": tipo}
            return {
                "intencion": intencion,
                "confianza": confianza,
                "respuesta": f"Entendido, iniciaremos un registro de **{tipo}**. Paso 1: ¿Cuál es el **nombre o apellido del alumno**?",
                "traza_agente": {
                    "capa_activada": "Híbrida (Disparo Reactivo -> Plan Deliberativo)",
                    "percepcion": f"Intención NLP='{intencion}' ({confianza:.0%})",
                    "decision": f"Iniciar flujo de 4 turnos para '{tipo}'",
                    "nivel_riesgo": "Pendiente",
                },
            }

        if intencion == "consultar_estadisticas":
            id_prof = self.sesiones[session_id].get("id_profesor")
            diag = self.diagnostico_general_profesor(id_prof)
            alto = len(diag["alumnos_riesgo_alto"])
            mod = len(diag["alumnos_riesgo_moderado"])

            texto_est = (
                f"📊 **Resumen Estadístico y Alerta Temprana (en vivo):**\n"
                f"• **Incidencias registradas en BD:** {diag['total_incidencias']}\n"
                f"• **Alumnos en riesgo ALTO (>=3 reportes):** {alto}\n"
                f"• **Alumnos en riesgo MODERADO (2 reportes):** {mod}\n"
                f"• **Registros nuevos en esta sesión:** {len(self.registros_sesion)}"
            )
            if alto > 0:
                top_alto = ", ".join(a["alumno"] for a in diag["alumnos_riesgo_alto"][:3])
                texto_est += f"\n\n🚨 **Atención prioritaria sugerida:** {top_alto}."

            return {
                "intencion": intencion,
                "confianza": confianza,
                "respuesta": texto_est,
                "traza_agente": {
                    "capa_activada": "Deliberativa (Diagnóstico analítico sobre BD)",
                    "percepcion": f"Intención NLP='{intencion}' ({confianza:.0%})",
                    "decision": f"Consultar historial y detectar {alto} caso(s) en riesgo alto",
                    "nivel_riesgo": "ALTO" if alto > 0 else ("MODERADO" if mod > 0 else "BAJO"),
                },
            }

        respuestas_reactivas = {
            "saludo": "¡Hola, colega! Soy el **Agente Inteligente Híbrido Teachyr4**. Combino NLP (SVM), Visión (ResNet50) y análisis de riesgo escolar para ayudarte en el aula.",
            "soporte_plataforma": "🛠️ **Soporte Teachyr4:** Desde cada grupo puedes exportar calificaciones a Excel, descargar Boletas en Word/PDF (2 por hoja), importar listas CSV e imprimir códigos QR.",
            "despedida": "¡Con gusto, colega! Que tengas una excelente jornada frente a grupo.",
        }

        return {
            "intencion": intencion,
            "confianza": confianza,
            "respuesta": respuestas_reactivas.get(intencion, "¿En qué puedo ayudarte?"),
            "traza_agente": {
                "capa_activada": "Reactiva (Respuesta directa)",
                "percepcion": f"Intención NLP='{intencion}' ({confianza:.0%})",
                "decision": f"Responder plantilla institucional para '{intencion}'",
                "nivel_riesgo": "N/A",
            },
        }

    # --------------------------------------------------------------------------
    # COORDINACIÓN MULTIMODAL (VISIÓN ResNet50 -> AGENTE HÍBRIDO -> FLUJO CHAT)
    # --------------------------------------------------------------------------
    def procesar_evidencia_visual(self, session_id: str, bytes_imagen: bytes, nombre_archivo: str, id_profesor=None) -> dict:
        resultado_vis = self.percibir_imagen(bytes_imagen, nombre_archivo)

        if session_id not in self.sesiones:
            self.sesiones[session_id] = {"estado": "LIBRE", "borrador": {}, "id_profesor": None}
        if id_profesor:
            self.sesiones[session_id]["id_profesor"] = id_profesor

        # Decisión deliberativa según la clase detectada por ResNet50
        clase = resultado_vis["clase_visual"]
        etiqueta = resultado_vis["etiqueta"]
        conf = resultado_vis["confianza_visual"]

        if clase == "reporte_conducta":
            prioridad = "Prioridad ALTA (incidencia disciplinaria física)"
        elif clase == "justificante_escolar":
            prioridad = "Prioridad MEDIA (actualizar estatus de asistencia)"
        else:
            prioridad = "Prioridad NORMAL (respaldar entrega de actividad)"

        self.sesiones[session_id]["estado"] = "ESPERANDO_ALUMNO"
        self.sesiones[session_id]["borrador"] = {"tipo": f"Evidencia Visual: {etiqueta}"}

        return {
            "intencion": "clasificacion_visual_multimodal",
            "clase_visual": clase,
            "etiqueta_visual": etiqueta,
            "confianza_visual": conf,
            "distribucion_visual": resultado_vis["distribucion"],
            "motor_visual": resultado_vis["motor_visual"],
            "respuesta": (
                f"📷 **Análisis Visual completado ({resultado_vis['motor_visual']}):**\n"
                f"• **Categoría:** {etiqueta} ({conf * 100:.1f}% de confianza)\n"
                f"• **Evaluación del agente:** {prioridad}\n\n"
                f"He abierto un folio automático. Indica el **nombre o apellido del alumno** para vincular esta evidencia:"
            ),
            "traza_agente": {
                "capa_activada": "Híbrida Multimodal (CNN ResNet50 -> Plan Deliberativo)",
                "percepcion": f"Imagen '{nombre_archivo}' clasificada como '{clase}' ({conf:.0%})",
                "decision": f"Asignar {prioridad} y abrir captura multiturno en estado ESPERANDO_ALUMNO",
                "nivel_riesgo": "ALTO" if clase == "reporte_conducta" else "BAJO",
            },
        }