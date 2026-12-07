# ==============================================================================
# PROYECTO FINAL MBIA2602: ENTRENAMIENTO ROBUSTO MULTIMODAL (NLP + VISIÓN)
# Proyecto: Teachyr4 - Asistente Inteligente para Gestión Escolar
# Matrícula: AL07300286 Claudia Yadira Rivas Arreola
# ==============================================================================

import os
import re
import json
import time
import unicodedata
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Herramientas NLP (NLTK + spaCy)
import nltk
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer
import spacy

# Machine Learning y Evaluación (Scikit-Learn)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import label_binarize
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc
)

# Deep Learning Visual (TensorFlow / Keras)
import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from PIL import Image, ImageDraw

os.makedirs("modelos", exist_ok=True)
os.makedirs("graficas", exist_ok=True)

# ------------------------------------------------------------------------------
# 1. CONFIGURACIÓN DEL PIPELINE DE PREPROCESAMIENTO NLP
# ------------------------------------------------------------------------------
nltk.download("stopwords", quiet=True)
# Conservamos negaciones relevantes para frases como "no trajo tarea" o "no carga la pagina"
negaciones_clave = {"no", "ni", "sin", "nunca", "tampoco"}
stop_words_es = set(stopwords.words("spanish")) - negaciones_clave

try:
    nlp_spacy = spacy.load("es_core_news_sm")
except OSError:
    print("Descargando modelo de spaCy es_core_news_sm...")
    os.system("python -m spacy download es_core_news_sm")
    nlp_spacy = spacy.load("es_core_news_sm")

stemmer = SnowballStemmer("spanish")

def preprocesar_texto(texto: str) -> str:
    """
    Aplica normalización, tokenización, eliminación de stopwords (preservando negaciones),
    lematización con spaCy y stemming con SnowballStemmer.
    """
    texto = (texto or "").lower()
    texto = unicodedata.normalize("NFD", texto).encode("ascii", "ignore").decode("utf-8")
    texto = re.sub(r"[^a-zñ0-9\s]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()

    doc = nlp_spacy(texto)
    lemas = [
        token.lemma_ for token in doc
        if token.text not in stop_words_es and len(token.text) > 1
    ]
    stems = [stemmer.stem(p) for p in lemas]
    return " ".join(stems)

# ------------------------------------------------------------------------------
# 2. CONJUNTO DE DATOS TEXTUAL ROBUSTO (250 EJEMPLOS: 50 POR INTENCIÓN)
# ------------------------------------------------------------------------------
datos_entrenamiento = [
    # --- SALUDO (50) ---
    ("hola", "saludo"),
    ("hola buenos dias", "saludo"),
    ("buenos dias asistente", "saludo"),
    ("buenas tardes", "saludo"),
    ("buenas tardes teachyr4", "saludo"),
    ("buenas noches asistente escolar", "saludo"),
    ("hola que tal", "saludo"),
    ("que tal buen dia", "saludo"),
    ("hola como estas", "saludo"),
    ("hola colega iniciar asistente", "saludo"),
    ("saludos cordiales", "saludo"),
    ("buen dia profesor", "saludo"),
    ("iniciar asistente virtual", "saludo"),
    ("hola necesito tu apoyo hoy", "saludo"),
    ("hola quiero empezar la jornada", "saludo"),
    ("buenos dias vamos a trabajar", "saludo"),
    ("hola teachyr4 estas disponible", "saludo"),
    ("hey hola asistente", "saludo"),
    ("buenas tardes listo para clase", "saludo"),
    ("hola buen inicio de semana", "saludo"),
    ("que tal como va todo asistente", "saludo"),
    ("saludos quiero usar el chat escolar", "saludo"),
    ("hola buenos dias colega", "saludo"),
    ("empezar conversacion con el asistente", "saludo"),
    ("hola de nuevo teachyr4", "saludo"),
    ("buenas noches listo para revisar grupos", "saludo"),
    ("hola asistente me escuchas", "saludo"),
    ("buen dia quiero comenzar", "saludo"),
    ("hola que gusto saludarte", "saludo"),
    ("buenas tardes por aqui de nuevo", "saludo"),
    ("hola abrir asistente docente", "saludo"),
    ("buenos dias hoy tengo mucha chamba", "saludo"),
    ("que onda asistente escolar", "saludo"),
    ("hola bienvenido a la clase", "saludo"),
    ("saludos empezamos el registro", "saludo"),
    ("hola ya entre a la plataforma", "saludo"),
    ("buenas tardes necesito empezar", "saludo"),
    ("hola maestro virtual", "saludo"),
    ("buen dia teachyr4", "saludo"),
    ("hola arranquemos la sesion", "saludo"),
    ("buenos dias asistente de secundaria", "saludo"),
    ("hola saludos desde el aula", "saludo"),
    ("que tal buen dia teachyr4", "saludo"),
    ("hola empezamos con mis grupos", "saludo"),
    ("buenas tardes colega virtual", "saludo"),
    ("hola iniciar chat docente", "saludo"),
    ("buenos dias que puedes hacer por mi", "saludo"),
    ("hola presentate asistente", "saludo"),
    ("saludos teachyr4", "saludo"),
    ("hola listo para comenzar el dia", "saludo"),

    # --- REGISTRAR_INCIDENCIA (50) ---
    ("quiero registrar una falta de tarea", "registrar_incidencia"),
    ("anotar indisciplina a un alumno", "registrar_incidencia"),
    ("capturar reporte de mala conducta en clase", "registrar_incidencia"),
    ("el alumno no entrego la tarea de hoy", "registrar_incidencia"),
    ("reportar alumno platicando en el salon", "registrar_incidencia"),
    ("levantar reporte disciplinario por groserias", "registrar_incidencia"),
    ("guardar incidencia en el expediente del estudiante", "registrar_incidencia"),
    ("registrar incumplimiento de trabajo en clase", "registrar_incidencia"),
    ("poner falta de tarea a un estudiante de primero", "registrar_incidencia"),
    ("anotar reporte por conducta inapropiada", "registrar_incidencia"),
    ("el estudiante se peleo en clase y se hablo a su papa", "registrar_incidencia"),
    ("registrar que no trajo su cuaderno de trabajo", "registrar_incidencia"),
    ("agregar incidencia de conducta al grupo segundo b", "registrar_incidencia"),
    ("anotar falta de proyecto final", "registrar_incidencia"),
    ("capturar reporte porque interrumpio la clase", "registrar_incidencia"),
    ("necesito levantar una incidencia escolar", "registrar_incidencia"),
    ("registrar tarea pendiente de ingles", "registrar_incidencia"),
    ("reportar mal comportamiento en el laboratorio", "registrar_incidencia"),
    ("anotar que el alumno falto con la actividad", "registrar_incidencia"),
    ("quiero reportar a un estudiante por usar el celular", "registrar_incidencia"),
    ("levantar citatorio por indisciplina reiterada", "registrar_incidencia"),
    ("guardar falta de entrega de cuestionario", "registrar_incidencia"),
    ("anotar incidencia por salir del salon sin permiso", "registrar_incidencia"),
    ("registrar reporte de conducta para prefectura", "registrar_incidencia"),
    ("no cumplio con la tarea de historia ayer", "registrar_incidencia"),
    ("quiero capturar una indisciplina nueva", "registrar_incidencia"),
    ("poner reporte por faltar al respeto a un companero", "registrar_incidencia"),
    ("anotar que no realizo los ejercicios de clase", "registrar_incidencia"),
    ("registrar incidencia disciplinaria urgente", "registrar_incidencia"),
    ("falta de tarea para alumno de tercero c", "registrar_incidencia"),
    ("reportar desorden durante el examen", "registrar_incidencia"),
    ("guardar aviso de conducta negativa", "registrar_incidencia"),
    ("el alumno no llevo material de informatica", "registrar_incidencia"),
    ("anotar reporte por llegar tarde y molestar", "registrar_incidencia"),
    ("registrar falta de entrega del mapa mental", "registrar_incidencia"),
    ("capturar indisciplina por arrojar objetos", "registrar_incidencia"),
    ("agregar reporte escolar al historial del alumno", "registrar_incidencia"),
    ("quiero anotar una tarea no entregada", "registrar_incidencia"),
    ("registrar mala conducta durante la explicacion", "registrar_incidencia"),
    ("levantar reporte por agresion verbal en el aula", "registrar_incidencia"),
    ("anotar incumplimiento de practica en computadora", "registrar_incidencia"),
    ("necesito registrar una nueva falta de trabajo", "registrar_incidencia"),
    ("reportar alumno distraido que no trabaja", "registrar_incidencia"),
    ("capturar incidencia por danar mobiliario", "registrar_incidencia"),
    ("poner anotacion de conducta en expediente", "registrar_incidencia"),
    ("registrar que dejo incompleta la actividad", "registrar_incidencia"),
    ("levantar acta de indisciplina a estudiante", "registrar_incidencia"),
    ("guardar falta de tarea del dia de hoy", "registrar_incidencia"),
    ("reportar falta de respeto al docente", "registrar_incidencia"),
    ("quiero registrar una incidencia de conducta ahora", "registrar_incidencia"),

    # --- CONSULTAR_ESTADISTICAS (50) ---
    ("ver estadisticas grupales", "consultar_estadisticas"),
    ("consultar promedio general del grupo", "consultar_estadisticas"),
    ("mostrar graficas de rendimiento escolar", "consultar_estadisticas"),
    ("cual es el porcentaje de entregas mensuales", "consultar_estadisticas"),
    ("revisar metricas de aprovechamiento", "consultar_estadisticas"),
    ("ver historial acumulado del trimestre", "consultar_estadisticas"),
    ("cuantas tareas faltan por entregar en segundo", "consultar_estadisticas"),
    ("quien es el alumno con mas reportes de conducta", "consultar_estadisticas"),
    ("mostrar resumen de calificaciones del trimestre", "consultar_estadisticas"),
    ("estadisticas de asistencia y tareas", "consultar_estadisticas"),
    ("consultar promedios de primero a", "consultar_estadisticas"),
    ("ver grafica de indisciplinas del mes", "consultar_estadisticas"),
    ("cuantos alumnos estan en riesgo de reprobar", "consultar_estadisticas"),
    ("dame el reporte estadistico de mis grupos", "consultar_estadisticas"),
    ("como va el aprovechamiento general de tercero", "consultar_estadisticas"),
    ("cuantas incidencias tengo registradas esta semana", "consultar_estadisticas"),
    ("quiero revisar el indice de reprobacion grupal", "consultar_estadisticas"),
    ("mostrar lista de estudiantes con mas faltas", "consultar_estadisticas"),
    ("cual es el promedio de ingles en primero b", "consultar_estadisticas"),
    ("ver porcentaje de cumplimiento de actividades", "consultar_estadisticas"),
    ("resumen general de reportes disciplinarios", "consultar_estadisticas"),
    ("cuantos trabajos faltantes acumula el grupo", "consultar_estadisticas"),
    ("consultar indicadores de rendimiento academico", "consultar_estadisticas"),
    ("muestrame las estadisticas de hoy", "consultar_estadisticas"),
    ("quienes requieren seguimiento academico urgente", "consultar_estadisticas"),
    ("ver balance de calificaciones aprobatorias", "consultar_estadisticas"),
    ("cuantos alumnos tienen promedio menor a seis", "consultar_estadisticas"),
    ("estadisticas acumuladas de conducta por grupo", "consultar_estadisticas"),
    ("revisar desempeno escolar de segundo b", "consultar_estadisticas"),
    ("dame el conteo total de incidencias registradas", "consultar_estadisticas"),
    ("consultar tasa de entrega de tareas del periodo", "consultar_estadisticas"),
    ("mostrar comparativa de promedios entre grupos", "consultar_estadisticas"),
    ("que grupo tiene mejor aprovechamiento", "consultar_estadisticas"),
    ("ver metricas de asistencia del trimestre actual", "consultar_estadisticas"),
    ("cuantos reportes de conducta lleva primero a", "consultar_estadisticas"),
    ("analizar resultados academicos del parcial", "consultar_estadisticas"),
    ("consultar total de alumnos activos por materia", "consultar_estadisticas"),
    ("quiero ver los numeros de rendimiento escolar", "consultar_estadisticas"),
    ("resumen de faltas e inasistencias del mes", "consultar_estadisticas"),
    ("ver top de alumnos con rezago educativo", "consultar_estadisticas"),
    ("como estan las calificaciones generales de hoy", "consultar_estadisticas"),
    ("consultar diagnostico estadistico del salon", "consultar_estadisticas"),
    ("cuantas faltas de tarea hay en el registro", "consultar_estadisticas"),
    ("mostrar estadisticas del panel docente", "consultar_estadisticas"),
    ("ver resumen de entregas y promedios", "consultar_estadisticas"),
    ("dame las cifras de conducta del trimestre", "consultar_estadisticas"),
    ("revisar avance porcentual de actividades", "consultar_estadisticas"),
    ("consultar reporte cuantitativo del grupo", "consultar_estadisticas"),
    ("quien tiene mayor promedio en el salon", "consultar_estadisticas"),
    ("ver resumen estadistico completo", "consultar_estadisticas"),

    # --- SOPORTE_PLATAFORMA (50) ---
    ("falla la aplicacion movil al guardar", "soporte_plataforma"),
    ("tengo un error en la pagina web", "soporte_plataforma"),
    ("como puedo exportar el archivo a pdf o excel", "soporte_plataforma"),
    ("problema para iniciar sesion en mi cuenta", "soporte_plataforma"),
    ("necesito soporte tecnico con la plataforma", "soporte_plataforma"),
    ("como configurar mi perfil docente", "soporte_plataforma"),
    ("donde descargo el cuadro de calificaciones", "soporte_plataforma"),
    ("no se sincronizan mis grupos en el dashboard", "soporte_plataforma"),
    ("ayuda para importar lista de alumnos en csv", "soporte_plataforma"),
    ("como imprimir los codigos qr de los alumnos", "soporte_plataforma"),
    ("error al abrir el panel de control web", "soporte_plataforma"),
    ("la pagina no carga mis grupos activos", "soporte_plataforma"),
    ("como genero las boletas en formato word", "soporte_plataforma"),
    ("donde agrego un nuevo criterio de evaluacion", "soporte_plataforma"),
    ("no funciona el boton de tomar lista hoy", "soporte_plataforma"),
    ("como edito el porcentaje de un criterio", "soporte_plataforma"),
    ("me marca error al subir el archivo csv", "soporte_plataforma"),
    ("donde puedo crear un nuevo grupo escolar", "soporte_plataforma"),
    ("como agrego una clase a mi horario semanal", "soporte_plataforma"),
    ("no puedo descargar la boleta pdf del estudiante", "soporte_plataforma"),
    ("ayuda para eliminar un alumno de la lista", "soporte_plataforma"),
    ("como escaneo el codigo qr de las tareas", "soporte_plataforma"),
    ("se trabo la aplicacion en mi telefono", "soporte_plataforma"),
    ("olvide mi contrasena para entrar a teachyr4", "soporte_plataforma"),
    ("donde veo la pestana de incidencias guardadas", "soporte_plataforma"),
    ("como cambio de trimestre uno a trimestre dos", "soporte_plataforma"),
    ("tengo dudas sobre como usar el cuadro de notas", "soporte_plataforma"),
    ("error de conexion con el servidor de profesores", "soporte_plataforma"),
    ("como registro un examen por numero de aciertos", "soporte_plataforma"),
    ("donde pongo la etiqueta tdah o tea a un alumno", "soporte_plataforma"),
    ("no aparecen mis actividades al cambiar periodo", "soporte_plataforma"),
    ("instrucciones para exportar excel del grupo", "soporte_plataforma"),
    ("como imprimo dos boletas por hoja carta", "soporte_plataforma"),
    ("me sale pantalla en blanco al entrar al sistema", "soporte_plataforma"),
    ("necesito ayuda tecnica con la app de maestros", "soporte_plataforma"),
    ("como borro una clase de mi horario", "soporte_plataforma"),
    ("no me deja guardar una calificacion editada", "soporte_plataforma"),
    ("donde se actualiza la lista de asistencia", "soporte_plataforma"),
    ("como subo una foto de evidencia al asistente", "soporte_plataforma"),
    ("problema al cargar la base de datos escolar", "soporte_plataforma"),
    ("guia rapida para usar el panel web", "soporte_plataforma"),
    ("como agrego un alumno manualmente al grupo", "soporte_plataforma"),
    ("la web tarda mucho en responder al iniciar", "soporte_plataforma"),
    ("donde encuentro el boton para cerrar sesion", "soporte_plataforma"),
    ("como filtro mis grupos por grado escolar", "soporte_plataforma"),
    ("error inesperado al generar reporte imprimible", "soporte_plataforma"),
    ("ayuda para configurar periodos bimestrales", "soporte_plataforma"),
    ("no se guarda el estado de retardo o falta", "soporte_plataforma"),
    ("como uso el buscador rapido de alumnos", "soporte_plataforma"),
    ("solicito orientacion sobre herramientas web", "soporte_plataforma"),

    # --- DESPEDIDA (50) ---
    ("muchas gracias por la ayuda", "despedida"),
    ("hasta luego asistente", "despedida"),
    ("adios teachyr4", "despedida"),
    ("nos vemos pronto", "despedida"),
    ("finalizar conversacion", "despedida"),
    ("excelente apoyo muchas gracias", "despedida"),
    ("eso es todo por hoy gracias", "despedida"),
    ("cerrar asistente escolar", "despedida"),
    ("gracias hasta manana", "despedida"),
    ("terminar sesion de chat", "despedida"),
    ("listo gracias ya termine", "despedida"),
    ("nos vemos en la siguiente clase", "despedida"),
    ("adios buen dia", "despedida"),
    ("gracias por tu apoyo colega", "despedida"),
    ("ya quedo todo listo adios", "despedida"),
    ("hasta pronto teachyr4", "despedida"),
    ("me despido gracias", "despedida"),
    ("perfecto seria todo por ahora", "despedida"),
    ("salir del chat gracias", "despedida"),
    ("muy amable hasta luego", "despedida"),
    ("terminamos por hoy buen descanso", "despedida"),
    ("gracias nos vemos luego", "despedida"),
    ("chao asistente virtual", "despedida"),
    ("con eso es suficiente gracias", "despedida"),
    ("cerramos sesion hasta pronto", "despedida"),
    ("mil gracias por ayudarme", "despedida"),
    ("que tengas buena tarde adios", "despedida"),
    ("ya no necesito nada mas gracias", "despedida"),
    ("hasta la proxima clase", "despedida"),
    ("adios muchas gracias por todo", "despedida"),
    ("listo me retiro gracias", "despedida"),
    ("buen trabajo nos vemos manana", "despedida"),
    ("fin de la conversacion gracias", "despedida"),
    ("te agradezco el apoyo adios", "despedida"),
    ("ya conclui mis registros gracias", "despedida"),
    ("hasta luego que estes bien", "despedida"),
    ("nos vemos despues asistente", "despedida"),
    ("excelente servicio gracias adios", "despedida"),
    ("seria todo muchas gracias", "despedida"),
    ("me voy a clase hasta luego", "despedida"),
    ("gracias por agilizar mi trabajo adios", "despedida"),
    ("bye teachyr4", "despedida"),
    ("hasta pronto y gracias", "despedida"),
    ("desconectar asistente por hoy", "despedida"),
    ("todo en orden muchas gracias", "despedida"),
    ("gracias por la atencion hasta luego", "despedida"),
    ("nos vemos pronto colega", "despedida"),
    ("ya termine de capturar adios", "despedida"),
    ("buenas noches y gracias", "despedida"),
    ("finalizar ayuda por ahora", "despedida"),
]

print(f"Total de ejemplos en el dataset textual: {len(datos_entrenamiento)}")

df_texto = pd.DataFrame(datos_entrenamiento, columns=["texto", "intencion"])
df_texto["texto_procesado"] = df_texto["texto"].apply(preprocesar_texto)

# Guardar copia CSV del dataset para documentarlo en GitHub
df_texto.to_csv("modelos/dataset_textual_250.csv", index=False, encoding="utf-8-sig")

# ------------------------------------------------------------------------------
# 3. TF-IDF + SVM CON GRID SEARCH (DIVISIÓN INDEPENDIENTE 80/20)
# ------------------------------------------------------------------------------
print("\n=== 1. ENTRENANDO MODELO NLP (TF-IDF + SVM CON GRID SEARCH CV=5) ===")

X_train_raw, X_test_raw, y_train_t, y_test_t = train_test_split(
    df_texto["texto_procesado"],
    df_texto["intencion"],
    test_size=0.20,
    random_state=42,
    stratify=df_texto["intencion"]
)

# Ajuste de TF-IDF únicamente sobre entrenamiento (evita fuga de datos / data leakage)
vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
X_train_t = vectorizer.fit_transform(X_train_raw)
X_test_t = vectorizer.transform(X_test_raw)

param_grid_svm = {
    "C": [0.5, 1, 2, 5, 10],
    "kernel": ["linear", "rbf"],
    "gamma": ["scale", "auto"]
}

grid_search = GridSearchCV(
    SVC(probability=True, random_state=42),
    param_grid_svm,
    cv=5,
    scoring="f1_weighted",
    n_jobs=-1
)
grid_search.fit(X_train_t, y_train_t)
mejor_svm = grid_search.best_estimator_

print(f"Mejores hiperparámetros (Grid Search): {grid_search.best_params_}")
print(f"Mejor F1-Score promedio en validación cruzada (CV=5): {grid_search.best_score_:.2%}")

# Evaluación sobre el conjunto de prueba independiente (50 frases nuevas)
t0 = time.perf_counter()
y_pred_t = mejor_svm.predict(X_test_t)
y_prob_t = mejor_svm.predict_proba(X_test_t)
latencia_nlp_ms = ((time.perf_counter() - t0) / len(y_test_t)) * 1000.0

clases_texto = list(mejor_svm.classes_)
acc_t = float(accuracy_score(y_test_t, y_pred_t))
prec_t = float(precision_score(y_test_t, y_pred_t, average="weighted", zero_division=0))
rec_t = float(recall_score(y_test_t, y_pred_t, average="weighted", zero_division=0))
f1_t = float(f1_score(y_test_t, y_pred_t, average="weighted", zero_division=0))

print(f"\n--- MÉTRICAS EN CONJUNTO DE PRUEBA INDEPENDIENTE (n={len(y_test_t)}) ---")
print(f"Accuracy Texto:   {acc_t:.2%}")
print(f"Precision Texto:  {prec_t:.2%}")
print(f"Recall Texto:     {rec_t:.2%}")
print(f"F1-Score Texto:   {f1_t:.2%}")
print(f"Latencia/mensaje: {latencia_nlp_ms:.3f} ms\n")
print(classification_report(y_test_t, y_pred_t, zero_division=0))

# Evaluación adicional del chatbot: detección de consultas fuera de dominio (fallback)
consultas_fuera_dominio = [
    "a que hora tocan el timbre del receso",
    "cuanto cuesta una pizza de peperoni",
    "quien gano el partido de futbol ayer",
    "como va a estar el clima manana en durango",
    "dame una receta de pastel de chocolate",
    "cual es la capital de francia",
    "recomiendame una pelicula de ciencia ficcion",
    "cuantos kilometros hay de aqui a la playa",
    "traduce perro y gato al frances",
    "que precio tiene el dolar hoy"
]

umbral_confianza = 0.45
fallbacks_correctos = 0
for frase in consultas_fuera_dominio:
    vec_f = vectorizer.transform([preprocesar_texto(frase)])
    if vec_f.nnz == 0:
        fallbacks_correctos += 1
    else:
        max_p = float(np.max(mejor_svm.predict_proba(vec_f)[0]))
        if max_p < umbral_confianza:
            fallbacks_correctos += 1

tasa_rechazo_ood = fallbacks_correctos / len(consultas_fuera_dominio)
print(f"Detección correcta de consultas fuera de dominio (Fallback OOD): {tasa_rechazo_ood:.2%} ({fallbacks_correctos}/{len(consultas_fuera_dominio)})")

# Guardar modelos NLP para la API Flask
joblib.dump(vectorizer, "modelos/tfidf_vectorizer.pkl")
joblib.dump(mejor_svm, "modelos/svm_intenciones.pkl")

# Graficar Matriz de Confusión y Curva ROC de Texto
fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
cm_t = confusion_matrix(y_test_t, y_pred_t, labels=clases_texto)
sns.heatmap(
    cm_t, annot=True, fmt="d", cmap="Blues",
    xticklabels=clases_texto, yticklabels=clases_texto, ax=axes[0]
)
axes[0].set_title(f"Matriz de Confusión - Intenciones SVM (n={len(y_test_t)})")
axes[0].set_xlabel("Predicción")
axes[0].set_ylabel("Valor Real")
axes[0].tick_params(axis="x", rotation=25)

y_test_bin_t = label_binarize(y_test_t, classes=clases_texto)
aucs_texto = {}
for i, clase in enumerate(clases_texto):
    fpr, tpr, _ = roc_curve(y_test_bin_t[:, i], y_prob_t[:, i])
    roc_auc = float(auc(fpr, tpr))
    aucs_texto[clase] = round(roc_auc, 4)
    axes[1].plot(fpr, tpr, lw=2, label=f"{clase} (AUC = {roc_auc:.2f})")

axes[1].plot([0, 1], [0, 1], "k--", lw=1)
axes[1].set_title("Curva ROC Multiclase - Clasificador Textual (TF-IDF + SVM)")
axes[1].set_xlabel("Tasa de Falsos Positivos (FPR)")
axes[1].set_ylabel("Tasa de Verdaderos Positivos (TPR)")
axes[1].legend(loc="lower right", fontsize=9)
plt.tight_layout()
plt.savefig("graficas/roc_y_matriz_texto.png", dpi=160)
plt.close()
print("-> Gráfica guardada: graficas/roc_y_matriz_texto.png")

# ------------------------------------------------------------------------------
# 4. CLASIFICADOR VISUAL CON TENSORFLOW (CNN ResNet50 - 90 IMÁGENES)
# ------------------------------------------------------------------------------
print("\n=== 2. ENTRENANDO MODELO VISUAL (CNN ResNet50 - Transfer Learning) ===")

clases_visuales = ["tarea_cuaderno", "reporte_conducta", "justificante_escolar"]
ruta_dataset = "dataset_imagenes_final"

def preparar_dataset_visual():
    """
    Genera 90 imágenes escolares (30 por clase) con variaciones de color,
    iluminación, posición de trazos y ruido si no hay fotografías reales cargadas.
    """
    rng = np.random.default_rng(42)
    for clase in clases_visuales:
        carpeta = os.path.join(ruta_dataset, clase)
        os.makedirs(carpeta, exist_ok=True)
        if len([f for f in os.listdir(carpeta) if f.endswith((".jpg", ".png", ".jpeg"))]) < 30:
            for i in range(30):
                brillo = int(rng.integers(-18, 18))
                if clase == "tarea_cuaderno":
                    base = tuple(int(np.clip(c + brillo, 200, 255)) for c in (248, 246, 232))
                    img = Image.new("RGB", (224, 224), color=base)
                    draw = ImageDraw.Draw(img)
                    paso = int(rng.integers(14, 19))
                    for y in range(20, 215, paso):
                        draw.line([(8, y), (216, y)], fill=(95, 135, 215), width=2)
                    margen_x = int(rng.integers(28, 42))
                    draw.line([(margen_x, 0), (margen_x, 224)], fill=(215, 75, 75), width=2)
                    # Simulación de escritura manual a lápiz/pluma
                    for _ in range(12):
                        y_txt = int(rng.integers(25, 200))
                        x1 = int(rng.integers(margen_x + 6, 90))
                        x2 = int(rng.integers(120, 205))
                        draw.line([(x1, y_txt), (x2, y_txt + int(rng.integers(-3, 4)))], fill=(45, 50, 65), width=2)

                elif clase == "reporte_conducta":
                    base = tuple(int(np.clip(c + brillo, 215, 255)) for c in (255, 240, 240))
                    img = Image.new("RGB", (224, 224), color=base)
                    draw = ImageDraw.Draw(img)
                    alto_enc = int(rng.integers(38, 56))
                    draw.rectangle([10, 10, 214, alto_enc], fill=(205, 40, 45))
                    draw.rectangle([18, alto_enc + 14, 206, 195], outline=(175, 45, 45), width=3)
                    for y in range(alto_enc + 30, 185, 22):
                        draw.line([(28, y), (195, y)], fill=(90, 90, 90), width=2)

                else:
                    base = tuple(int(np.clip(c + brillo, 215, 255)) for c in (235, 250, 244))
                    img = Image.new("RGB", (224, 224), color=base)
                    draw = ImageDraw.Draw(img)
                    draw.rectangle([14, 14, 210, 210], outline=(25, 135, 105), width=4)
                    cx = int(rng.integers(95, 130))
                    cy = int(rng.integers(70, 105))
                    draw.ellipse([cx - 26, cy - 26, cx + 26, cy + 26], fill=(35, 155, 125))
                    for y in range(145, 195, 16):
                        draw.line([(32, y), (192, y)], fill=(60, 100, 90), width=2)

                arr = np.array(img, dtype=np.float32)
                ruido = rng.normal(0, 10, arr.shape)
                arr = np.clip(arr + ruido, 0, 255).astype(np.uint8)
                Image.fromarray(arr).save(os.path.join(carpeta, f"{clase}_{i:02d}.jpg"))

preparar_dataset_visual()

X_img, y_img = [], []
for idx, clase in enumerate(clases_visuales):
    carpeta = os.path.join(ruta_dataset, clase)
    for archivo in sorted(os.listdir(carpeta)):
        if archivo.endswith((".jpg", ".png", ".jpeg")):
            img = Image.open(os.path.join(carpeta, archivo)).convert("RGB").resize((224, 224))
            X_img.append(np.array(img, dtype=np.float32))
            y_img.append(idx)

X_img = preprocess_input(np.array(X_img))
y_img = np.array(y_img)

X_train_v, X_test_v, y_train_v, y_test_v = train_test_split(
    X_img, y_img, test_size=0.30, random_state=42, stratify=y_img
)

base_model = ResNet50(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(64, activation="relu")(x)
x = Dropout(0.3)(x)
salidas = Dense(len(clases_visuales), activation="softmax")(x)

modelo_visual = Model(inputs=base_model.input, outputs=salidas)
modelo_visual.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

historia = modelo_visual.fit(
    X_train_v, y_train_v,
    epochs=6, batch_size=8, verbose=1,
    validation_data=(X_test_v, y_test_v)
)

# Guardar el modelo CNN entrenado para inferencia real en Flask
modelo_visual.save("modelos/resnet50_evidencias.keras")

t0_v = time.perf_counter()
y_prob_v = modelo_visual.predict(X_test_v, verbose=0)
latencia_vis_ms = ((time.perf_counter() - t0_v) / len(y_test_v)) * 1000.0
y_pred_v = np.argmax(y_prob_v, axis=1)

acc_v = float(accuracy_score(y_test_v, y_pred_v))
prec_v = float(precision_score(y_test_v, y_pred_v, average="weighted", zero_division=0))
rec_v = float(recall_score(y_test_v, y_pred_v, average="weighted", zero_division=0))
f1_v = float(f1_score(y_test_v, y_pred_v, average="weighted", zero_division=0))

print(f"\n--- MÉTRICAS VISUALES EN PRUEBA (n={len(y_test_v)}) ---")
print(f"Accuracy Visual (ResNet50):  {acc_v:.2%}")
print(f"Precision Visual (ResNet50): {prec_v:.2%}")
print(f"Recall Visual (ResNet50):    {rec_v:.2%}")
print(f"F1-Score Visual (ResNet50):  {f1_v:.2%}")
print(f"Latencia/imagen:             {latencia_vis_ms:.1f} ms")

fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
cm_v = confusion_matrix(y_test_v, y_pred_v)
sns.heatmap(
    cm_v, annot=True, fmt="d", cmap="Greens",
    xticklabels=clases_visuales, yticklabels=clases_visuales, ax=axes[0]
)
axes[0].set_title(f"Matriz de Confusión - Evidencias ResNet50 (n={len(y_test_v)})")
axes[0].set_xlabel("Predicción")
axes[0].set_ylabel("Valor Real")

y_test_bin_v = label_binarize(y_test_v, classes=[0, 1, 2])
aucs_visual = {}
for i, clase in enumerate(clases_visuales):
    fpr, tpr, _ = roc_curve(y_test_bin_v[:, i], y_prob_v[:, i])
    roc_auc = float(auc(fpr, tpr))
    aucs_visual[clase] = round(roc_auc, 4)
    axes[1].plot(fpr, tpr, lw=2, label=f"{clase} (AUC = {roc_auc:.2f})")

axes[1].plot([0, 1], [0, 1], "k--", lw=1)
axes[1].set_title("Curva ROC Multiclase - Clasificador Visual (ResNet50)")
axes[1].set_xlabel("Tasa de Falsos Positivos (FPR)")
axes[1].set_ylabel("Tasa de Verdaderos Positivos (TPR)")
axes[1].legend(loc="lower right", fontsize=9)
plt.tight_layout()
plt.savefig("graficas/roc_y_matriz_visual.png", dpi=160)
plt.close()
print("-> Gráfica guardada: graficas/roc_y_matriz_visual.png")

# ------------------------------------------------------------------------------
# 5. EXPORTAR RESUMEN OFICIAL DE MÉTRICAS (PARA FLASK, STREAMLIT Y PDF)
# ------------------------------------------------------------------------------
resumen_metricas = {
    "nlp": {
        "total_dataset": len(datos_entrenamiento),
        "train_size": int(len(y_train_t)),
        "test_size": int(len(y_test_t)),
        "best_params": grid_search.best_params_,
        "cv_f1_weighted": round(float(grid_search.best_score_), 4),
        "accuracy": round(acc_t, 4),
        "precision": round(prec_t, 4),
        "recall": round(rec_t, 4),
        "f1_score": round(f1_t, 4),
        "auc_por_clase": aucs_texto,
        "latencia_ms": round(latencia_nlp_ms, 3),
        "fallback_ood_accuracy": round(tasa_rechazo_ood, 4)
    },
    "vision": {
        "total_dataset": int(len(y_img)),
        "train_size": int(len(y_train_v)),
        "test_size": int(len(y_test_v)),
        "accuracy": round(acc_v, 4),
        "precision": round(prec_v, 4),
        "recall": round(rec_v, 4),
        "f1_score": round(f1_v, 4),
        "auc_por_clase": aucs_visual,
        "latencia_ms": round(latencia_vis_ms, 2)
    }
}

with open("modelos/metricas_resumen.json", "w", encoding="utf-8") as f:
    json.dump(resumen_metricas, f, indent=2, ensure_ascii=False)

print("\n✅ Entrenamiento completado. Artefactos guardados en /modelos y /graficas.")