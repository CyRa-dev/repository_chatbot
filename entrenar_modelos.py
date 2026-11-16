# ==============================================================================
# AVANCE 2: ENTRENAMIENTO MULTIMODAL (NLP con spaCy/SVM + Visión con ResNet50)
# Proyecto: Asistente Escolar Teachyr4 (Web / App Docente)
# Metodología de optimización: Grid Search (Texto) y Transfer Learning (Imagen)
# ==============================================================================

import os
import re
import unicodedata
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Herramientas NLP (NLTK y spaCy)
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import RegexpTokenizer
from nltk.stem import SnowballStemmer
import spacy

# Herramientas Machine Learning y Métricas (Scikit-Learn)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import label_binarize
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc
)

# Herramientas Deep Learning Visual (TensorFlow / Keras)
import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from PIL import Image, ImageDraw

# Descargar stopwords de NLTK
nltk.download('stopwords', quiet=True)
stop_words_es = set(stopwords.words('spanish'))

# Cargar modelo en español de spaCy para lematización
try:
    nlp_spacy = spacy.load("es_core_news_sm")
except OSError:
    print("Descargando modelo de spaCy es_core_news_sm...")
    os.system("python -m spacy download es_core_news_sm")
    nlp_spacy = spacy.load("es_core_news_sm")

tokenizer = RegexpTokenizer(r'\w+')
stemmer = SnowballStemmer("spanish")

# ------------------------------------------------------------------------------
# 1. PREPROCESAMIENTO DE TEXTO (Normalización, Tokenización, Stopwords, Lematización/Stemming)
# ------------------------------------------------------------------------------

def preprocesar_texto_completo(texto):
    """
    Aplica las 4 técnicas exigidas en la rúbrica usando NLTK y spaCy:
    1. Normalización, 2. Tokenización, 3. Eliminación de Stopwords, 4. Lematización (spaCy) + Stemming (NLTK)
    """
    # 1. Normalización (minúsculas y sin acentos)
    texto = texto.lower()
    texto = unicodedata.normalize("NFD", texto)
    texto = texto.encode("ascii", "ignore").decode("utf-8")
    texto = re.sub(r"[^a-zñ0-9\s]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()

    # 2. Procesamiento con spaCy (Tokenización y Lematización)
    doc = nlp_spacy(texto)
    lemas_filtrados = [
        token.lemma_ for token in doc
        if token.text not in stop_words_es and len(token.text) > 1
    ]

    # 3. Reducción léxica adicional con SnowballStemmer
    stems = [stemmer.stem(palabra) for palabra in lemas_filtrados]
    return " ".join(stems)

# ------------------------------------------------------------------------------
# 2. CONJUNTO DE DATOS TEXTUAL AMPLIADO PARA ENTRENAMIENTO (Teachyr4)
# ------------------------------------------------------------------------------

datos_entrenamiento = [
    # Intención: saludo
    ("hola buenos dias", "saludo"), ("buenas tardes asistente", "saludo"),
    ("hola que tal teachyr4", "saludo"), ("buenas noches", "saludo"),
    ("iniciar asistente virtual", "saludo"), ("hola necesito apoyo", "saludo"),
    ("saludos cordiales colega", "saludo"), ("buen dia", "saludo"),
    ("hola iniciar sesion", "saludo"), ("que tal asistente escolar", "saludo"),
    ("hola como estas", "saludo"), ("buenos dias profesor", "saludo"),

    # Intención: registrar_incidencia
    ("quiero registrar una falta de tarea", "registrar_incidencia"),
    ("anotar indisciplina a un alumno", "registrar_incidencia"),
    ("capturar reporte de mala conducta en clase", "registrar_incidencia"),
    ("registrar incumplimiento de trabajo", "registrar_incidencia"),
    ("guardar incidencia en el expediente del estudiante", "registrar_incidencia"),
    ("reportar alumno platicando en el salon", "registrar_incidencia"),
    ("el alumno no entrego la tarea de hoy", "registrar_incidencia"),
    ("poner reporte disciplinario al grupo", "registrar_incidencia"),
    ("anotar falta de proyecto final", "registrar_incidencia"),
    ("levantar reporte por conducta inapropiada", "registrar_incidencia"),
    ("registrar tarea pendiente en cuadro de calificaciones", "registrar_incidencia"),
    ("agregar incidencia de conducta a estudiante", "registrar_incidencia"),

    # Intención: consultar_estadisticas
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

    # Intención: soporte_plataforma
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

    # Intención: despedida
    ("muchas gracias por la ayuda", "despedida"),
    ("hasta luego asistente", "despedida"),
    ("adios teachyr4", "despedida"),
    ("nos vemos pronto", "despedida"),
    ("finalizar conversacion", "despedida"),
    ("excelente apoyo muchas gracias", "despedida"),
    ("eso es todo por hoy gracias", "despedida"),
    ("cerrar asistente escolar", "despedida"),
    ("gracias hasta manana", "despedida"),
    ("terminar sesion de chat", "despedida")
]

df_texto = pd.DataFrame(datos_entrenamiento, columns=["texto", "intencion"])
df_texto["texto_procesado"] = df_texto["texto"].apply(preprocesar_texto_completo)

# ------------------------------------------------------------------------------
# 3. REPRESENTACIÓN TF-IDF, OPTIMIZACIÓN GRID SEARCH Y CLASIFICADOR SVM
# ------------------------------------------------------------------------------

print("\n=== 1. ENTRENANDO MODELO NLP (TF-IDF + SVM CON GRID SEARCH) ===")
vectorizer = TfidfVectorizer(ngram_range=(1, 2))
X_text = vectorizer.fit_transform(df_texto["texto_procesado"])
y_text = df_texto["intencion"]

X_train_t, X_test_t, y_train_t, y_test_t = train_test_split(
    X_text, y_text, test_size=0.25, random_state=42, stratify=y_text
)

# Metodología de optimización: Grid Search
param_grid_svm = {
    'C': [0.5, 1, 5, 10],
    'kernel': ['linear', 'rbf'],
    'gamma': ['scale', 'auto']
}

grid_search = GridSearchCV(
    SVC(probability=True, random_state=42),
    param_grid_svm,
    cv=3,
    scoring='f1_weighted'
)
grid_search.fit(X_train_t, y_train_t)

mejor_svm = grid_search.best_estimator_
print(f"Mejores hiperparámetros encontrados (Grid Search): {grid_search.best_params_}")

# Evaluación del modelo de texto
y_pred_t = mejor_svm.predict(X_test_t)
y_prob_t = mejor_svm.predict_proba(X_test_t)
clases_texto = mejor_svm.classes_

acc_t = accuracy_score(y_test_t, y_pred_t)
prec_t = precision_score(y_test_t, y_pred_t, average='weighted', zero_division=0)
rec_t = recall_score(y_test_t, y_pred_t, average='weighted', zero_division=0)
f1_t = f1_score(y_test_t, y_pred_t, average='weighted', zero_division=0)

print(f"Accuracy Texto:  {acc_t:.2%}")
print(f"Precision Texto: {prec_t:.2%}")
print(f"Recall Texto:    {rec_t:.2%}")
print(f"F1-Score Texto:  {f1_t:.2%}\n")
print("Reporte de Clasificación por Intención:")
print(classification_report(y_test_t, y_pred_t, zero_division=0))

# Guardar modelos de texto para usarlos en la API de Render
os.makedirs("modelos", exist_ok=True)
joblib.dump(vectorizer, "modelos/tfidf_vectorizer.pkl")
joblib.dump(mejor_svm, "modelos/svm_intenciones.pkl")

# Graficar Matriz de Confusión y Curva ROC de Texto
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

cm_t = confusion_matrix(y_test_t, y_pred_t, labels=clases_texto)
sns.heatmap(cm_t, annot=True, fmt="d", cmap="Blues", xticklabels=clases_texto, yticklabels=clases_texto, ax=axes[0])
axes[0].set_title("Matriz de Confusión - Clasificador de Intenciones (SVM)")
axes[0].set_xlabel("Predicción")
axes[0].set_ylabel("Valor Real")

y_test_bin_t = label_binarize(y_test_t, classes=clases_texto)
for i, clase in enumerate(clases_texto):
    fpr, tpr, _ = roc_curve(y_test_bin_t[:, i], y_prob_t[:, i])
    roc_auc = auc(fpr, tpr)
    axes[1].plot(fpr, tpr, lw=2, label=f"{clase} (AUC = {roc_auc:.2f})")

axes[1].plot([0, 1], [0, 1], 'k--', lw=1)
axes[1].set_title("Curva ROC Multiclase - Intenciones (TF-IDF + SVM)")
axes[1].set_xlabel("Tasa de Falsos Positivos (FPR)")
axes[1].set_ylabel("Tasa de Verdaderos Positivos (TPR)")
axes[1].legend(loc="lower right")
plt.tight_layout()
plt.savefig("roc_y_matriz_texto.png", dpi=150)
plt.close()
print("-> Gráfica guardada: roc_y_matriz_texto.png")

# ------------------------------------------------------------------------------
# 4. CLASIFICADOR VISUAL CON TENSORFLOW (ResNet50) Y CURVA ROC
# ------------------------------------------------------------------------------

print("\n=== 2. ENTRENANDO MODELO VISUAL (CNN ResNet50 con Transfer Learning) ===")

clases_visuales = ["tarea_cuaderno", "reporte_conducta", "justificante_escolar"]
ruta_dataset = "dataset_imagenes"

def generar_dataset_escolar_sintetico():
    """
    Si aún no hay fotos reales en la carpeta dataset_imagenes, genera 60 imágenes
    simuladas de evidencias escolares (20 por clase) con patrones diferenciados
    para entrenar y evaluar ResNet50 sin errores.
    """
    np.random.seed(42)
    for clase in clases_visuales:
        carpeta = os.path.join(ruta_dataset, clase)
        os.makedirs(carpeta, exist_ok=True)
        if len(os.listdir(carpeta)) < 15:
            for i in range(20):
                if clase == "tarea_cuaderno":
                    # Fondo blanco/amarillo claro con renglones azules simulando cuaderno
                    img = Image.new("RGB", (224, 224), color=(250, 248, 235))
                    draw = ImageDraw.Draw(img)
                    for y in range(20, 220, 15):
                        draw.line([(10, y), (214, y)], fill=(100, 140, 220), width=2)
                    draw.line([(35, 0), (35, 224)], fill=(220, 80, 80), width=2)
                elif clase == "reporte_conducta":
                    # Formato con encabezado rojo/naranja de incidencia disciplinaria
                    img = Image.new("RGB", (224, 224), color=(255, 240, 240))
                    draw = ImageDraw.Draw(img)
                    draw.rectangle([10, 10, 214, 50], fill=(210, 45, 45))
                    draw.rectangle([20, 70, 204, 190], outline=(180, 40, 40), width=3)
                else:
                    # Justificante médico/escolar con recuadro verde/azul institucional
                    img = Image.new("RGB", (224, 224), color=(235, 250, 245))
                    draw = ImageDraw.Draw(img)
                    draw.rectangle([15, 15, 209, 209], outline=(30, 140, 110), width=4)
                    draw.ellipse([85, 85, 140, 140], fill=(40, 160, 130))
                
                # Añadir ligera variación aleatoria con NumPy
                arr = np.array(img, dtype=np.float32)
                ruido = np.random.normal(0, 8, arr.shape)
                arr = np.clip(arr + ruido, 0, 255).astype(np.uint8)
                Image.fromarray(arr).save(os.path.join(carpeta, f"{clase}_{i}.jpg"))

generar_dataset_escolar_sintetico()

# Cargar imágenes en arreglos NumPy
X_img, y_img = [], []
for idx, clase in enumerate(clases_visuales):
    carpeta = os.path.join(ruta_dataset, clase)
    for archivo in os.listdir(carpeta):
        if archivo.endswith((".jpg", ".png", ".jpeg")):
            img_path = os.path.join(carpeta, archivo)
            img = Image.open(img_path).convert("RGB").resize((224, 224))
            X_img.append(np.array(img, dtype=np.float32))
            y_img.append(idx)

X_img = preprocess_input(np.array(X_img))
y_img = np.array(y_img)

X_train_v, X_test_v, y_train_v, y_test_v = train_test_split(
    X_img, y_img, test_size=0.30, random_state=42, stratify=y_img
)

# Construcción de CNN con Transferencia de Aprendizaje (ResNet50)
base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model.trainable = False  # Congelar capas base preentrenadas

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(64, activation='relu')(x)
x = Dropout(0.3)(x)
salidas = Dense(len(clases_visuales), activation='softmax')(x)

modelo_visual = Model(inputs=base_model.input, outputs=salidas)
modelo_visual.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Entrenamiento rápido
modelo_visual.fit(X_train_v, y_train_v, epochs=6, batch_size=8, verbose=1, validation_data=(X_test_v, y_test_v))

# Evaluación del modelo visual (5 métricas + Curva ROC)
y_prob_v = modelo_visual.predict(X_test_v, verbose=0)
y_pred_v = np.argmax(y_prob_v, axis=1)

acc_v = accuracy_score(y_test_v, y_pred_v)
prec_v = precision_score(y_test_v, y_pred_v, average='weighted', zero_division=0)
rec_v = recall_score(y_test_v, y_pred_v, average='weighted', zero_division=0)
f1_v = f1_score(y_test_v, y_pred_v, average='weighted', zero_division=0)

print(f"\nAccuracy Visual (ResNet50):  {acc_v:.2%}")
print(f"Precision Visual (ResNet50): {prec_v:.2%}")
print(f"Recall Visual (ResNet50):    {rec_v:.2%}")
print(f"F1-Score Visual (ResNet50):  {f1_v:.2%}\n")

# Guardar Matriz de Confusión y Curva ROC Visual
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

cm_v = confusion_matrix(y_test_v, y_pred_v)
sns.heatmap(cm_v, annot=True, fmt="d", cmap="Greens", xticklabels=clases_visuales, yticklabels=clases_visuales, ax=axes[0])
axes[0].set_title("Matriz de Confusión - Evidencias Escolares (ResNet50)")
axes[0].set_xlabel("Predicción")
axes[0].set_ylabel("Valor Real")

y_test_bin_v = label_binarize(y_test_v, classes=[0, 1, 2])
for i, clase in enumerate(clases_visuales):
    fpr, tpr, _ = roc_curve(y_test_bin_v[:, i], y_prob_v[:, i])
    roc_auc = auc(fpr, tpr)
    axes[1].plot(fpr, tpr, lw=2, label=f"{clase} (AUC = {roc_auc:.2f})")

axes[1].plot([0, 1], [0, 1], 'k--', lw=1)
axes[1].set_title("Curva ROC Multiclase - Clasificador Visual (ResNet50)")
axes[1].set_xlabel("Tasa de Falsos Positivos (FPR)")
axes[1].set_ylabel("Tasa de Verdaderos Positivos (TPR)")
axes[1].legend(loc="lower right")
plt.tight_layout()
plt.savefig("roc_y_matriz_visual.png", dpi=150)
plt.close()
print("-> Gráfica guardada: roc_y_matriz_visual.png")