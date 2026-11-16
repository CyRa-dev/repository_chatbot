# Asistente Virtual Docente Basado en Reglas con NLTK
# Proyecto: Plataforma Web y App Móvil de Gestión Escolar


import re
import random
import unicodedata
import pandas as pd
from nltk.tokenize import RegexpTokenizer
from nltk.stem import SnowballStemmer

# Configuración de visualización para la terminal de VS Code
pd.set_option('display.max_columns', None)
pd.set_option('display.max_colwidth', 60)
pd.set_option('display.width', 1000)


# 1. Configuración inicial de herramientas NLP


tokenizer = RegexpTokenizer(r'\w+')
stemmer = SnowballStemmer("spanish")

def normalizar_texto(texto):
    """
    Convierte el texto a minúsculas, elimina acentos y caracteres especiales.
    """
    texto = texto.lower()
    texto = unicodedata.normalize("NFD", texto)
    texto = texto.encode("ascii", "ignore").decode("utf-8")
    texto = re.sub(r"[^a-zñ0-9\s]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto

def tokenizar_y_stem(texto):
    """
    Tokeniza el texto y aplica stemming para reducir variaciones morfológicas.
    """
    texto = normalizar_texto(texto)
    tokens = tokenizer.tokenize(texto)
    stems = [stemmer.stem(token) for token in tokens]
    return tokens, stems


# 2. Definición de intenciones del asistente escolar

intenciones = {
    "saludo": {
        "ejemplos": [
            "hola",
            "buenos dias",
            "buenas tardes",
            "buenas noches",
            "saludos cordiales",
            "iniciar asistente"
        ],
        "respuestas": [
            "¡Hola, colega! Soy tu asistente escolar Teachyr4. Puedo apoyarte a registrar tareas, anotar indisciplinas, ver estadísticas o resolver dudas de la app.",
            "¡Buen días! Con gusto te ayudo. ¿Deseas capturar una incidencia, revisar estadísticas del grupo o necesitas soporte con la plataforma?"
        ]
    },
    "registrar_incidencia": {
        "ejemplos": [
            "registrar falta tarea",
            "anotar indisciplina alumno",
            "capturar reporte mala conducta",
            "incumplimiento trabajo clase",
            "guardar incidencia expediente",
            "reportar alumno platicando"
        ],
        "respuestas": [
            "Entendido. He preparado el registro en el módulo de {servicio}. Por favor confirma el nombre y grupo del alumno para guardarlo.",
            "Perfecto, se ha abierto una ficha rápida de {servicio}. Indica el nombre del estudiante para actualizar su expediente escolar."
        ]
    },
    "consultar_estadisticas": {
        "ejemplos": [
            "ver estadisticas grupales",
            "consultar promedio general",
            "mostrar graficas rendimiento",
            "porcentaje entregas mensuales",
            "revisar metricas aprovechamiento",
            "historial acumulado trimestre"
        ],
        "respuestas": [
            "Consultando el panel de {servicio}... Las gráficas actualizadas del grupo ya están listas para visualizarse en tu pantalla principal.",
            "Aquí tienes el resumen de {servicio}: el 85% del grupo se mantiene al corriente y se detectan 3 alumnos que requieren seguimiento."
        ]
    },
    "soporte_plataforma": {
        "ejemplos": [
            "falla aplicacion movil",
            "error pagina web",
            "exportar archivo pdf",
            "problema iniciar sesion cuenta",
            "soporte tecnico plataforma",
            "configurar perfil docente"
        ],
        "respuestas": [
            "Para resolver el detalle con {servicio}, dirígete al menú 'Herramientas Docentes' en la esquina superior derecha y selecciona 'Sincronizar'.",
            "Con gusto te oriento sobre {servicio}. Verifica tu conexión o utiliza el botón 'Exportar/Ayuda' dentro del panel principal de la web."
        ]
    },
    "despedida": {
        "ejemplos": [
            "muchas gracias",
            "hasta luego",
            "adios asistente",
            "nos vemos pronto",
            "finalizar conversacion",
            "excelente apoyo"
        ],
        "respuestas": [
            "¡Con mucho gusto, profesor(a)! Que tengas una excelente jornada frente a grupo.",
            "Gracias por utilizar el asistente de gestión escolar. ¡Hasta pronto!"
        ]
    }
}


# 3. Preparación de vocabulario por intención

def construir_vocabulario_intenciones(intenciones):
    """
    Construye una representación basada en stems para cada intención.
    """
    vocabulario = {}

    for nombre_intencion, datos in intenciones.items():
        stems_intencion = []

        for ejemplo in datos["ejemplos"]:
            _, stems = tokenizar_y_stem(ejemplo)
            stems_intencion.extend(stems)

        vocabulario[nombre_intencion] = set(stems_intencion)

    return vocabulario

vocabulario_intenciones = construir_vocabulario_intenciones(intenciones)


# 4. Detección de intención

def detectar_intencion(mensaje):
    """
    Detecta la intención comparando stems del mensaje con el vocabulario
    de cada intención. Devuelve intención y puntuación.
    """
    _, stems_mensaje = tokenizar_y_stem(mensaje)
    stems_mensaje = set(stems_mensaje)

    puntajes = {}

    for intencion, stems_intencion in vocabulario_intenciones.items():
        coincidencias = stems_mensaje.intersection(stems_intencion)
        puntajes[intencion] = len(coincidencias)

    mejor_intencion = max(puntajes, key=puntajes.get)
    mejor_puntaje = puntajes[mejor_intencion]

    if mejor_puntaje == 0:
        return "desconocida", 0

    return mejor_intencion, mejor_puntaje


# 5. Detección básica de entidades escolares

catalogo_servicios = {
    "tareas y trabajos": ["tarea", "tareas", "trabajo", "trabajos", "proyecto", "entregas"],
    "indisciplina y conducta": ["indisciplina", "conducta", "reporte", "platicando", "incidencia"],
    "estadisticas y promedios": ["estadisticas", "promedio", "graficas", "porcentaje", "metricas", "rendimiento"],
    "soporte de cuenta y archivos": ["pdf", "archivo", "web", "aplicacion", "sesion", "cuenta", "perfil"]
}

def detectar_entidades(mensaje):
    """
    Detecta entidades básicas mediante diccionario de términos escolares.
    """
    texto = normalizar_texto(mensaje)
    entidades = {}

    for entidad, palabras_clave in catalogo_servicios.items():
        for palabra in palabras_clave:
            if palabra in texto:
                entidades["servicio"] = entidad
                return entidades

    entidades["servicio"] = "gestión general"
    return entidades


# 6. Generación de respuesta

def generar_respuesta(mensaje):
    """
    Genera una respuesta considerando intención y entidades detectadas.
    """
    intencion, puntaje = detectar_intencion(mensaje)
    entidades = detectar_entidades(mensaje)

    if intencion == "desconocida":
        return {
            "intencion": intencion,
            "puntaje": puntaje,
            "entidades": entidades,
            "respuesta": (
                "Disculpa, no logré identificar tu solicitud. "
                "Recuerda que puedo ayudarte con el registro de tareas, reportes de indisciplina, "
                "consulta de estadísticas grupales o soporte de la web y app."
            )
        }

    plantilla = random.choice(intenciones[intencion]["respuestas"])
    respuesta = plantilla.format(**entidades)

    return {
        "intencion": intencion,
        "puntaje": puntaje,
        "entidades": entidades,
        "respuesta": respuesta
    }


# 7. Prueba interactiva del chatbot en consola


def iniciar_chatbot():
    """
    Ejecuta el chatbot en modo interactivo desde la terminal de VS Code.
    """
    historial = []

    
    print("ASISTENTE VIRTUAL DE GESTIÓN DOCENTE (WEB / APP)")
        

    while True:
        mensaje_usuario = input("Docente: ")

        if normalizar_texto(mensaje_usuario) == "salir":
            print("Chatbot: ¡Sesión finalizada! Guardando historial de conversación...\n")
            break

        resultado = generar_respuesta(mensaje_usuario)

        historial.append({
            "mensaje_usuario": mensaje_usuario,
            "intencion_detectada": resultado["intencion"],
            "puntaje": resultado["puntaje"],
            "entidad": resultado["entidades"]["servicio"],
            "respuesta": resultado["respuesta"]
        })

        print(f"Chatbot: {resultado['respuesta']}\n")

    return pd.DataFrame(historial)


# 8. Evaluación funcional mediante 10 conversaciones distintas


def evaluar_chatbot():
    casos_prueba = [
        {"mensaje": "hola buenas tardes", "intencion_esperada": "saludo"},
        {"mensaje": "buenos dias iniciar asistente", "intencion_esperada": "saludo"},
        {"mensaje": "quiero registrar una falta de tarea", "intencion_esperada": "registrar_incidencia"},
        {"mensaje": "necesito anotar una indisciplina a un alumno", "intencion_esperada": "registrar_incidencia"},
        {"mensaje": "capturar un reporte por mala conducta en clase", "intencion_esperada": "registrar_incidencia"},
        {"mensaje": "quiero ver las estadisticas grupales", "intencion_esperada": "consultar_estadisticas"},
        {"mensaje": "consultar el promedio general y porcentaje de entregas", "intencion_esperada": "consultar_estadisticas"},
        {"mensaje": "tengo un error en la pagina web al exportar el archivo pdf", "intencion_esperada": "soporte_plataforma"},
        {"mensaje": "solicito soporte tecnico porque falla la aplicacion movil", "intencion_esperada": "soporte_plataforma"},
        {"mensaje": "muchas gracias hasta luego", "intencion_esperada": "despedida"},
        {"mensaje": "a que hora tocan el timbre del receso", "intencion_esperada": "desconocida"}
    ]

    resultados = []

    for caso in casos_prueba:
        resultado = generar_respuesta(caso["mensaje"])
        resultados.append({
            "mensaje": caso["mensaje"],
            "intencion_esperada": caso["intencion_esperada"],
            "intencion_detectada": resultado["intencion"],
            "entidad_detectada": resultado["entidades"]["servicio"],
            "correcto": caso["intencion_esperada"] == resultado["intencion"],
            "respuesta": resultado["respuesta"]
        })

    df_resultados = pd.DataFrame(resultados)
    precision = df_resultados["correcto"].mean()
    tasa_fallback = (df_resultados["intencion_detectada"] == "desconocida").mean()

    print("============================================================")
    print("RESULTADOS DE EVALUACIÓN FUNCIONAL")
    print("============================================================")
    print(f"Total de pruebas ejecutadas: {len(df_resultados)}")
    print(f"Precisión de intención:      {precision:.2%}")
    print(f"Tasa de fallback:            {tasa_fallback:.2%}\n")
    print(df_resultados[["mensaje", "intencion_esperada", "intencion_detectada", "entidad_detectada", "correcto"]])

if __name__ == "__main__":
    df_historial = iniciar_chatbot()
    if not df_historial.empty:
        print("HISTORIAL DE LA SESIÓN INTERACTIVA:")
        print(df_historial[["mensaje_usuario", "intencion_detectada", "puntaje", "entidad"]])
        print("\n")
    evaluar_chatbot()