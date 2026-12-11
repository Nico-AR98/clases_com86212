import asyncio
import json
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from ai_models.gemini_assistant import create_gemini_chat, get_gemini_response
from tools.customer_tools import (
    buscar_cliente_por_email,
    calcular_reintegro as _calcular_reintegro,
    crear_interaccion,
    obtener_estado_de_cuenta as _obtener_estado_de_cuenta,
    resetear_contrasena as _resetear_contrasena,
)
from utils.emotion_analysis import analyze_emotion
from utils.rag.knowledge_base import KnowledgeBase
from utils.s_recognition.recognize_google import transcribe_audio
from utils.tts.piper import synthesize_speech

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
ASSISTANT_NAME = os.getenv("ASSISTANT_NAME", "Alexia")
SALIDAS = ["salir", "exit"]

MENSAJE_DESPEDIDA = "¡Muchas gracias por contactarte con nosotros! Fue un gusto poder ayudarte."
MENSAJE_ERROR_LLM = (
    "En este momento estoy experimentando problemas con nuestro sistema de atención "
    "al cliente, por favor, intentalo nuevamente más tarde. Te pido disculpas por "
    "las molestias ocasionadas."
)

MARCADOR_CONSULTA = "CONSULTA DEL CLIENTE:"
RAG_K = int(os.getenv("RAG_K", "3"))

# Este agente usa su propio prompt (con las instrucciones de RAG), no el SYSTEM_ROLE_PATH genérico.
RAG_SYSTEM_ROLE_PATH = "prompts/asistente_atencion_cliente_rag.txt"

# Etapas de la conversación (reemplazan al flujo lineal de main() de la versión de consola)
IDENTIFICACION, CHAT, ENCUESTA, FINALIZADA = "identificacion", "chat", "encuesta", "finalizada"


def load_system_role():
    path = BASE_DIR / RAG_SYSTEM_ROLE_PATH

    if not path.is_file():
        raise FileNotFoundError(f"No se encontro el archivo en {path}")

    system_role = path.read_text(encoding="utf-8").strip()

    if not system_role:
        raise ValueError(f"El archivo de prompt vacion {path}")

    return system_role


def run_async(coro):
    """Ejecuta una corrutina desde el código síncrono de Streamlit."""
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


@st.cache_resource(show_spinner="Indexando base de conocimiento...")
def get_knowledge_base() -> KnowledgeBase:
    """Indexa la base una sola vez por proceso (no en cada rerun de Streamlit)."""
    kb = KnowledgeBase()
    run_async(kb.index())
    return kb


async def construir_prompt_con_contexto(kb: KnowledgeBase, consulta: str) -> str:
    """Recupera los fragmentos relevantes y arma el mensaje que se le envía al LLM."""
    contexto = await kb.retrieve_context(consulta, k=RAG_K)
    if not contexto:
        contexto = "(No se encontró información relacionada en la base de conocimiento.)"
    return (
        "CONTEXTO RECUPERADO (políticas de Telenova):\n"
        f"{contexto}\n\n"
        f"{MARCADOR_CONSULTA}\n{consulta}"
    )


def build_customer_tools(customer_id: int, estado: dict) -> list:

    async def obtener_estado_de_cuenta() -> dict:
        """Consulta el saldo (estado de cuenta) del cliente ya identificado.

        Returns:
            dict: balance (el saldo, puede ser negativo) y balance_status
                ('a_favor', 'debe' o 'al_dia').
        """
        return await _obtener_estado_de_cuenta(customer_id)

    async def calcular_reintegro(dias_sin_servicio: int, indice_malestar: float) -> dict:
        """Calcula y registra el reintegro que le corresponde al cliente por días sin servicio.

        Args:
            dias_sin_servicio: Cantidad de días que el cliente estuvo sin servicio.
            indice_malestar: Índice de insatisfacción del cliente, de 1.0
                (cliente tranquilo) a 2.0 (cliente muy molesto), estimado
                según la forma en que se expresa el cliente.

        Returns:
            dict: Detalle del cálculo y el reembolso creado.
        """
        return await _calcular_reintegro(customer_id, dias_sin_servicio, indice_malestar)

    async def resetear_contrasena() -> dict:
        """Resetea la contraseña del cliente ya identificado y envía el mail con el enlace.

        Returns:
            dict: Confirmación del envío y el enlace de reseteo.
        """
        return await _resetear_contrasena(customer_id)

    def finalizar_conversacion() -> str:
        """Cierra la atención cuando el cliente ya no tiene más consultas.

        Usar esta herramienta apenas el cliente deje en claro que no necesita
        nada más (por ejemplo: "no, nada más", "eso sería todo", "listo,
        gracias"). No usarla mientras el cliente siga haciendo consultas o
        mientras no haya quedado claro que terminó.

        Returns:
            str: El mensaje de despedida que se le muestra al cliente.
        """
        estado["finalizada"] = True  # la interfaz muestra la despedida al terminar el turno
        return MENSAJE_DESPEDIDA

    return [
        obtener_estado_de_cuenta,
        calcular_reintegro,
        resetear_contrasena,
        finalizar_conversacion,
    ]


def extraer_transcripcion(chat) -> str:
    """Arma la transcripción cliente/asistente a partir del historial de Gemini."""
    roles = {"user": "Cliente", "model": "Asistente"}
    lineas = []
    for content in chat.get_history():
        texto = "".join(part.text for part in (content.parts or []) if part.text)
        if texto:
            # el contexto RAG es interno: en la transcripción solo va lo que dijo el cliente
            texto = texto.split(MARCADOR_CONSULTA, 1)[-1].strip()
            lineas.append(f"{roles.get(content.role, content.role)}: {texto}")
    return "\n".join(lineas)


# ------------------------------------------------------------------ estado
def agregar_mensaje(role: str, content: str) -> None:
    audio = None
    if role == "assistant" and st.session_state.get("voz", True):
        audio = synthesize_speech(content)
    st.session_state.messages.append({"role": role, "content": content, "audio": audio})


def nueva_conversacion() -> None:
    """Reinicia todo el estado: equivale a volver a ejecutar main() desde cero."""
    st.session_state.etapa = IDENTIFICACION
    st.session_state.messages = []
    st.session_state.cliente = None
    st.session_state.chat = None
    st.session_state.tools = None
    st.session_state.estado = None
    st.session_state.sentimiento_inicial = None
    st.session_state.resultado_guardado = None
    agregar_mensaje(
        "assistant",
        f"¡Hola! Soy {ASSISTANT_NAME}. Estoy aquí para ayudarte. "
        "Para empezar, escribí tu correo electrónico.",
    )


def identificar(email: str) -> None:
    try:
        cliente = run_async(buscar_cliente_por_email(email))
    except Exception as e:
        print(f"[aviso] Error al consultar customer_api: {e}")
        agregar_mensaje("assistant", MENSAJE_ERROR_LLM)
        st.session_state.etapa = FINALIZADA
        return

    if cliente is None:
        agregar_mensaje("assistant", f"No encontré ningún cliente con el correo {email}. Probá de nuevo.")
        return

    st.session_state.cliente = cliente
    st.session_state.etapa = CHAT
    agregar_mensaje(
        "assistant",
        f"¡Qué alegría atenderte, {cliente.get('first_name', '')}! Contame en qué te puedo ayudar.",
    )


def crear_chat_si_hace_falta(primera_consulta: str) -> None:
    """El chat se crea con el primer mensaje: el prompt incluye la emoción inicial."""
    if st.session_state.chat is not None:
        return

    sentimiento = analyze_emotion(primera_consulta)
    print(
        f"[info] Estado emocional inicial detectado: {sentimiento['emocion']} "
        f"(confianza {sentimiento['confianza']})"
    )
    system_role = (
        f"{load_system_role()}\n\n"
        "[Contexto interno sobre este cliente, no es un mensaje suyo: su estado "
        f"emocional inicial parece ser '{sentimiento['emocion']}' "
        f"(confianza {sentimiento['confianza']}). Tenelo en cuenta para "
        "el tono de tu respuesta.]"
    )
    estado = {"finalizada": False}
    tools = build_customer_tools(st.session_state.cliente["id"], estado)

    st.session_state.sentimiento_inicial = sentimiento
    st.session_state.estado = estado
    st.session_state.tools = tools
    st.session_state.chat = create_gemini_chat(system_role=system_role, tools=tools)


def responder(consulta: str) -> None:
    if consulta.lower() in SALIDAS:  # vía de escape manual
        agregar_mensaje("assistant", MENSAJE_DESPEDIDA)
        st.session_state.etapa = ENCUESTA
        return

    try:
        crear_chat_si_hace_falta(consulta)
        kb = get_knowledge_base()
        respuesta = run_async(
            get_gemini_response(
                system_role="",
                prompt=run_async(construir_prompt_con_contexto(kb, consulta)),
                chat=st.session_state.chat,
                tools=st.session_state.tools,
            )
        )
        # get_gemini_response no lanza: devuelve el error como texto. Lo convertimos en excepción.
        if respuesta and respuesta.startswith("Error al obtener la respuesta de Gemini"):
            raise RuntimeError(respuesta)
    except Exception as e:
        print(f"[aviso] Error al obtener la respuesta del LLM: {e}")
        agregar_mensaje("assistant", MENSAJE_ERROR_LLM)
        st.session_state.etapa = FINALIZADA  # sin encuesta ni registro, como en consola
        return

    if st.session_state.estado["finalizada"]:
        agregar_mensaje("assistant", MENSAJE_DESPEDIDA)
        st.session_state.etapa = ENCUESTA
    else:
        agregar_mensaje("assistant", respuesta)


def guardar_interaccion(encuesta: dict | None) -> None:
    sentimiento_final = None
    if encuesta and encuesta.get("comentario"):
        sentimiento_final = analyze_emotion(encuesta["comentario"])

    content = {
        "sentimiento_inicial": st.session_state.sentimiento_inicial,
        "contenido": extraer_transcripcion(st.session_state.chat),
        "encuesta": encuesta,
        "sentimiento_final": sentimiento_final,
    }
    try:
        run_async(
            crear_interaccion(
                st.session_state.cliente["id"],
                content=json.dumps(content, ensure_ascii=False),
            )
        )
        print("[aviso] La interacción se guardo correctamente.")
        st.session_state.resultado_guardado = "ok"
    except Exception as e:
        print(f"[aviso] No se pudo registrar la interacción en customer_api: {e}")
        st.session_state.resultado_guardado = "error"
    st.session_state.etapa = FINALIZADA


# ------------------------------------------------------------------ UI
def leer_entrada(entrada, acepta_audio: bool) -> str | None:
    """Devuelve el texto de la entrada; si viene audio, lo transcribe."""
    if entrada is None:
        return None
    if isinstance(entrada, str):  # sin accept_audio, chat_input devuelve un str
        return entrada.strip() or None
    if entrada.audio:
        with st.spinner("Transcribiendo audio..."):
            texto = transcribe_audio(entrada.audio.getvalue()).strip()
        if not texto:
            st.warning("No se pudo entender el audio, probá de nuevo o escribilo.")
        return texto or None
    return (entrada.text or "").strip() or None


def mostrar_encuesta() -> None:
    """Encuesta solo por texto (formulario): sin voz, como en la versión de consola."""
    st.subheader("Encuesta de calidad")
    st.caption("Es opcional y solo toma unos segundos.")
    with st.form("encuesta"):
        amabilidad = st.slider("¿Qué tan amable fue la atención?", 1, 5, 5)
        resolucion = st.slider("¿Qué tan bien se resolvió tu consulta?", 1, 5, 5)
        comentario = st.text_area("¿Querés dejar algún comentario adicional?")
        enviar = st.form_submit_button("Enviar encuesta")
        omitir = st.form_submit_button("Omitir")

    if enviar:
        guardar_interaccion(
            {
                "amabilidad": amabilidad,
                "resolución": resolucion,
                "comentario": comentario.strip() or None,
            }
        )
        st.rerun()
    if omitir:
        guardar_interaccion(None)
        st.rerun()


st.set_page_config(page_title=ASSISTANT_NAME, page_icon="👩")
st.title(f"👩 {ASSISTANT_NAME}")

with st.sidebar:
    st.header("Acciones")
    st.session_state.voz = st.toggle("Responder con voz", value=True)
    if st.button("Nueva conversación"):
        nueva_conversacion()
        st.rerun()

if "etapa" not in st.session_state:
    nueva_conversacion()

ultimo = len(st.session_state.messages) - 1
for i, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["audio"]:
            st.audio(message["audio"], format="audio/wav", autoplay=(i == ultimo))

etapa = st.session_state.etapa

if etapa == ENCUESTA:
    mostrar_encuesta()

elif etapa == FINALIZADA:
    if st.session_state.resultado_guardado == "ok":
        st.success("¡Gracias por tu tiempo! Que tengas un buen día.")
    elif st.session_state.resultado_guardado == "error":
        st.warning("La conversación terminó, pero no se pudo registrar la interacción.")
    st.info("La conversación finalizó. Usá «Nueva conversación» para empezar otra.")

else:
    en_chat = etapa == CHAT
    placeholder = "Escribí tu consulta o grabá un audio" if en_chat else "Escribí tu correo electrónico"
    entrada = st.chat_input(placeholder, accept_audio=en_chat)
    texto = leer_entrada(entrada, acepta_audio=en_chat)

    if texto:
        agregar_mensaje("user", texto)
        if en_chat:
            with st.spinner("Procesando..."):
                responder(texto)
        else:
            identificar(texto)
        st.rerun()