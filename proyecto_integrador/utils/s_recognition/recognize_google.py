from io import BytesIO
import speech_recognition as sr

def speech_to_text():
    r = sr.Recognizer()

    with sr.Microphone() as source:
        print("Ajustando el ruido ambiental")
        r.adjust_for_ambient_noise(source)
        print("Listo! Podes hablar")
        r.pause_threshold = 2

        audio = r.listen(source)

    try:
        texto = r.recognize_google(audio, language="es-ES")
        print(f"[aviso] Texto reconocido: {texto}")
        return texto

    except Exception as e:
        print(f"Ha ocurrido un error: {e}")
        return ""



def transcribe_audio(audio_bytes: bytes) -> str:
    """Transcribe un audio WAV en memoria (el que entrega st.chat_input) con Google STT."""
    r = sr.Recognizer()
    try:
        with sr.AudioFile(BytesIO(audio_bytes)) as source:
            audio = r.record(source)
        return r.recognize_google(audio, language="es-ES")
    except Exception as e:
        print(f"[aviso] No se pudo transcribir el audio: {e}")
        return ""


if __name__ == "__main__":
    speech_to_text()