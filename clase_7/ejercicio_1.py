import os
from gtts import gTTS
from gtts.tts import gTTSError
from pathlib import Path

text = "Hola, soy Alexia: en que puedo ayudarte hoy?"

carpeta_base = Path(__file__).resolve().parent.parent

carpeta_audios = carpeta_base / "audios"

os.makedirs(carpeta_audios, exist_ok=True)

ruta_audio = carpeta_audios / "gtts1.mp3"


try:
    tts = gTTS(text=text, lang="es", tld="es", slow=False)
    tts.save(ruta_audio)
    print(f"El audio fue generado y guardado exitosamente en: {ruta_audio}")


except gTTSError as e:
    print(f"Ha ocurrido un error al crear el objeto gTTS")

except OSError as e:
    print(f"Error al guardar el archivo de audio generado: {e}")

except Exception as e:
    print(f"Ha ocurrido un error inesperado: {e}")
