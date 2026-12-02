import os
import pygame
from io import BytesIO
from gtts import gTTS
from gtts.tts import gTTSError
from pathlib import Path

def generate_mp3_from_text(text: str, audio_folder_path: str, accent: str = "lat", slow: bool = False) -> str:
    ruta_audio = audio_folder_path / "gtts1.mp3"

    try:
        accents = ["es", "lat"]
        if accent in accents:
            tld = accent
        else:
            raise ValueError("El valor ingresado como 'accent' no es válido")

        tts = gTTS(text=text, lang="es", tld=tld, slow=slow)
        tts.save(ruta_audio)
        print(f"El audio fue generado y guardado exitosamente en: {ruta_audio}")
    except gTTSError as e:
        print(f"Ha ocurrido un error al crear el objeto gTTS")

    except OSError as e:
        print(f"Error al guardar el archivo de audio generado: {e}")

    except Exception as e:
        print(f"Ha ocurrido un error inesperado: {e}")

    return False


def speak_text(text:str, accent:str = "lat", slow: bool = False) -> bool:

    try:
        accents = ["es", "lat"]
        if accent in accents:
            tld = accent
        else:
            raise ValueError("El valor ingresado como 'accent' no es válido")

        if not text.strip():
            raise ValueError(f"El texto no puede estar vacio. Debe asignar un string a 'text'")

        tts = gTTS(text=text, lang="es", tld=tld, slow=slow)

        audio_en_memoria = BytesIO()

        for fragmento in tts.stream():
            audio_en_memoria.write(fragmento)

        audio_en_memoria.seek(0)

        pygame.mixer.init()

        pygame.mixer.music.load(audio_en_memoria)

        pygame.mixer.music.play()

        while pygame.mixer.music.get_busy():
            pygame.time.Clock().tick(10)

        return True

    except gTTSError as e:
        print(f"Ha ocurrido un error al crear el objeto gTTS: {e}")

    except OSError as e:
        print(f"Error al guardar el archivo de audio generado: {e}")

    except Exception as e:
        print(f"Ha ocurrido un error inesperado: {e}")

    finally:
        pygame.mixer.quit()

    return False
    

if __name__ == "__main__":
    text = "Hola, soy Alex: como estas?"
    #carpeta_base = Path(__file__).resolve().parent.parent

    #carpeta_audios = carpeta_base / "audios"

    #os.makedirs(carpeta_audios, exist_ok=True)

    #generate_mp3_from_text(text=text, audio_folder_path=carpeta_audios, accent="es", slow=True)

    speak_text(text=text, accent="es")



