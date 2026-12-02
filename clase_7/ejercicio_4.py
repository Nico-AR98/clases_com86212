import wave
import os
from io import BytesIO
from pathlib import Path

import pygame
from dotenv import load_dotenv
from piper.voice import PiperVoice

BASE_DIR = Path(__file__).resolve().parents[1]

load_dotenv(BASE_DIR / ".env")

def speak_text(text:str) -> bool:
    sources_env = os.getenv("PIPER_SOURCES_FOLDER")
    piper_sources_folder = BASE_DIR / sources_env
    piper_voice = os.getenv("PIPER_VOICE", "es_AR-daniela-medium")

    model_path = piper_sources_folder / f"{piper_voice}.onnx"
    config_path = piper_sources_folder / f"{piper_voice}.onnx.json"

    for resource in (model_path, config_path):
        if not resource.is_file():
            print(f"No se encuentra el recurso de Piper: {resource}")
            return False

    try:
        voice = PiperVoice.load(model_path)

        buffer_wav = BytesIO()
        with wave.open(buffer_wav, "wb") as wav_file:
            voice.synthesize_wav(text, wav_file)

        buffer_wav.seek(0)
        pygame.mixer.init()
        pygame.mixer.music.load(buffer_wav)
        pygame.mixer.music.play()

        while pygame.mixer.music.get_busy():
            pygame.time.Clock().tick(10)

        return True
    
    except Exception as e:
        print(f"[error] Ha ocurrido un error inesperado al intentar ejecutar speak_text de Piper TTS: {e}")
        return False

    finally:
        pygame.mixer.quit()

if __name__ == "__main__":
    speak_text("Hola! Soy Alexia. Soy tu asistente virtual. ¿En qué puedo ayudarte hoy?")