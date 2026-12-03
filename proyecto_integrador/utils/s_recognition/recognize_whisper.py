from collections import deque
import numpy as np
import sounddevice as sd
import whisper

MODELO_WHISPER = whisper.load_model("base")

def speech_to_text_whisper(
    silence_threshold: float = 0.015,
    silence_duration: float = 1.5,
    max_duration: float = 15.0,
    samplerate: int = 16000,
    device: int | str | None = None,
    debug: bool = False,
) -> str:
    chunk_duration = 0.1  # Analizar bloques de 100 ms
    chunk_samples = int(samplerate * chunk_duration)
    max_chunks = int(max_duration / chunk_duration)
    silence_chunks_needed = int(silence_duration / chunk_duration)

    audio_chunks = []
    pre_roll = deque(maxlen=3)  # 300 ms previos al inicio del habla
    silent_chunks = 0
    started_speaking = False

    print("Escuchando... (habla ahora)")

    try:
        with sd.InputStream(
            samplerate=samplerate, channels=1, dtype="float32", device=device
        ) as stream:
            # Calibrar ruido de fondo (primeros 0.5 s) para adaptar el umbral
            # a micrófonos de bajo volumen.
            noise = [
                np.sqrt(np.mean(stream.read(chunk_samples)[0].flatten() ** 2))
                for _ in range(5)
            ]
            threshold = min(silence_threshold, max(float(np.mean(noise)) * 4, 0.002))
            if debug:
                print(f"umbral calibrado={threshold:.4f}")

            for _ in range(max_chunks):
                data, _ = stream.read(chunk_samples)
                chunk = data.flatten()

                # Calcular el volumen (amplitud RMS) del bloque actual
                volume = np.sqrt(np.mean(chunk**2))
                if debug:
                    print(f"vol={volume:.4f} {'#' * int(volume * 400)}")

                if volume > threshold:
                    if not started_speaking:
                        audio_chunks.extend(pre_roll)
                    started_speaking = True
                    silent_chunks = 0
                    audio_chunks.append(chunk)
                elif not started_speaking:
                    pre_roll.append(chunk)
                elif started_speaking:
                    silent_chunks += 1
                    audio_chunks.append(chunk)
                    # Si superó el tiempo de silencio tras haber hablado, detenemos
                    if silent_chunks >= silence_chunks_needed:
                        break

        if not audio_chunks:
            print("[aviso] No se detectó voz.")
            return ""

        print("Procesando audio con Whisper...")
        # Unir todos los bloques en un único array 1D de float32
        audio_completo = np.concatenate(audio_chunks)
        # Normalizar volumen: micrófonos con poca ganancia dan audio casi inaudible
        pico = np.max(np.abs(audio_completo))
        if pico > 0:
            audio_completo = audio_completo * (0.9 / pico)

        resultado = MODELO_WHISPER.transcribe(
            audio_completo,
            fp16=False,  # Necesario en CPU para evitar advertencias/errores
            language="es",
            task="transcribe",
        )

        texto = resultado.get("text", "").strip()
        print(f"[aviso] Texto reconocido: {texto}")
        return texto

    except Exception as e:
        print(f"[error] Error en Whisper STT: {e}")
        return ""


if __name__ == "__main__":
    import sys
    args = [a for a in sys.argv[1:] if a != "--debug"]
    dev = int(args[0]) if args else None
    frase = speech_to_text_whisper(device=dev, debug="--debug" in sys.argv)
    print(f"Resultado final: '{frase}'")

    
