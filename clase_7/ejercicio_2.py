from io import BytesIO
from gtts import gTTS
import pygame

text = "Hola, este audio se reproduce desde la memoria"
tts = gTTS(text=text, lang="es", tld="es", slow=False)

audio_en_memoria = BytesIO()

for fragmento in tts.stream():
    audio_en_memoria.write(fragmento)

audio_en_memoria.seek(0)

pygame.mixer.init()

pygame.mixer.music.load(audio_en_memoria)

pygame.mixer.music.play()

while pygame.mixer.music.get_busy():
    pygame.time.Clock().tick(10)

