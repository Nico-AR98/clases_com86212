import os
from openai import OpenAI
from moviepy import ImageClip, concatenate_videoclips
import base64
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("API_KEY_OPENAI")
MODEL_VIDEO = os.getenv("MODEL_OPENAI_VIDEO")
MODEL_IMAGEN = "gpt-4.1"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGES_DIR = os.path.join(BASE_DIR, "images")
VIDEO_DIR = os.path.join(BASE_DIR, "videos")

os.makedirs(IMAGES_DIR, exist_ok=True)
os.makedirs(VIDEO_DIR, exist_ok=True)

client = OpenAI(api_key=API_KEY)

prompts = [
    "Medium resolution, standard definition. A ginger tabby cat and a tiny brown mouse cautiously sniffing each other on a bright green park lawn. Soft natural sunlight. Slow camera pan from left to right. Peaceful and playful atmosphere, highly detailed subjects.",
    "Medium resolution, standard definition. A tiny brown mouse playfully running through the tall green grass while a happy ginger cat gently chases it. The cat has a joyful expression. Dynamic tracking shot following the animals. Bright daylight, flying leaves in the background.",
    "Medium resolution, standard definition. A ginger tabby cat rolling on its back on the park grass, playfully batting its paws in the air at the little brown mouse jumping around it. Both animals look energetic and friendly. Static camera angle, joyful and comical mood.",
    "Medium resolution, standard definition. The ginger cat and the brown mouse sitting side-by-side on a wooden park bench, peacefully watching the sunset together. Warm golden hour lighting. Slow zoom out. Heartwarming and calm cinematic feel."
]

duracion_por_imagen = 3

imagenes = []

for i, prompt in enumerate(prompts):
    print(f"{i} ...", sep="")
    response = client.responses.create(
        model=MODEL_IMAGEN,
        input=prompt,
        tools=[{"type": "image_generation"}],
        tool_choice = {"type": "image_generation"}
    )

    image_data = [
        output.result 
        for output in response.output 
        if output.type == "image_generation_call"
    ]

    filename = os.path.join(IMAGES_DIR, f"frame_{i}.png")

    if not image_data:
        tipos = [o.type for o in response.output]
        raise RuntimeError(
            f"El modelos no generó la imágen para el prompt {i}."
            f"Estado: {response.status}"
            f"Error: {response.error}"
            f"outputs: {tipos}"
        )

    with open(filename, "wb") as f:
        f.write(base64.b64decode(image_data[0]))

    imagenes.append(filename)


print("\n2. Creando los clips")
clips = []

for img_path in imagenes:
    print(f"{img_path}...")
    clip = ImageClip(img_path).with_duration(duracion_por_imagen)
    clips.append(clip)

print("\n3. Concatenando clips")
video = concatenate_videoclips(clips, method="compose")

print("\n4. Guardando video")
video.write_videofile(
    os.path.join(VIDEO_DIR, "video_openai.mp4"),
    fps=24
)

print("Video generado!")


