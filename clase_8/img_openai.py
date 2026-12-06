import os, base64
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("API_KEY_OPENAI")
MODEL = os.getenv("MODEL_IMAGE_OPENAI", "gpt-image-1")

IMAGES_DIR = Path(__file__).parent / "images"
IMAGES_DIR.mkdir(exist_ok=True)

client = OpenAI(api_key=API_KEY)

result = client.images.generate(
    model=MODEL,
    prompt="Generate an image of gray cat hugging an other with red scarf"
)

output_path = IMAGES_DIR / "other.png"

with open(output_path, "wb") as f:
    f.write(base64.b64decode(result.data[0].b64_json))

print(f"Imagen guardada en {output_path}")
