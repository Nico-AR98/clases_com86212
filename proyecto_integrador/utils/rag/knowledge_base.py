import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from ollama import AsyncClient

load_dotenv()

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_KNOWLEDGE_PATH = BASE_DIR / "knowledge_base" / "politicas_empresa.txt"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 80

MIN_SCORE = float(os.getenv("RAG_MIN_SCORE", "0.0"))

def _is_debug_enabled() -> bool:
    return os.getenv("RAG_DEBUG", "1").lower() not in ("0", "false", "no")


@dataclass
class Chunk:
    text: str
    score: float


def _sliding_windows(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Sliding window of ~chunk_size characters with overlap.

    The end of each window is moved back to the last space so words are not cut
    in half, and the overlap prevents an idea from being split right at the
    boundary between two chunks.
    """
    windows = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            last_space = text.rfind(" ", start, end)
            if last_space > start:
                end = last_space
        windows.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
        next_space = text.find(" ", start, end)  # start at the beginning of a word
        if next_space != -1:
            start = next_space + 1
    return [w for w in windows if w]


def split_into_chunks(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split the document into chunks of up to chunk_size characters.

    The document is written in sections (title + paragraph) separated by a blank
    line. We respect those boundaries: each section is one chunk, so a chunk
    covers a single topic and its embedding is more precise. Only sections longer
    than chunk_size are split with a sliding window with overlap, repeating the
    title in each part so no context is lost.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap debe ser menor que chunk_size")

    chunks = []
    for section in re.split(r"\n\s*\n", text): #divide el texto en bloques separados por líneas en blanco
        lines = [line.strip() for line in section.strip().splitlines() if line.strip()]
        if not lines or (len(lines) == 1 and len(lines[0]) < 100): # Si no hay lineas o si hay una sola linea de menos de 100 caracteres de longitud
            continue  # standalone line (e.g. the document title): adds no information , no lo tengo en cuenta
        section_text = " ".join(lines)

        if len(section_text) <= chunk_size: #Si la longitud de la sección es menor o igual a la longitud del chunk
            chunks.append(section_text) #añado la sección al listado de chunks
            continue

        title = lines[0] if len(lines) > 1 and lines[0].isupper() else "" # Guardo el titulo si la sección tiene más de una linea y la primera linea esta en mayúsculas
        body = " ".join(lines[1:]) if title else section_text # El cuerpo no incluye al título
        # the title takes up space within the maximum size
        for window in _sliding_windows(body, chunk_size - len(title) - 1, overlap): 
            chunks.append(f"{title} {window}".strip())
    return chunks


class KnowledgeBase:
    def __init__(self, path: Path = DEFAULT_KNOWLEDGE_PATH):
        self.path = Path(path)
        self.embed_model = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
        self.host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        self.chunks: list[str] = []
        self.vectors: np.ndarray | None = None  # matrix (n_chunks, dim), normalized

    async def _embed(self, texts: list[str], prefix: str) -> np.ndarray:
        # nomic-embed-text was trained with task prefixes: "search_document: "
        # for the texts to index and "search_query: " for the queries.
        # a client per call: it is bound to the event loop that uses it, and
        # Streamlit runs each request in a new loop
        client = AsyncClient(host=self.host)
        response = await client.embed(
            model=self.embed_model, input=[prefix + t for t in texts]
        )
        vectors = np.array(response["embeddings"], dtype=np.float32)
        # normalize so the dot product equals the cosine similarity
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    async def index(self) -> None:
        """Ingestion: read the document, split it and generate the embeddings."""
        if not self.path.is_file():
            raise FileNotFoundError(f"No se encontró la base de conocimiento en {self.path}")

        self.chunks = split_into_chunks(self.path.read_text(encoding="utf-8"))
        if not self.chunks:
            raise ValueError(f"La base de conocimiento {self.path} está vacía")

        self.vectors = await self._embed(self.chunks, "search_document: ")
        print(f"[rag] Base indexada: {len(self.chunks)} fragmentos ({self.embed_model}).")

    async def search(self, query: str, k: int = 2) -> list[Chunk]:
        """Return the k chunks most similar to the query, with their score."""
        if self.vectors is None:
            raise RuntimeError("La base no está indexada: llamá primero a index().")

        query_vector = (await self._embed([query], "search_query: "))[0]
        scores = self.vectors @ query_vector
        best = np.argsort(scores)[::-1][:k]
        return [Chunk(self.chunks[i], float(scores[i])) for i in best]

    async def retrieve_context(self, query: str, k: int = 2) -> str:
        """Find the k most similar chunks and return them joined in a single block.

        If RAG_MIN_SCORE is set, chunks below that score are discarded.
        Returns "" if none remain.
        """
        results = await self.search(query, k)

        if _is_debug_enabled():
            print(f"[rag] Consulta: {query!r}")
            for r in results:
                status = "usado" if r.score >= MIN_SCORE else "descartado"
                print(f"[rag]   ({r.score:.3f}, {status}) {r.text}")

        relevant = [r.text for r in results if r.score >= MIN_SCORE]
        return "\n\n".join(relevant)


    






