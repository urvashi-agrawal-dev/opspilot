"""Pluggable embedders. All return L2-normalised float vectors."""

from typing import Protocol

import numpy as np
from tenacity import retry, stop_after_attempt, wait_exponential


def _normalise(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.clip(norms, 1e-12, None)


class Embedder(Protocol):
    name: str
    dim: int

    def fit(self, texts: list[str]) -> None: ...
    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class GeminiEmbedder:
    """Google gemini-embedding model, with separate task types for documents and queries."""

    def __init__(self, api_key: str, model: str, dim: int = 768, batch_size: int = 100):
        from google import genai

        if not api_key:
            raise ValueError("GEMINI_API_KEY is required for EMBEDDER=gemini")
        self.client = genai.Client(api_key=api_key)
        self.model, self.dim, self.batch_size = model, dim, batch_size
        self.name = f"gemini:{model}"

    def fit(self, texts: list[str]) -> None:  # pre-trained, nothing to fit
        pass

    @retry(stop=stop_after_attempt(4), wait=wait_exponential(min=1, max=10), reraise=True)
    def _embed(self, texts: list[str], task_type: str) -> np.ndarray:
        from google.genai import types

        result = self.client.models.embed_content(
            model=self.model,
            contents=texts,
            config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=self.dim),
        )
        return np.array([e.values for e in result.embeddings], dtype=np.float32)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        batches = [self._embed(texts[i:i + self.batch_size], "RETRIEVAL_DOCUMENT")
                   for i in range(0, len(texts), self.batch_size)]
        return _normalise(np.vstack(batches))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalise(self._embed([text], "RETRIEVAL_QUERY"))[0]


class SentenceTransformerEmbedder:
    def __init__(self, model: str):
        from sentence_transformers import SentenceTransformer  # optional dependency

        self.model = SentenceTransformer(model)
        self.dim = self.model.get_sentence_embedding_dimension()
        self.name = f"st:{model}"

    def fit(self, texts: list[str]) -> None:
        pass

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _normalise(self.model.encode(texts, convert_to_numpy=True).astype(np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


class LSAEmbedder:
    """Offline dense embeddings: TF-IDF (word + bigram) reduced with truncated SVD.

    Needs no network or model download, so tests and CI run anywhere. It is fitted on
    the corpus, so it is weaker than a pre-trained model on paraphrased questions.
    """

    def __init__(self, dim: int = 256):
        self.requested_dim, self.dim, self.name = dim, dim, "lsa:tfidf-svd"
        self._vectorizer = self._svd = None

    def fit(self, texts: list[str]) -> None:
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vectorizer = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), stop_words="english")
        matrix = self._vectorizer.fit_transform(texts)
        self.dim = max(2, min(self.requested_dim, matrix.shape[0] - 1, matrix.shape[1] - 1))
        self._svd = TruncatedSVD(n_components=self.dim, random_state=0).fit(matrix)

    def _transform(self, texts: list[str]) -> np.ndarray:
        if self._vectorizer is None:
            raise RuntimeError("LSAEmbedder.fit() must be called before embedding")
        return _normalise(self._svd.transform(self._vectorizer.transform(texts)).astype(np.float32))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._transform(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._transform([text])[0]


def make_embedder(settings) -> Embedder:
    if settings.embedder == "gemini":
        return GeminiEmbedder(settings.gemini_api_key, settings.gemini_embedding_model, settings.embedding_dim)
    if settings.embedder == "sentence-transformers":
        return SentenceTransformerEmbedder(settings.st_model)
    return LSAEmbedder()
