from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any, List, Optional, Tuple

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

try:
    from ingestion_pipeline import (
        create_vector_store,
        get_embeddings_model,
        load_documents,
        split_documents,
    )
except ImportError as exc:  # pragma: no cover - defensive fallback
    raise RuntimeError(
        "Could not import ingestion_pipeline.py. Make sure it is in the same folder as this script."
    ) from exc


load_dotenv()

WORKSPACE_ROOT = os.path.dirname(os.path.abspath(__file__))
DOC_DIR = os.path.join(WORKSPACE_ROOT, "DOCS")
DB_DIR = os.path.join(WORKSPACE_ROOT, "chroma_db")
TOP_K = 5

CUSTOM_QUERIES = [
    "Who is Sherlock Holmes?",
    "How does Holmes describe the difference between seeing and observing?",
    "Why does Watson visit Holmes at the beginning of the story?",
]


def prepare_workspace() -> None:
    """Move into the project folder so relative paths keep working."""
    os.chdir(WORKSPACE_ROOT)
    print(f"[STEP 0] Working folder: {WORKSPACE_ROOT}")


def build_or_load_vector_store(rebuild: bool = False) -> Chroma:
    """Create or load the Chroma vector store."""
    print("\n[STEP 1] Preparing the vector database...")

    if rebuild or not os.path.exists(DB_DIR):
        print("  - No saved vector store was found. Building one now...")
        documents = load_documents(DOC_DIR)
        if not documents:
            raise ValueError(f"No documents were found in {DOC_DIR}")

        chunks = split_documents(documents, chunk_size=800, chunk_overlap=50)
        embeddings = get_embeddings_model()
        vector_store = create_vector_store(chunks, embeddings)
        print("  - Vector store created successfully.")
        return vector_store

    print("  - Existing vector store found. Loading it...")
    embeddings = get_embeddings_model()
    vector_store = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
    print("  - Vector store loaded successfully.")
    return vector_store


def convert_distance_to_similarity(distance: float) -> float:
    """Convert Chroma distance into an easy-to-read similarity score."""
    return max(0.0, round(1.0 - distance, 4))


def retrieve_top_documents(vector_store: Chroma, query: str, top_k: int = TOP_K) -> List[Tuple[Document, float]]:
    """Retrieve the top-k chunks using cosine similarity."""
    print(f"\n[STEP 2] Searching for: {query}")
    print(f"  - Using cosine similarity and returning the top {top_k} chunks.")

    results = vector_store.similarity_search_with_score(query, k=top_k)
    ranked_results: List[Tuple[Document, float]] = []

    for doc, distance in results:
        similarity = convert_distance_to_similarity(distance)
        ranked_results.append((doc, similarity))

    return ranked_results


def display_results(results: List[Tuple[Document, float]], query: str) -> None:
    """Print the retrieved context in a beginner-friendly way."""
    print(f"\n[STEP 3] Showing the top {len(results)} matches for: {query}")

    for index, (doc, similarity) in enumerate(results, start=1):
        print(f"\n--- Match {index} | Similarity: {similarity:.4f} ---")
        preview = " ".join(doc.page_content.split())
        preview = preview[:600] + ("..." if len(preview) > 600 else "")
        print(preview)
        print("-" * 80)


def clean_text(text: str, max_chars: int = 250) -> str:
    """Shorten text into a neat snippet for prompt building."""
    cleaned = " ".join(text.split())
    return cleaned[:max_chars] + ("..." if len(cleaned) > max_chars else "")


def extract_keywords(text: str) -> List[str]:
    """Return useful content words from a question or sentence."""
    stopwords = {
        "a", "an", "the", "and", "or", "but", "for", "to", "of", "in", "on", "is", "are",
        "was", "were", "with", "about", "what", "why", "how", "who", "when", "where",
        "this", "that", "these", "those", "do", "does", "did", "can", "could", "should",
        "would", "it", "its", "my", "your", "our", "their", "be", "from", "using", "use"
    }
    words = re.findall(r"[a-zA-Z0-9]+", text.lower())
    keywords = [word for word in words if len(word) > 2 and word not in stopwords]
    return keywords if keywords else words[:5]


def summarize_answer_from_results(question: str, results: List[Tuple[Document, float]]) -> str:
    """Create a more natural answer from the top retrieved passages."""
    if not results:
        return "I could not find enough relevant information to answer that confidently."

    question_keywords = set(extract_keywords(question))
    chosen_sentences: List[str] = []

    for doc, _ in results:
        text = " ".join(doc.page_content.split())
        parts = re.split(r"(?<=[.!?])\s+", text)
        for part in parts:
            normalized = part.strip()
            if not normalized:
                continue
            score = sum(1 for keyword in question_keywords if keyword in normalized.lower())
            if score > 0:
                chosen_sentences.append((score, normalized))

    if not chosen_sentences:
        top_doc = results[0][0]
        top_text = " ".join(top_doc.page_content.split())
        return clean_text(top_text, 280)

    chosen_sentences.sort(key=lambda item: item[0], reverse=True)
    top_sentences = [sentence for _, sentence in chosen_sentences[:3]]

    summary = " ".join(top_sentences)
    summary = re.sub(r"\s+", " ", summary).strip()
    if len(summary) > 320:
        summary = summary[:317].rstrip() + "..."
    return summary


def build_augmented_prompt(question: str, results: List[Tuple[Document, float]]) -> str:
    """Create an augmented prompt using the original question plus retrieved evidence."""
    print("\n[STEP 4] Augmenting the query with retrieved evidence...")

    evidence_lines: List[str] = []
    for index, (doc, similarity) in enumerate(results, start=1):
        evidence_lines.append(
            f"{index}. [{similarity:.4f}] {clean_text(doc.page_content, 300)}"
        )

    evidence_block = "\n".join(evidence_lines)

    return f"""You are answering a question using retrieved passages.

Original question: {question}

Retrieved evidence (top 5):
{evidence_block}

Instructions:
- Use only the retrieved evidence.
- Answer briefly and clearly.
- If the evidence is weak, say that clearly.
"""


def get_ollama_settings() -> Tuple[str, Optional[str], int]:
    """Read Ollama connection details from environment variables."""
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    model = os.getenv("OLLAMA_MODEL", "").strip()
    timeout = int(os.getenv("OLLAMA_TIMEOUT", "120"))
    return host, model or None, timeout


def get_ollama_model_name(host: str, timeout: int, preferred_model: Optional[str] = None) -> Optional[str]:
    """Use the preferred model if provided, otherwise discover the first available installed model."""
    if preferred_model:
        return preferred_model

    request = urllib.request.Request(f"{host}/api/tags", method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
            for model_entry in payload.get("models", []):
                name = model_entry.get("name") or model_entry.get("model") or ""
                if isinstance(name, str) and name.strip():
                    return name.strip()
    except (urllib.error.URLError, urllib.error.HTTPError, json.JSONDecodeError):
        return None

    return None


def call_ollama(prompt: str) -> str:
    """Send the augmented prompt to a local Ollama model and return the response text."""
    print("\n[STEP 5] Sending the augmented prompt to Ollama...")

    host, preferred_model, timeout = get_ollama_settings()
    model_name = get_ollama_model_name(host, timeout, preferred_model=preferred_model)
    if not model_name:
        raise RuntimeError("No Ollama model is available. Set OLLAMA_MODEL or pull a model into Ollama.")

    payload = {
        "model": model_name,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.2},
    }

    request = urllib.request.Request(
        f"{host}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            response_data = json.loads(response.read().decode("utf-8"))
            answer = response_data.get("response", "").strip()
            if answer:
                return answer
    except (urllib.error.URLError, urllib.error.HTTPError, json.JSONDecodeError):
        pass

    raise RuntimeError("Ollama request failed or the local service is not available")


def generate_answer(question: str, results: List[Tuple[Document, float]], gemini_api_key: Optional[str] = None) -> str:
    """Generate a final answer using the local Ollama model when available, otherwise use a local fallback."""
    print("\n[STEP 6] Creating the final answer...")

    augmented_prompt = build_augmented_prompt(question, results)
    print("\nAugmented prompt:\n")
    print(augmented_prompt[:1800] + ("..." if len(augmented_prompt) > 1800 else ""))

    try:
        answer = call_ollama(augmented_prompt)
        print("\n[STEP 7] Final answer from Ollama:\n")
        return answer.strip()
    except Exception as exc:
        print(f"  - Ollama call failed: {exc}")
        print("  - Falling back to the local retrieval summary.")

    fallback_answer = summarize_answer_from_results(question, results)
    print("\n[STEP 7] Final answer from local fallback:\n")
    return fallback_answer


def run_single_query(vector_store: Chroma, query: str, gemini_api_key: Optional[str] = None) -> None:
    """Run one query end-to-end."""
    results = retrieve_top_documents(vector_store, query, top_k=TOP_K)
    display_results(results, query)
    answer = generate_answer(query, results, gemini_api_key=gemini_api_key)
    print(answer)


def run_demo(vector_store: Chroma, queries: Optional[List[str]] = None, gemini_api_key: Optional[str] = None) -> None:
    """Run a small learning demo with multiple example queries."""
    demo_queries = queries or CUSTOM_QUERIES
    print("\n=== RAG Retrieval Demo Started ===")

    for idx, query in enumerate(demo_queries, start=1):
        print(f"\n{'=' * 80}")
        print(f"Query {idx}/{len(demo_queries)}")
        run_single_query(vector_store, query, gemini_api_key=gemini_api_key)

    print(f"\n{'=' * 80}")
    print("Demo complete. You can now try your own question.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Beginner-friendly RAG retrieval demo")
    parser.add_argument("--query", type=str, help="Run one custom query")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild the vector store from the documents")
    parser.add_argument("--gemini-key", type=str, help="Your Gemini API key")
    args = parser.parse_args()

    prepare_workspace()
    vector_store = build_or_load_vector_store(rebuild=args.rebuild)
    gemini_api_key = args.gemini_key or os.getenv("GEMINI_API_KEY", "").strip()

    if args.query:
        run_single_query(vector_store, args.query, gemini_api_key=gemini_api_key)
    else:
        run_demo(vector_store, gemini_api_key=gemini_api_key)


if __name__ == "__main__":
    main()
