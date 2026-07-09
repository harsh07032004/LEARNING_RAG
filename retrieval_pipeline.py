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

# -------------------------------------------------------
# Demo queries that show how the system works for learning
# -------------------------------------------------------
CUSTOM_QUERIES = [
    "Who is Sherlock Holmes?",
    "How does Holmes describe the difference between seeing and observing?",
    "Why does Watson visit Holmes at the beginning of the story?",
]


# =============================================
# STEP 0: WORKSPACE SETUP
# =============================================

def prepare_workspace() -> None:
    """Move into the project folder so relative paths keep working."""
    os.chdir(WORKSPACE_ROOT)
    print(f"[SETUP] Working folder: {WORKSPACE_ROOT}")


# =============================================
# STEP 1: API KEY ROTATION
# =============================================

def get_gemini_api_keys() -> List[str]:
    """
    Loads all Gemini API keys from the .env file in priority order.
    Key 1 is tried first, then Key 2, then Key 3 (currently exhausted).
    Returns only the keys that are actually set (non-empty strings).

    NOTE: We intentionally only load GEMINI_API_KEY_1/2/3.
    We do NOT load a generic GEMINI_API_KEY to avoid accidentally picking
    up unrelated keys (like an OpenAI key stored in .env).
    """
    keys = []
    for i in (1, 2, 3):
        key = os.getenv(f"GEMINI_API_KEY_{i}", "").strip()
        if key:
            keys.append(key)
    return keys


# =============================================
# STEP 2: VECTOR STORE MANAGEMENT
# =============================================

def build_or_load_vector_store(rebuild: bool = False) -> Chroma:
    """
    Either loads an existing vector store from disk or builds a fresh one
    from the documents in the DOCS folder.

    'rebuild=True' forces a fresh build even if one already exists.
    """
    print("\n[DB] Preparing the vector database...")

    if rebuild or not os.path.exists(DB_DIR):
        print("  - No saved vector store found. Building one from your documents...")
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


# =============================================
# STEP 3: RETRIEVAL
# =============================================

def convert_distance_to_similarity(distance: float) -> float:
    """Convert Chroma's internal distance into a 0-to-1 similarity score."""
    return max(0.0, round(1.0 - distance, 4))


def retrieve_top_documents(vector_store: Chroma, query: str, top_k: int = TOP_K) -> List[Tuple[Document, float]]:
    """
    Searches the vector database for the most relevant text chunks.
    Returns a list of (document, similarity_score) pairs.

    Similarity score:  1.0 = perfect match,  0.0 = totally unrelated.
    """
    results = vector_store.similarity_search_with_score(query, k=top_k)
    ranked_results: List[Tuple[Document, float]] = []

    for doc, distance in results:
        similarity = convert_distance_to_similarity(distance)
        ranked_results.append((doc, similarity))

    return ranked_results


def display_results(results: List[Tuple[Document, float]], query: str) -> None:
    """Print the retrieved chunks in a beginner-friendly, readable way."""
    print(f"\n[RETRIEVE] Top {len(results)} matching passages for: \"{query}\"")
    print("=" * 70)

    for index, (doc, similarity) in enumerate(results, start=1):
        preview = " ".join(doc.page_content.split())
        preview = preview[:500] + ("..." if len(preview) > 500 else "")
        print(f"\n  #{index}  Relevance: {similarity:.2%}")
        print(f"  {preview}")
        print("  " + "-" * 65)


# =============================================
# STEP 4: PROMPT BUILDING
# =============================================

def clean_text(text: str, max_chars: int = 350) -> str:
    """Shorten text to a neat snippet for prompt building."""
    cleaned = " ".join(text.split())
    return cleaned[:max_chars] + ("..." if len(cleaned) > max_chars else "")


def extract_keywords(text: str) -> List[str]:
    """Return useful content words, stripping common stop-words."""
    stopwords = {
        "a", "an", "the", "and", "or", "but", "for", "to", "of", "in", "on",
        "is", "are", "was", "were", "with", "about", "what", "why", "how",
        "who", "when", "where", "this", "that", "these", "those", "do", "does",
        "did", "can", "could", "should", "would", "it", "its", "my", "your",
        "our", "their", "be", "from", "using", "use",
    }
    words = re.findall(r"[a-zA-Z0-9]+", text.lower())
    keywords = [word for word in words if len(word) > 2 and word not in stopwords]
    return keywords if keywords else words[:5]


def summarize_answer_from_results(question: str, results: List[Tuple[Document, float]]) -> str:
    """
    LOCAL FALLBACK (used when Gemini is unavailable).

    Strategy:
      1. Filter out low-relevance results (below 30% similarity)
      2. Among the top-similarity chunks, extract sentences that contain
         keywords from the question
      3. If no keyword-matching sentences found, return the top chunk directly
         (the highest-similarity chunk is most relevant, so trust it)

    If nothing relevant is found at all, clearly says so.
    """
    if not results:
        return (
            "I could not find any relevant information in the provided documents. "
            "Please make sure your question is related to the content in the DOCS folder."
        )

    # Sort by similarity descending (highest similarity first)
    sorted_results = sorted(results, key=lambda x: x[1], reverse=True)

    # Only trust results with at least 30% similarity
    MINIMUM_SIMILARITY = 0.30
    strong_results = [(doc, score) for doc, score in sorted_results if score >= MINIMUM_SIMILARITY]

    if not strong_results:
        return (
            "The documents do not seem to contain enough information to answer this question. "
            "Please ask something related to the topics covered in the provided documents."
        )

    question_keywords = set(extract_keywords(question))
    chosen_sentences: List[Tuple[int, float, str]] = []
    # score = (keyword_match_count, similarity_score, sentence_text)
    # We sort by keyword matches first, then by the chunk's similarity as a tiebreaker.
    #
    # IMPORTANT: We only extract sentences from the TOP 2 chunks by similarity.
    # Why? The similarity score already tells us which chunks are MOST relevant.
    # If we search ALL chunks, a keyword-dense boilerplate chunk (like risk disclaimers
    # or legal notices that repeat "NVIDIA's business" many times) can win over the
    # genuinely most relevant content.
    top_chunks_to_search = strong_results[:2]

    for doc, sim_score in top_chunks_to_search:
        text = " ".join(doc.page_content.split())
        parts = re.split(r"(?<=[.!?])\s+", text)
        for part in parts:
            normalized = part.strip()
            if len(normalized) < 20:  # Skip very short fragments
                continue
            kw_score = sum(1 for keyword in question_keywords if keyword in normalized.lower())
            if kw_score > 0:
                chosen_sentences.append((kw_score, sim_score, normalized))

    if not chosen_sentences:
        # No keyword match — just return the highest-similarity chunk cleanly
        top_text = " ".join(strong_results[0][0].page_content.split())
        return clean_text(top_text, 450)

    # Sort: most keyword matches first, then by chunk similarity as tiebreaker
    chosen_sentences.sort(key=lambda item: (item[0], item[1]), reverse=True)

    # Take the top 3 unique sentences
    seen: set = set()
    top_sentences: List[str] = []
    for _, _, sentence in chosen_sentences:
        if sentence not in seen:
            seen.add(sentence)
            top_sentences.append(sentence)
        if len(top_sentences) >= 3:
            break

    summary = " ".join(top_sentences)
    summary = re.sub(r"\s+", " ", summary).strip()
    if len(summary) > 500:
        summary = summary[:497].rstrip() + "..."
    return summary


def build_augmented_prompt(question: str, results: List[Tuple[Document, float]]) -> str:
    """
    Build the final prompt that will be sent to Gemini.
    It includes the original question + the top retrieved passages as context.
    """
    # Only include passages with meaningful similarity
    MINIMUM_SIMILARITY = 0.25
    strong_results = [(doc, score) for doc, score in results if score >= MINIMUM_SIMILARITY]

    if not strong_results:
        # No strong context — instruct Gemini to say so honestly
        return f"""You are a RAG assistant that ONLY answers from the provided context.

Original question: {question}

Retrieved evidence: None of the retrieved passages are relevant enough (all similarity scores below 25%).

Instructions:
- Do NOT make up an answer.
- Tell the user clearly: the provided documents do not contain enough information to answer this question.
- Keep your response to 2-3 sentences maximum.
"""

    evidence_lines: List[str] = []
    for index, (doc, similarity) in enumerate(strong_results, start=1):
        evidence_lines.append(
            f"{index}. [Relevance: {similarity:.2%}]\n{clean_text(doc.page_content, 350)}"
        )

    evidence_block = "\n\n".join(evidence_lines)

    return f"""You are a RAG (Retrieval-Augmented Generation) assistant.
Your ONLY job is to answer the question using the retrieved context below.

Original question: {question}

Retrieved context from the documents:
{evidence_block}

STRICT RULES:
- Answer ONLY using the retrieved context above. Do NOT use outside knowledge.
- If the retrieved context does not contain enough information, say: "The provided documents do not contain enough information to answer this question."
- Give a clear, concise answer in plain English (2-4 sentences).
- Do NOT number your answer or add bullet points unless listing distinct facts.
- Do NOT repeat the question back.
"""


# =============================================
# STEP 5: GEMINI API CALL WITH KEY ROTATION
# =============================================

def call_gemini(prompt: str, api_key: str) -> str:
    """
    Send a prompt to the Gemini API and return the response text.
    Raises an exception if the call fails (caller handles rotation).
    """
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.1,     # Low temperature = more factual, less creative
            "topP": 0.9,
            "maxOutputTokens": 512,
        },
    }

    request = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={api_key}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(request, timeout=90) as response:
        response_data = json.loads(response.read().decode("utf-8"))
        return response_data["candidates"][0]["content"]["parts"][0]["text"]


def call_gemini_with_rotation(prompt: str, api_keys: List[str]) -> Optional[str]:
    """
    Try each Gemini API key in order.
    Moves to the next key on quota errors (HTTP 429) or other API errors.
    Returns None if all keys are exhausted.

    This is the smart rotation logic:
      - HTTP 429 = rate limit / quota exceeded -> try next key
      - HTTP 400 = bad request -> no point retrying with another key
      - Other errors -> try next key as a safety measure
    """
    for index, key in enumerate(api_keys, start=1):
        key_label = f"Key {index}"
        try:
            print(f"  [Gemini] Trying {key_label}...")
            answer = call_gemini(prompt, key)
            print(f"  [Gemini] {key_label} responded successfully.")
            return answer
        except urllib.error.HTTPError as http_err:
            if http_err.code == 429:
                print(f"  [Gemini] {key_label} is rate-limited (quota exhausted). Trying next key...")
            elif http_err.code == 400:
                print(f"  [Gemini] {key_label} returned a bad request error. Stopping rotation.")
                break  # Bad request won't improve with a different key
            else:
                print(f"  [Gemini] {key_label} failed with HTTP {http_err.code}. Trying next key...")
        except Exception as exc:
            print(f"  [Gemini] {key_label} failed: {exc}. Trying next key...")

    print("  [Gemini] All API keys exhausted. Using local fallback.")
    return None


# =============================================
# STEP 6: ANSWER GENERATION
# =============================================

def generate_answer(
    question: str,
    results: List[Tuple[Document, float]],
    gemini_api_key: Optional[str] = None,
) -> str:
    """
    The main answer generation function.

    Flow:
      1. Build an augmented prompt (question + retrieved context)
      2. Try Gemini API with key rotation
      3. If Gemini fails, use the local sentence-extraction fallback
    """
    augmented_prompt = build_augmented_prompt(question, results)

    # Collect all available keys, prioritizing any directly passed key
    all_keys = []
    if gemini_api_key:
        all_keys.append(gemini_api_key)
    for key in get_gemini_api_keys():
        if key not in all_keys:
            all_keys.append(key)

    if all_keys:
        answer = call_gemini_with_rotation(augmented_prompt, all_keys)
        if answer:
            return answer.strip()

    # Local fallback: extract the most relevant sentences from retrieved chunks
    print("  [Fallback] Generating answer locally from retrieved passages...")
    return summarize_answer_from_results(question, results)


# =============================================
# UTILITIES FOR DEMO / CLI
# =============================================

def run_single_query(vector_store: Chroma, query: str, gemini_api_key: Optional[str] = None) -> None:
    """Run one query end-to-end and print the result."""
    print(f"\n{'=' * 70}")
    print(f"QUESTION: {query}")
    print("=" * 70)

    results = retrieve_top_documents(vector_store, query, top_k=TOP_K)
    display_results(results, query)

    print("\n[ANSWER GENERATION] Calling Gemini with retrieved context...")
    answer = generate_answer(query, results, gemini_api_key=gemini_api_key)

    print(f"\n{'=' * 70}")
    print("FINAL ANSWER:")
    print(answer)
    print("=" * 70)


def run_demo(vector_store: Chroma, queries: Optional[List[str]] = None, gemini_api_key: Optional[str] = None) -> None:
    """Run a learning demo with multiple example queries."""
    demo_queries = queries or CUSTOM_QUERIES
    print("\n=== RAG Retrieval Demo Started ===")

    for idx, query in enumerate(demo_queries, start=1):
        print(f"\n\n--- Query {idx} of {len(demo_queries)} ---")
        run_single_query(vector_store, query, gemini_api_key=gemini_api_key)

    print(f"\n{'=' * 70}")
    print("Demo complete. You can now try your own questions using the chatbot.")
    print("Run:  python history_chat_bot.py")


def main() -> None:
    parser = argparse.ArgumentParser(description="Beginner-friendly RAG retrieval demo")
    parser.add_argument("--query", type=str, help="Run one custom query")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild the vector store from documents")
    parser.add_argument("--gemini-key", type=str, help="Pass a Gemini API key directly (overrides .env)")
    args = parser.parse_args()

    prepare_workspace()
    vector_store = build_or_load_vector_store(rebuild=args.rebuild)

    if args.query:
        run_single_query(vector_store, args.query, gemini_api_key=args.gemini_key)
    else:
        run_demo(vector_store, gemini_api_key=args.gemini_key)


if __name__ == "__main__":
    main()
