from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import List, Optional

from retrieval_pipeline import (
    build_or_load_vector_store,
    generate_answer,
    get_ollama_model_name,
    get_ollama_settings,
    retrieve_top_documents,
)


HISTORY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chat_history.txt")
DEFAULT_HISTORY_TURNS = 4


def load_history() -> List[str]:
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r", encoding="utf-8") as handle:
            return [line.rstrip("\n") for line in handle if line.strip()]
    return []


def save_history(history: List[str]) -> None:
    with open(HISTORY_FILE, "w", encoding="utf-8") as handle:
        for line in history:
            handle.write(line + "\n")


def get_recent_user_queries(history: List[str], limit: int = DEFAULT_HISTORY_TURNS) -> List[str]:
    queries: List[str] = []
    for line in reversed(history):
        if line.startswith("You:"):
            queries.append(line.replace("You:", "", 1).strip())
            if len(queries) >= limit:
                break
    return list(reversed(queries))


def build_contextual_fallback_query(user_input: str, history: List[str], max_turns: int = DEFAULT_HISTORY_TURNS) -> str:
    """Create a compact rewritten query when Ollama is unavailable."""
    recent_queries = get_recent_user_queries(history, limit=max_turns)
    if not recent_queries:
        return user_input

    context = " ".join(recent_queries[-2:])
    if context:
        return f"{context} {user_input}".strip()
    return user_input


def reformulate_query_with_local_llm(user_input: str, history: List[str], max_turns: int = DEFAULT_HISTORY_TURNS) -> str:
    """Ask a local LLM to rewrite the current question using the recent conversation history."""
    recent_queries = get_recent_user_queries(history, limit=max_turns)

    if not recent_queries:
        return user_input

    context = "\n".join(f"{index + 1}. {query}" for index, query in enumerate(recent_queries[-3:]))
    prompt = (
        "You are rewriting a follow-up question for a retrieval system. "
        "Return only one short rewritten query that combines the conversation context and the current question.\n\n"
        f"Conversation history:\n{context}\n\n"
        f"Current question: {user_input}\n\n"
        "Rewritten query:"
    )

    host, preferred_model, timeout = get_ollama_settings()
    model_name = get_ollama_model_name(host, timeout, preferred_model=preferred_model)
    if not model_name:
        return build_contextual_fallback_query(user_input, history, max_turns=max_turns)

    payload = {
        "model": model_name,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.1},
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
            rewritten = response_data.get("response", "").strip()
            rewritten = re.sub(r"\s+", " ", rewritten)
            return rewritten or build_contextual_fallback_query(user_input, history, max_turns=max_turns)
    except (urllib.error.URLError, urllib.error.HTTPError, json.JSONDecodeError):
        return build_contextual_fallback_query(user_input, history, max_turns=max_turns)


def chat_loop(gemini_api_key: Optional[str] = None, max_history_turns: int = DEFAULT_HISTORY_TURNS) -> None:
    print("=== Conversational RAG Chat Bot ===")
    print("Type 'exit' to quit.")
    print("Type 'clear' to clear the saved history.")
    print()

    history = load_history()
    vector_store = build_or_load_vector_store(rebuild=False)

    if history:
        print("Previous conversation loaded:")
        for item in history[-8:]:
            print("-", item)
        print()

    while True:
        user_input = input("You: ").strip()

        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        if user_input.lower() == "clear":
            history = []
            save_history(history)
            print("History cleared.")
            continue

        if not user_input:
            print("Please type something.")
            continue

        print("\n[STEP A] Reformulating your question with conversation history...")
        reformulated_query = reformulate_query_with_local_llm(user_input, history, max_turns=max_history_turns)
        print(f"Reformulated query: {reformulated_query}")

        print("\n[STEP B] Retrieving relevant passages from the RAG store...")
        results = retrieve_top_documents(vector_store, reformulated_query, top_k=5)

        print("\n[STEP C] Building the augmented answer...")
        answer = generate_answer(reformulated_query, results, gemini_api_key=gemini_api_key)

        print("\nBot:")
        print(answer)

        history.append(f"You: {user_input}")
        history.append(f"Bot: {answer}")
        save_history(history)
        print("\nConversation saved to chat_history.txt")


if __name__ == "__main__":
    chat_loop()
