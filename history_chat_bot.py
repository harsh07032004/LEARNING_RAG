from __future__ import annotations

"""
history_chat_bot.py
====================
A beginner-friendly conversational RAG chatbot.

Features:
- Remembers the last few turns of your conversation
- Rewrites follow-up questions so the retrieval system understands them
- Strictly answers only from the provided documents
- Tells you clearly when the documents don't cover your question
- Saves the full conversation to chat_history.txt

Usage:
    python history_chat_bot.py

Commands during chat:
    Type 'exit' or 'quit'  -> Save and exit
    Type 'clear'           -> Erase saved history and start fresh
    Type 'history'         -> Show the last few conversation turns
"""

import json
import os
import re
import urllib.error
import urllib.request
from typing import List, Optional

# Make sure we always run from the project root so relative paths work
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(_PROJECT_ROOT)

# Now safe to import (these use relative paths internally)
from retrieval_pipeline import (
    build_or_load_vector_store,
    call_gemini,
    generate_answer,
    get_gemini_api_keys,
    retrieve_top_documents,
    prepare_workspace,
)


# =============================================
# CONFIGURATION
# =============================================

HISTORY_FILE = os.path.join(_PROJECT_ROOT, "chat_history.txt")
DEFAULT_HISTORY_TURNS = 4   # Number of past exchanges to remember


# =============================================
# HISTORY MANAGEMENT
# =============================================

def load_history() -> List[str]:
    """Load the conversation history from disk. Returns an empty list if no file exists."""
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r", encoding="utf-8") as handle:
            return [line.rstrip("\n") for line in handle if line.strip()]
    return []


def save_history(history: List[str]) -> None:
    """Save the full conversation history to disk."""
    with open(HISTORY_FILE, "w", encoding="utf-8") as handle:
        for line in history:
            handle.write(line + "\n")


def get_recent_user_queries(history: List[str], limit: int = DEFAULT_HISTORY_TURNS) -> List[str]:
    """Extract the most recent user questions from the history list."""
    queries: List[str] = []
    for line in reversed(history):
        if line.startswith("You: "):
            queries.append(line[5:].strip())   # Remove the "You: " prefix
            if len(queries) >= limit:
                break
    return list(reversed(queries))  # Return in chronological order


def print_recent_history(history: List[str], last_n_lines: int = 8) -> None:
    """Print the last N lines of chat history in a readable format."""
    recent = history[-last_n_lines:] if len(history) > last_n_lines else history
    if not recent:
        print("  (No conversation history yet.)")
        return
    for line in recent:
        print(f"  {line}")


# =============================================
# QUERY REFORMULATION
# =============================================

def build_contextual_fallback_query(
    user_input: str,
    history: List[str],
    max_turns: int = DEFAULT_HISTORY_TURNS,
) -> str:
    """
    LOCAL FALLBACK: Combine the last 2 user questions with the current question
    to create a better search query (used when Gemini is not available).

    Example:
        History:  "What is NVIDIA?" → "Tell me about its GPUs?"
        Current:  "How much revenue?"
        Result:   "Tell me about its GPUs How much revenue?"  ← better search context
    """
    recent_queries = get_recent_user_queries(history, limit=max_turns)
    if not recent_queries:
        return user_input

    # Take the last 2 prior questions as context
    context = " ".join(recent_queries[-2:])
    return f"{context} {user_input}".strip()


def reformulate_query_with_gemini(
    user_input: str,
    history: List[str],
    max_turns: int = DEFAULT_HISTORY_TURNS,
) -> str:
    """
    Ask Gemini to rewrite a follow-up question as a self-contained query.

    WHY THIS IS NEEDED:
    When a user says "what about its revenue?" — the word "its" is vague.
    The vector database doesn't know what "its" refers to.
    We ask Gemini to rewrite it as: "What is NVIDIA's annual revenue?"
    That gives the retrieval system a much better query to search with.

    If Gemini is unavailable, we fall back to the simple local method above.
    """
    recent_queries = get_recent_user_queries(history, limit=max_turns)

    # If there's no history, nothing to reformulate
    if not recent_queries:
        return user_input

    # Build a numbered list of the last 3 questions for context
    context = "\n".join(
        f"{i + 1}. {q}" for i, q in enumerate(recent_queries[-3:])
    )

    prompt = (
        "You are helping a retrieval system understand a follow-up question. "
        "Rewrite the current question as a single, self-contained query that includes "
        "the relevant context from the conversation history. "
        "Return ONLY the rewritten query — no explanation, no punctuation at the end.\n\n"
        f"Recent conversation:\n{context}\n\n"
        f"Current question: {user_input}\n\n"
        "Rewritten query:"
    )

    api_keys = get_gemini_api_keys()
    if not api_keys:
        return build_contextual_fallback_query(user_input, history, max_turns)

    for index, key in enumerate(api_keys, start=1):
        try:
            rewritten = call_gemini(prompt, key)
            rewritten = re.sub(r"\s+", " ", rewritten).strip()
            if rewritten:
                return rewritten
        except urllib.error.HTTPError as http_err:
            if http_err.code == 429:
                continue  # Try next key
        except Exception:
            continue  # Try next key

    # All Gemini keys failed — use local approach
    return build_contextual_fallback_query(user_input, history, max_turns)


# =============================================
# MAIN CHAT LOOP
# =============================================

def chat_loop(max_history_turns: int = DEFAULT_HISTORY_TURNS) -> None:
    """
    The main interactive loop for the conversational RAG bot.

    Each turn:
      1. Read your question
      2. Reformulate it with conversation context
      3. Retrieve relevant passages from the vector database
      4. Generate a grounded answer using Gemini (or local fallback)
      5. Save the exchange to chat_history.txt
    """
    print("\n" + "=" * 60)
    print("   Conversational RAG Chatbot")
    print("=" * 60)
    print("  Commands:  'exit' | 'quit' | 'clear' | 'history'")
    print("  Documents: CISCO report, NVIDIA report, Sherlock Holmes")
    print("=" * 60 + "\n")

    # Load existing history from disk
    history = load_history()

    # Load the vector store (uses cached DB if it exists)
    print("[LOADING] Preparing the vector database (this may take a moment)...")
    vector_store = build_or_load_vector_store(rebuild=False)
    print("[READY] Chatbot is ready!\n")

    if history:
        print("--- Previous conversation (last few turns) ---")
        print_recent_history(history, last_n_lines=6)
        print("----------------------------------------------\n")

    while True:
        # ── Get user input ───────────────────────────────────────────
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[Chatbot] Goodbye! Conversation saved.")
            break

        # ── Handle special commands ──────────────────────────────────
        if user_input.lower() in {"exit", "quit"}:
            print("[Chatbot] Goodbye! Conversation saved.")
            break

        if user_input.lower() == "clear":
            history = []
            save_history(history)
            print("[Chatbot] History cleared. Starting fresh!\n")
            continue

        if user_input.lower() == "history":
            print("\n--- Your conversation so far ---")
            print_recent_history(history, last_n_lines=10)
            print("--------------------------------\n")
            continue

        if not user_input:
            print("[Chatbot] Please type a question.\n")
            continue

        # ── Step A: Reformulate the query ────────────────────────────
        # If this is a follow-up question, make it self-contained
        if history:
            print("\n[Thinking] Understanding your question in context...")
            reformulated_query = reformulate_query_with_gemini(
                user_input, history, max_turns=max_history_turns
            )
            if reformulated_query != user_input:
                print(f"[Thinking] Searching for: \"{reformulated_query}\"")
        else:
            reformulated_query = user_input
            print(f"\n[Thinking] Searching for: \"{reformulated_query}\"")

        # ── Step B: Retrieve relevant passages ───────────────────────
        results = retrieve_top_documents(vector_store, reformulated_query, top_k=5)

        # ── Step C: Generate the answer ──────────────────────────────
        answer = generate_answer(reformulated_query, results)

        # ── Print the answer ─────────────────────────────────────────
        print(f"\nBot: {answer}\n")

        # ── Save to history ──────────────────────────────────────────
        history.append(f"You: {user_input}")
        history.append(f"Bot: {answer}")
        save_history(history)


# =============================================
# ENTRY POINT
# =============================================

if __name__ == "__main__":
    chat_loop()
