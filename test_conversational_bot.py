import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from langchain_core.documents import Document

from history_chat_bot import reformulate_query_with_local_llm as reformulate_query
from retrieval_pipeline import summarize_answer_from_results


class ConversationalBotTests(unittest.TestCase):
    def test_reformulate_query_keeps_current_intent_and_context_keywords(self) -> None:
        history = ["You: what is an AI company", "You: tell me about its impact"]
        reformulated = reformulate_query("what about the benefits?", history)

        self.assertIn("benefits", reformulated.lower())
        self.assertIn("ai", reformulated.lower())
        self.assertIn("company", reformulated.lower())

    def test_summarize_answer_from_results_returns_coherent_answer(self) -> None:
        results = [
            (Document(page_content="AI helps people automate repetitive work and reduce errors."), 0.91),
            (Document(page_content="It can also improve customer support by answering common questions quickly."), 0.87),
        ]

        answer = summarize_answer_from_results("How does AI help people?", results)

        self.assertTrue(len(answer) > 20)
        self.assertIn("AI", answer)
        self.assertIn("help", answer.lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)
