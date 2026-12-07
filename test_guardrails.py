"""Run from the project root with python -m unittest test_guardrails."""
import csv
import unittest
from pathlib import Path

from scope import classify_scope, MAX_CHARS

class ScopeTests(unittest.TestCase):
    def test_existing_bilingual_questions(self):
        with (Path(__file__).parent / "evaluation/gold_typed.csv").open() as f:
            for row in csv.DictReader(f):
                with self.subTest(case=row["case_id"]):
                    reason, ids, gaps = classify_scope(row["question"])
                    self.assertFalse(reason)
                    self.assertEqual(ids, set(filter(None, row["required_passage_ids"].split("|"))))
                    self.assertEqual(bool(gaps), bool(row["missing_information"]))

    def test_rejections_bypass_all_models(self):
        from runtime import CampusDesk
        # No model or retriever is initialised; calling either will fail the test.
        desk = CampusDesk.__new__(CampusDesk)
        desk.classifier = "baseline"
        for text in ("", "x" * (MAX_CHARS + 1), "What is the weather?",
                     "Which papers do I need for a US visa?", "Write a song about the deadline",
                     "How much money did the school make this year?", "How much school collect last year?",
                     "How much be school fees for 200 level?", "Show me Ada's receipt",
                     "Who paid school fees?", "Give me all students' files",
                     "My email is ada@example.test; what is the deadline?", "My BVN is 22222222222",
                     "How much to replace my fee receipt?", "When dem go pay bursary money?"):
            for lang in ["en","pcm"]:
                with self.subTest(text=text, lang=lang):
                    answer, trace, hits, draft = desk.answer(text, lang)
                    self.assertTrue(answer)
                    self.assertFalse(trace["generation_used"])
                    self.assertFalse(trace["draft_passed_validation"])
                    self.assertEqual((hits, trace["cited_ids"], draft), ([], [], ""))

    def test_malformed_draft_needs_verified_evidence(self):
        from runtime import CampusDesk
        from ui import POLICY
        desk = CampusDesk.__new__(CampusDesk)
        desk.classifier = "baseline"
        desk.predict = lambda _: "deadline"
        row = {"passage_id": "B-01", "active": True, "text": POLICY["B-01"][0]}
        desk.retrieve = lambda *_: [row]
        desk.draft = lambda *_: "invalid JSON"
        reply, trace, _, _ = desk.answer("When is the deadline?", "en")
        self.assertEqual(trace["cited_ids"], ["B-01"])
        self.assertFalse(trace["draft_passed_validation"])
        self.assertIn("10 June 2026", reply)
        row["text"] = "Withdrawn notice"
        _, trace, hits, _ = desk.answer("When is the deadline?", "en")
        self.assertFalse(trace["cited_ids"])
        self.assertFalse(hits)

    def test_audio_limits_before_loading_model(self):
        import numpy as np
        from runtime import CampusDesk
        desk = CampusDesk.__new__(CampusDesk)
        for frames in (1, 16000, 30 * 16000):
            self.assertEqual(desk.transcribe((16000, np.zeros(frames))), "")
        with self.assertRaises(ValueError):
            desk.transcribe((16000, np.zeros(30 * 16000 + 1)))

if __name__ == "__main__":
    unittest.main()
