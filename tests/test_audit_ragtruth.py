"""Offline tests for data auditing; no Hugging Face downloads or training."""
import importlib.util
from collections import UserDict
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "audit_ragtruth.py"
SPEC = importlib.util.spec_from_file_location("audit_ragtruth", SCRIPT)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


class DatasetAuditTests(unittest.TestCase):
    def setUp(self):
        self.sources = [
            {"source_id": "1", "task_type": "QA", "source": "MARCO", "source_info": {"question": "Q1", "passages": "Source   one"}},
            {"source_id": "2", "task_type": "QA", "source": "MARCO", "source_info": {"question": "Q2", "passages": "Source one"}},
            {"source_id": "3", "task_type": "QA", "source": "MARCO", "source_info": {"question": "Q3", "passages": "Different evidence"}},
            {"source_id": "4", "task_type": "QA", "source": "MARCO", "source_info": {"question": "Q4", "passages": "Frozen test evidence"}},
        ]
        self.responses = [
            {"id": "a", "source_id": "1", "response": "Good", "labels": [], "quality": "good", "model": "A", "split": "train"},
            {"id": "b", "source_id": "1", "response": "Bad", "labels": [{"start": 0, "end": 3, "text": "Bad", "label_type": "Evident Conflict"}], "quality": "good", "model": "B", "split": "train"},
            {"id": "c", "source_id": "2", "response": "Bad 2", "labels": [{"start": 0, "end": 3, "text": "Bad", "label_type": "Subtle Baseless Info", "implicit_true": True}], "quality": "good", "model": "C", "split": "train"},
            {"id": "d", "source_id": "3", "response": "Good again", "labels": [], "quality": "incorrect_refusal", "model": "D", "split": "train"},
            {"id": "e", "source_id": "4", "response": "Good test", "labels": [], "quality": "good", "model": "E", "split": "test"},
        ]

    def get_rows(self):
        return audit.build_rows(self.responses, self.sources)

    def test_binary_label_implicit_true_and_quality_preserved(self):
        rows, checks = self.get_rows()
        self.assertEqual([r["label"] for r in rows], ["SUPPORTED", "UNSUPPORTED", "UNSUPPORTED", "SUPPORTED", "SUPPORTED"])
        self.assertEqual(checks["implicit_true_spans"], 1)
        self.assertEqual(checks["integrity_problems"], {})
        self.assertEqual(rows[2]["label_counts"]["baseless_info"], 1)
        self.assertEqual(rows[3]["quality"], "incorrect_refusal")

    def test_grouping_and_order_invariant_split(self):
        rows, _ = self.get_rows()
        qa1, info1 = audit.assign_qa_splits(rows, seed=42, val_fraction=0.3)
        qa2, info2 = audit.assign_qa_splits(list(reversed(rows)), seed=42, val_fraction=0.3)
        self.assertEqual({r["id"]: r["split"] for r in qa1},
                         {r["id"]: r["split"] for r in qa2})
        self.assertEqual(info1, info2)
        self.assertEqual(qa1[0]["group_id"], qa1[2]["group_id"])
        self.assertEqual(qa1[-1]["split"], "test")

    def test_original_cross_split_duplicate_evidence_fails(self):
        self.sources[-1]["source_info"]["passages"] = "Source one"
        rows, _ = self.get_rows()
        with self.assertRaisesRegex(ValueError, "overlap"):
            audit.assign_qa_splits(rows, seed=42, val_fraction=0.15)

    def test_original_cross_split_same_source_fails(self):
        self.responses[-1]["source_id"] = "1"
        rows, _ = self.get_rows()
        with self.assertRaisesRegex(ValueError, "overlap"):
            audit.assign_qa_splits(rows, seed=42, val_fraction=0.15)

    def test_duplicate_response_ids_fail(self):
        self.responses[1]["id"] = "a"
        with self.assertRaisesRegex(ValueError, "Duplicate response id"):
            self.get_rows()

    def test_duplicate_source_ids_fail(self):
        self.sources[1]["source_id"] = "1"
        with self.assertRaisesRegex(ValueError, "Duplicate source_id"):
            self.get_rows()

    def test_invalid_span_is_not_ignored(self):
        self.responses[1]["labels"][0]["start"] = 5
        _, report = self.get_rows()
        self.assertEqual(report["integrity_problems"]["invalid_span_offsets"], 1)

    def test_unknown_annotation_type_is_not_ignored(self):
        self.responses[1]["labels"][0]["label_type"] = "Unknown Type"
        _, report = self.get_rows()
        self.assertEqual(report["integrity_problems"]["unrecognized_label_type"], 1)

    def test_invalid_qa_context_is_rejected_for_splitting(self):
        self.sources[0]["source_info"]["passages"] = None
        rows, report = self.get_rows()
        self.assertEqual(report["integrity_problems"]["invalid_qa_source"], 2)
        with self.assertRaisesRegex(ValueError, "Invalid QA"):
            audit.assign_qa_splits(rows, 42, 0.15)

    def test_counts_and_prompt_fields(self):
        rows, _ = self.get_rows()
        self.assertEqual(audit.summary(rows, "official_split")["train"]["rows"], 4)
        messages = audit.format_qa_messages(rows[1])
        self.assertEqual(messages[-1]["content"], "UNSUPPORTED")
        self.assertIn("Source   one", messages[1]["content"])
        self.assertNotIn("Good test", messages[1]["content"])

    def test_near_duplicate_diagnostic_is_report_only(self):
        rows, _ = self.get_rows()
        qa, _ = audit.assign_qa_splits(rows, 42, 0.3)
        report = audit.diagnostics_duplicates(qa)
        self.assertIn("high_lexical_evidence_overlap_cross_split_pairs", report)
        self.assertEqual(report["distinct_source_and_exact_evidence_groups"], 3)

    def test_processed_comparison_detects_wrong_qa_evidence(self):
        # External Hugging Face package and network calls replaced with a minimal in-memory fixture.
        rows, _ = self.get_rows()
        good = []
        for row in rows:
            good.append({"id": row["id"], "query": row["question"], "context": row["context"],
                         "output": row["answer"], "task_type": "QA", "quality": row["quality"],
                         "model": row["model"], "hallucination_labels_processed": {
                             "evident_conflict": int(row["label_counts"].get("evident_conflict", 0) > 0),
                             "baseless_info": int(row["label_counts"].get("baseless_info", 0) > 0)},
                         "hallucination_labels": row["raw_annotations"]})
        class FakeSplit(list):
            column_names = tuple(good[0].keys())
        fake_ds = {"train": FakeSplit(good[:4]), "test": FakeSplit(good[4:])}
        fake_module = types.SimpleNamespace(load_dataset=lambda *args, **kwargs: fake_ds)
        with patch.dict(sys.modules, {"datasets": fake_module}), patch.object(audit, "EXPECTED_OFFICIAL_SPLITS", {"train": 4, "test": 1}):
            ok = audit.audit_processed(rows)
            self.assertTrue(ok["pass"], ok)
            fake_ds["train"][0]["context"] += " CHANGED"
            mismatch = audit.audit_processed(rows)
            self.assertFalse(mismatch["pass"])
            self.assertEqual(mismatch["qa_context_and_labels_original_missing"], 1)



    def test_canonical_evidence_removes_only_line_leading_headers(self):
        original = "passage 1:Universal Product Code.\n\n passage 2:Second text here.\n\n"
        processed = "Universal Product Code.\n\nSecond text here."
        self.assertEqual(audit.canonical_qa_evidence(original), audit.canonical_qa_evidence(processed))
        self.assertNotEqual(audit.canonical_qa_evidence(original), audit.canonical_qa_evidence(
            "Universal Product Code.\n\nThird text here."))
        self.assertIn("passage 2:", audit.canonical_qa_evidence("Some inline passage 2: is part of the content"))

    def test_processed_flags_are_presence_not_span_count(self):
        self.responses[1]["labels"].append({"start": 0, "end": 3, "text": "Bad", "label_type": "Evident Conflict"})
        rows, _ = self.get_rows()
        self.assertEqual(rows[1]["label_counts"]["evident_conflict"], 2)
        self.assertEqual(audit.annotation_presence(rows[1]["raw_annotations"])["evident_conflict"], 1)

    def test_multiset_reconciliation_keeps_ambiguous_response_rows(self):
        exemplar = {"split": "train", "task": "QA", "model": "A", "quality": "good",
                    "answer": "Same answer", "label": "SUPPORTED", "question": "Same question",
                    "context": "passage 1:Content one", "raw_annotations": []}
        second = {**exemplar, "context": "passage 1:Content two"}
        expected = [exemplar, second]
        actual = [{**second, "context": "Content two"}, {**exemplar, "context": "Content one"}]
        result = audit.reconciliation_summary(expected, actual, {"train": 2})
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["ambiguous_qa_rows_accounted_for"], 2)
        actual[0]["context"] = "Content three"
        changed = audit.reconciliation_summary(expected, actual, {"train": 2})
        self.assertFalse(changed["pass"])
        self.assertEqual(changed["qa_context_and_labels_original_missing"], 1)

    def test_raw_annotation_mismatch_fails_even_if_binary_label_agrees(self):
        exemplar = {"split": "train", "task": "QA", "model": "A", "quality": "good",
                    "answer": "wrong", "label": "UNSUPPORTED", "question": "Q",
                    "context": "passage 1:Source", "raw_annotations": [{"label_type": "Evident Conflict", "meta": "first"}]}
        processed = {**exemplar, "context": "Source", "raw_annotations": [{"label_type": "Evident Conflict", "meta": "different"}]}
        result = audit.reconciliation_summary([exemplar], [processed], {"train": 1})
        self.assertEqual(result["all_tasks_original_missing"], 0)
        self.assertEqual(result["raw_annotations_original_missing"], 1)
        self.assertFalse(result["pass"])

    def test_token_count_reads_ids_not_batch_encoding_keys(self):
        # In Transformers v5 BatchEncoding has two keys but potentially thousands of IDs.
        ids = list(range(137))
        encoded = {"input_ids": ids, "attention_mask": [1] * len(ids)}
        self.assertEqual(audit.count_token_ids(encoded), 137)
        self.assertNotEqual(audit.count_token_ids(encoded), len(encoded))
        # Real Transformers BatchEncoding subclasses UserDict, not dict.
        self.assertEqual(audit.count_token_ids(UserDict(encoded)), 137)

    def test_token_count_rejects_missing_malformed_or_short_ids(self):
        with self.assertRaisesRegex(ValueError, "missing input_ids"):
            audit.count_token_ids({"attention_mask": [1, 1]})
        with self.assertRaisesRegex(TypeError, "unbatched"):
            audit.count_token_ids({"input_ids": [[1, 2, 3]]})
        with self.assertRaisesRegex(ValueError, "Unrealistically short"):
            audit.count_token_ids({"input_ids": [1, 2]})

    def test_full_token_audit_uses_input_ids_and_is_sensitive_to_example_length(self):
        rows, _ = self.get_rows()
        qa, _ = audit.assign_qa_splits(rows, 42, 0.3)

        class FakeTokenizer:
            init_kwargs = {"_commit_hash": "testrevision"}

            def apply_chat_template(self, messages, *, tokenize, return_dict,
                                    add_generation_prompt, enable_thinking):
                assert tokenize and return_dict and not enable_thinking
                length = 40 + sum(len(m["content"]) for m in messages) // 5
                if len(messages) == 3:
                    length += 10
                return UserDict({"input_ids": list(range(length)), "attention_mask": [1] * length})

        fake_module = types.SimpleNamespace(
            AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *args, **kwargs: FakeTokenizer()))
        with patch.dict(sys.modules, {"transformers": fake_module}):
            result = audit.audit_tokens(qa)
        self.assertTrue(result["is_full_qa_audit"])
        self.assertEqual(result["rows_sampled"], len(qa))
        for split, data in result["by_split"].items():
            self.assertGreater(data["inference_prompt"]["min"], 2)
            self.assertGreater(data["sft_full_example"]["min"], data["inference_prompt"]["min"])
        self.assertIn("input_ids", result["token_length_method"])

    def test_processed_flags_reject_unknown_categories(self):
        with self.assertRaisesRegex(ValueError, "Unknown processed annotation"):
            audit.annotation_presence([{"label_type": "Some New Category"}])


if __name__ == "__main__":
    unittest.main()
