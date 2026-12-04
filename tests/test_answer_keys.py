"""The estimator must judge new runs with the keys the calibration was fitted on."""
import importlib
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

ikp = importlib.import_module("ikp_estimate")


class AnswerKeyTests(unittest.TestCase):
    def test_default_keys_match_stored_calibration_runs(self):
        probes = {p["id"]: p for p in ikp.load_probes()}
        stored = json.loads((ROOT / "data/results/claude-opus-4.json").read_text())
        gold = {r["probe_id"]: r["gold_answer"] for r in stored["results"]}
        mismatched = [pid for pid, p in probes.items() if gold.get(pid) != p["answer"]]
        self.assertEqual(mismatched, [])

    def test_probe_file_is_clean_subset(self):
        clean_ids = set(json.loads((ROOT / "data/probes/clean_mask.json").read_text())["clean_ids"])
        self.assertEqual({p["id"] for p in ikp.load_probes()}, clean_ids)

    def test_widened_keys_are_opt_in_supersets(self):
        overrides = json.loads(ikp.WIDENED_KEYS_FILE.read_text())["overrides"]
        calibrated = {p["id"]: p["answer"] for p in ikp.load_probes("calibrated")}
        widened = {p["id"]: p["answer"] for p in ikp.load_probes("widened")}
        changed = {pid for pid in calibrated if calibrated[pid] != widened[pid]}
        self.assertEqual(changed, {pid for pid, o in overrides.items() if o["in_clean_set"]})
        for pid in changed:
            old = {a.strip() for a in calibrated[pid].split(";")}
            new = {a.strip() for a in widened[pid].split(";")}
            self.assertTrue(old < new, pid)

    def test_unknown_answer_keys_rejected(self):
        with self.assertRaises(ValueError):
            ikp.load_probes("v3")


if __name__ == "__main__":
    unittest.main()
