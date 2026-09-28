from pathlib import Path
import tempfile
import unittest

from src.agents.cfr_agent import CFRAgent, information_sets
from src.evaluation.multi_seed_benchmark import run_benchmark, summarize


class MultiSeedBenchmarkTests(unittest.TestCase):
    def test_summary_keeps_paired_changes_and_direction(self):
        def score(value):
            return {"mean_reward": value}
        runs = [
            {"initial": {"vs_random": score(.4), "vs_equilibrium": score(-.1),
                         "vs_cfr": score(-.1), "exploitability": .3},
             "selected": {"vs_random": score(.2), "vs_equilibrium": score(0),
                          "vs_cfr": score(0), "exploitability": .1}},
            {"initial": {"vs_random": score(.3), "vs_equilibrium": score(-.2),
                         "vs_cfr": score(-.2), "exploitability": .4},
             "selected": {"vs_random": score(.1), "vs_equilibrium": score(-.1),
                          "vs_cfr": score(-.1), "exploitability": .2}},
        ]
        summary = summarize(runs)
        self.assertAlmostEqual(summary["vs_random"]["difference_mean"], -.2)
        self.assertEqual(summary["vs_random"]["selected_better_count"], 0)
        self.assertAlmostEqual(summary["exploitability"]["difference_mean"], -.2)
        self.assertEqual(summary["exploitability"]["selected_better_count"], 2)

    def test_tiny_end_to_end_and_reuse(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cfr_path = root / "cfr.json"
            CFRAgent({key: 0.5 for key in information_sets()}).save(cfr_path, iterations=0)
            kwargs = dict(seeds=[101, 102], episodes=12, snapshot_every=6,
                          eval_games_per_seat=4, batch_size=2, warmup=2,
                          capacity=20, cfr_checkpoint=cfr_path,
                          output=root / "results", checkpoint_root=root / "checkpoints",
                          reuse_legacy_seed42=False)
            first = run_benchmark(**kwargs)
            self.assertEqual(len(first["runs"]), 2)
            self.assertEqual(set(first["summary"]),
                             {"vs_random", "vs_equilibrium", "vs_cfr", "exploitability"})
            self.assertEqual(set(first["final_summary"]), set(first["summary"]))
            for run in first["runs"]:
                self.assertEqual(len(run["initial"]["vs_random"]["by_seat"]), 2)
                self.assertTrue(Path(run["selected"]["checkpoint"]).is_file())
                self.assertTrue(Path(run["final"]["checkpoint"]).is_file())
            for name in ("summary.json", "report.md", "per_seed.csv", "comparison.png"):
                self.assertTrue((root / "results" / name).is_file())
            second = run_benchmark(**kwargs)
            self.assertEqual(first["summary"], second["summary"])
            self.assertEqual(first["final_summary"], second["final_summary"])
            self.assertEqual(first["runs"], second["runs"])
            self.assertIn("12 hands", (root / "results/report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
