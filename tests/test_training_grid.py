import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from scripts.train_k_grid import prepare_plan, execute_plan, write_grid
from cxrg.utils.config import ROOT, read_config


class TrainingGridTests(unittest.TestCase):
    def make_configs(self, folder):
        folder.mkdir()
        for stage in ("pretrain", "finetune"):
            cfg = read_config(ROOT / f"configs/{stage}/iu_xray_{stage}.yaml")
            (folder / f"{stage}.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
        return folder

    def test_four_independent_models_shared_pretrain_and_immutable_templates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            configs = self.make_configs(root / "templates")
            before = {p.name: p.read_bytes() for p in configs.iterdir()}
            plan = prepare_plan(configs, root / "grid")
            self.assertEqual(plan["training_ks"], [1, 3, 5, 7])
            self.assertEqual(plan["inference_ks"], [1, 3, 5, 7])
            stages = [job["name"] for job in plan["jobs"]]
            self.assertEqual(stages.count("pretrain"), 1)
            self.assertEqual(stages.count("build_index"), 1)
            self.assertLess(stages.index("probe_train_k7"), stages.index("finetune_k1"))
            stage1s, banks, destinations = set(), set(), set()
            for k in (1, 3, 5, 7):
                ft = read_config(plan["configs"][f"train_k{k}_finetune"])
                test = read_config(plan["configs"][f"train_k{k}_test"])
                self.assertEqual(ft["model"]["rag_topk"], k)
                self.assertEqual(ft["runtime"]["batch_size"], 2)
                self.assertEqual(ft["training"]["accumulate_grad_batches"], 1)
                self.assertEqual(test["runtime"]["batch_size"], 1)
                self.assertIsNone(ft["checkpoint"]["resume"])
                self.assertEqual(ft["checkpoint"], test["checkpoint"])
                stage1s.add(ft["checkpoint"]["stage1"])
                banks.add(ft["checkpoint"]["report_bank"])
                destinations.add(ft["checkpoint"]["stage2"])
                command = next(job["command"] for job in plan["jobs"] if job["name"] == f"evaluate_k{k}")
                self.assertEqual(command[command.index("--k-values")+1:command.index("--split")], ["1", "3", "5", "7"])
            self.assertEqual((len(stage1s), len(banks), len(destinations)), (1, 1, 4))
            self.assertEqual(read_config(plan["configs"]["pretrain"])["runtime"]["batch_size"], 8)
            self.assertEqual(before, {p.name: p.read_bytes() for p in configs.iterdir()})
            with self.assertRaises(FileExistsError):
                prepare_plan(configs, root / "grid")

    def test_failed_probe_stops_before_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan = prepare_plan(self.make_configs(root / "templates"), root / "grid")
            with patch("scripts.train_k_grid.run_with_live_log", side_effect=[0, 1]) as process:
                with self.assertRaises(RuntimeError):
                    execute_plan(plan)
            self.assertEqual(process.call_count, 2)
            state = json.loads((root / "grid/pipeline_status.json").read_text(encoding="utf-8"))
            self.assertEqual(state["status"], "failed")
            self.assertEqual(state["current_stage"], "probe_pretrain")
            self.assertEqual(state["completed"], ["check_inputs"])

    def test_matrix_preserves_all_cells_and_rejects_reference_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ks = [1, 3, 5, 7]
            for train_k in ks:
                folder = root / f"train_k{train_k}/inference_sensitivity/k_val"
                folder.mkdir(parents=True)
                (folder / "complete.json").write_text(json.dumps(dict(ks=ks, split="val", complete=True)))
                for inference_k in ks:
                    group = folder / f"k_{inference_k}"
                    (group / "generated_reports").mkdir(parents=True)
                    row = dict(training_k=train_k, inference_k=inference_k, split="val", samples=1,
                               chexbert_all_micro_p=(train_k * 10 + inference_k) / 100,
                               chexbert_all_micro_r=0, chexbert_all_micro_f1=0)
                    (group / "result.json").write_text(json.dumps(row))
                    (group / "generated_reports/val_reports_epoch-0.csv").write_text("dicom_id,labels,predictions\nsame_id,same_reference,generated\n")
            self.assertEqual(len(write_grid(root, ks, ks, require_complete=True)), 16)
            with (root / "grid_summary.csv").open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len({(r["training_k"], r["inference_k"]) for r in rows}), 16)
            markdown = (root / "训练推理K汇总.md").read_text(encoding="utf-8")
            self.assertIn("| 1 | 0.1100 | 0.1300 | 0.1500 | 0.1700 |", markdown)
            self.assertIn("| 7 | 0.7100 | 0.7300 | 0.7500 | 0.7700 |", markdown)
            changed = root / "train_k7/inference_sensitivity/k_val/k_7/generated_reports/val_reports_epoch-0.csv"
            changed.write_text("dicom_id,labels,predictions\nsame_id,different_reference,generated\n")
            with self.assertRaisesRegex(ValueError, "same sample IDs"):
                write_grid(root, ks, ks, require_complete=True)


if __name__ == "__main__":
    unittest.main()
