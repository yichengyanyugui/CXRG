import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml

from scripts import paired_significance as stats
from scripts.run_ablation import experiment_config


class PairedStatisticsTests(unittest.TestCase):
    def test_groups_and_holm(self):
        self.assertEqual(stats.study_indices(["CXR1_a.png", "CXR2_a.png", "CXR1_b.png"]), [[0, 2], [1]])
        self.assertEqual(stats.paired_test(np.zeros(3), 123, 5), (0., 0., 1.))
        rows = [dict(p_raw=p) for p in (.06, .02, .01)]
        stats.adjust_holm(rows)
        np.testing.assert_allclose([r["p_holm"] for r in rows], [.06, .04, .03])
        mean = experiment_config("no_mvafm", "build_index", "results/smoke", 1)
        test = experiment_config("no_mvafm", "test", "results/smoke", 1)
        self.assertEqual(mean["checkpoint"]["stage1"], test["checkpoint"]["stage1"])
        self.assertEqual(mean["checkpoint"]["report_bank"], test["checkpoint"]["report_bank"])
        self.assertIsNone(test["checkpoint"]["test_ckpt_path"])

    def test_cli_pairs_shuffled_anchors_and_rejects_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            ids = [f"NLMCXR_png/CXR{i}_{v}.png" for i in range(4) for v in ("a","b")]
            annotation = {"test": [dict(id=k, anchor_scan={"image_path":[k]},
                                        auxiliary_references={"image_path":["side.png"]},
                                        findings_factual_serialization=["finding"]) for k in ids]}
            ann = folder/"ann.json"
            ann.write_text(json.dumps(annotation), encoding="utf8")
            cfg = folder/"config.yaml"
            cfg.write_text(yaml.safe_dump({"data":{"data_name":"twoview_cxr","ann_path":str(ann)}}), encoding="utf8")
            def write(name, keys, hypothesis):
                path = folder/name
                with path.open("w", newline="", encoding="utf8") as stream:
                    wr = csv.writer(stream)
                    wr.writerow(["dicom_id","labels","report"])
                    wr.writerows((k, "clear lungs", hypothesis) for k in keys)
                return path
            baseline = write("full.csv", ids, "clear lungs")
            ablated = write("other.csv", reversed(ids), "opacity")
            result = folder/"stats.csv"
            args = ["paired_significance", "--config", str(cfg), "--full", str(baseline),
                    "--compare", str(ablated), "--draws", "200", "--out", str(result)]
            with patch.object(sys, "argv", args):
                stats.main()
                with result.open(encoding="utf-8-sig") as stream:
                    row = next(csv.DictReader(stream))
                self.assertEqual((row["studies"],row["anchors"]), ("4","8"))
                self.assertAlmostEqual(float(row["full_minus_comparison"]), 1.)
                write("other.csv", ids[:-1], "opacity")
                with self.assertRaisesRegex(ValueError, "test anchors"):
                    stats.main()
