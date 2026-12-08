"""Paired IU X-Ray study-level comparisons from test report CSVs."""
import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from pycocoevalcap.rouge.rouge import Rouge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cxrg.data.annotation import load_finetune_split_items
from cxrg.data.example_builder import has_valid_factual_serialization
from cxrg.utils.config import read_config


def read_reports(path, expected):
    reports = {}
    with open(path, encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"dicom_id", "report", "labels"}.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing report columns in {path}")
        for row in reader:
            key = row["dicom_id"]
            if key in reports or row["report"] is None or not row["labels"]:
                raise ValueError(f"Invalid or duplicate row in {path}: {key}")
            reports[key] = (row["labels"], row["report"])
    if set(reports) != expected:
        raise ValueError(f"{path} does not cover exactly the configured test anchors")
    return reports


def study_indices(ids):
    groups = defaultdict(list)
    for i, key in enumerate(ids):
        match = re.match(r"^(CXR\d+)_", Path(key.replace("\\", "/")).name)
        if not match:
            raise ValueError(f"Unrecognized IU X-Ray DICOM ID: {key}")
        groups[match[1]].append(i)
    if len(groups) < 2:
        raise ValueError("At least two paired studies are required")
    return list(groups.values())


def score(reports, ids, groups, clinical):
    refs, hyps = zip(*(reports[key] for key in ids))
    def normalize(s):
        return re.sub(" +", " ", s.replace(".", " ."))
    rouge = Rouge()
    scores = {"ROUGE-L": [rouge.calc_score([normalize(h)], [normalize(r)]) if h.strip() else 0.
                          for h, r in zip(hyps, refs)]}
    if clinical is not None:
        import torch
        values = np.zeros(len(refs))
        valid = [i for i, h in enumerate(hyps) if h.strip()]
        with torch.inference_mode():
            for start in range(0, len(valid), 16):
                idx = valid[start:start+16]
                _, rewards, _, _ = clinical(refs=[refs[i] for i in idx], hyps=[hyps[i] for i in idx])
                values[idx] = rewards
        scores["RadGraph-partial"] = values
    return {name: np.array([np.mean(np.asarray(values)[idx]) for idx in groups])
            for name, values in scores.items()}


def paired_test(delta, draws, seed):
    # Each resampled or swapped element contains all anchors of one study.
    rng = np.random.default_rng(seed)
    observed = delta.mean()
    samples = np.empty(draws)
    exceed = 0
    for start in range(0, draws, 256):
        n = min(256, draws-start)
        shape = (n, len(delta))
        samples[start:start+n] = delta[rng.integers(len(delta), size=shape)].mean(axis=1)
        signs = rng.integers(2, size=shape) * 2 - 1
        null = (signs * delta).mean(axis=1)
        exceed += np.count_nonzero(np.abs(null) >= abs(observed) - 1e-14)
    low, high = np.quantile(samples, [.025, .975])
    return float(low), float(high), (1 + exceed) / (1 + draws)


def adjust_holm(rows):
    order = sorted(rows, key=lambda row: row["p_raw"])
    adjusted = 0.
    for i, row in enumerate(order):
        adjusted = max(adjusted, (len(rows)-i) * row["p_raw"])
        row["p_holm"] = min(1., adjusted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", required=True, type=Path)
    parser.add_argument("--compare", required=True, nargs="+", type=Path)
    parser.add_argument("--config", default=ROOT/"configs/finetune/iu_xray_finetune.yaml", type=Path)
    parser.add_argument("--radgraph", action="store_true", help="Also test clinical RadGraph partial F1")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=9233)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("--draws must be positive")
    files = [p.resolve() for p in [args.full, *args.compare]]
    if len(set(files)) != len(files) or args.out.resolve() in files:
        parser.error("Use distinct input and output files")
    cfg = read_config(args.config)
    data = dict(cfg["data"], ann_path=ROOT/cfg["data"]["ann_path"])
    expected = {x["id"] for x in load_finetune_split_items(data, "test") if has_valid_factual_serialization(x)}
    ids = sorted(expected)
    groups = study_indices(ids)
    full = read_reports(args.full, expected)
    clinical = None
    if args.radgraph:
        from cxrg.evaluation.legacy_metrics.Radgraph import F1RadGraph
        weights = ROOT / cfg["checkpoint"].get("ckpt_zoo_dir", "")
        ev = cfg["evaluation"]
        clinical = F1RadGraph(reward_level="partial", model_path=str(weights/ev["radgraph_path"]),
                              backbone_path=str(weights/ev["radgraph_backbone_path"])).eval()
    baseline = score(full, ids, groups, clinical)
    rows = []
    for path in args.compare:
        other = read_reports(path, expected)
        if any(full[k][0] != other[k][0] for k in ids):
            raise ValueError(f"Reference text mismatch in {path}")
        for metric, values in score(other, ids, groups, clinical).items():
            delta = baseline[metric] - values
            low, high, p = paired_test(delta, args.draws, args.seed)
            rows.append(dict(full=str(args.full), comparison=str(path), metric=metric, studies=len(groups),
                             anchors=len(ids), full_mean=baseline[metric].mean(), comparison_mean=values.mean(),
                             full_minus_comparison=delta.mean(), ci95_low=low, ci95_high=high, p_raw=p,
                             seed=args.seed, draws=args.draws))
    adjust_holm(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} comparisons over {len(groups)} paired studies to {args.out}")


if __name__ == "__main__":
    main()
