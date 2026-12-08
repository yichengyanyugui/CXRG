"""Evaluate inference K with one fixed full-model checkpoint (no training)."""
import argparse
import copy
import csv
import gc
import hashlib
import json
import logging
import math
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cxrg.utils.config import read_config
from scripts.export_sensitivity_metrics import render_summary


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def preflight(cfg):
    """Fail before model allocation rather than silently using old training settings."""
    import torch
    paths = {name: (ROOT / cfg["checkpoint"][name]).resolve()
             for name in ("stage1", "stage2", "report_bank")}
    required = [paths["stage1"], paths["stage2"],
                *[paths["report_bank"] / name for name in ("metadata.json", "reports.faiss", "sentences.npy")]]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing trained model / retrieval bank:\n" + "\n".join(missing))
    fingerprints = {str(p): sha256(p) for p in required}
    for stage in ("stage1", "stage2"):
        payload = torch.load(paths[stage], map_location="cpu")
        signature = payload.get("cxrg", {})
        if signature.get("model_revision") != "flowchart_v1":
            raise ValueError(f"{stage} is not a flowchart_v1 checkpoint; retrain rather than bypass validation")
        if signature.get("ablation_variant", "full") != "full":
            raise ValueError("Sensitivity requires the complete model checkpoint")
        if stage == "stage2":
            if signature["stage1_sha256"] != fingerprints[str(paths["stage1"])]:
                raise ValueError("Stage-two checkpoint belongs to a different stage-one model")
            if signature["bank_sha256"] != fingerprints[str(paths["report_bank"] / "metadata.json")]:
                raise ValueError("Stage-two checkpoint belongs to a different retrieval bank")
            training = payload.get("cxrg_training_config", {})
        del payload
    expected = {**cfg["model"], **cfg["runtime"], **cfg["data"]}
    # Paths may be relocated; non-path settings must still match the trained experiment.
    for key in ("rag_topk", "reject_threshold", "max_sentences", "num_beams", "max_length",
                "is_prior_report", "is_prior_scan", "is_multiview_learning", "is_indication",
                "report_style", "data_name", "seed"):
        if key in training and training[key] != expected[key]:
            raise ValueError(f"Config {key}={expected[key]!r} differs from checkpoint {training[key]!r}")
    metadata = json.loads((paths["report_bank"] / "metadata.json").read_text(encoding="utf-8"))
    if metadata["stage1_sha256"] != fingerprints[str(paths["stage1"])]:
        raise ValueError("Bank belongs to a different stage-one checkpoint")
    annotation = (ROOT / cfg["data"]["ann_path"]).resolve()
    fingerprints[str(annotation)] = sha256(annotation)
    return dict(fingerprints=fingerprints,
                training_k=training.get("rag_topk", cfg["model"]["rag_topk"]),
                training_k_source="checkpoint" if "rag_topk" in training else "config (unverified)")


def read_reports(directory, split):
    paths = sorted((Path(directory) / "generated_reports").glob(f"{split}_reports_epoch-*.csv"))
    if not paths:
        raise RuntimeError("No generated report CSV")
    all_rows = []
    for path in paths:
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if len({r["dicom_id"] for r in rows}) != len(rows):
            raise RuntimeError("Duplicate report IDs")
        all_rows.append({r["dicom_id"]: r for r in rows})
    if any(rows != all_rows[0] for rows in all_rows[1:]):
        raise RuntimeError("Conflicting generated report CSVs")
    return all_rows[0]


def write_summary(output, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (output / "summary.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (output / "结果汇总.md").write_text(render_summary(rows), encoding="utf-8")
    plot_summary(output, rows)


def plot_summary(output, rows):
    """Export actual measured values only; leave missing metrics blank."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = [row["inference_k"] for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), constrained_layout=True)
    for metric, label, color in [("F1-Radgraph-partial", "RadGraph F1", "#0072B2"),
                                  ("chexbert_all_micro_f1", "CheXbert micro F1", "#D55E00"),
                                  ("chen_bleu_4", "BLEU-4", "#009E73")]:
        available = [row for row in rows if metric in row]
        if available:
            axes[0].plot([row["inference_k"] for row in available], [row[metric] for row in available],
                         marker="o", label=label, color=color)
    axes[0].set_ylabel("Score")
    axes[0].set_ylim(0, 1)
    if axes[0].lines:
        axes[0].legend(frameon=False, fontsize=8)
    axes[1].plot(x, [row["mean_retrieved"] for row in rows], "o--", label="Retrieved", color="#999999")
    axes[1].plot(x, [row["mean_retained"] for row in rows], "o-", label="Retained", color="#0072B2")
    axes[1].set_ylabel("Mean evidence reports per sample")
    axes[1].set_ylim(bottom=0)
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.set_xlabel("Inference retrieval count K")
        ax.set_xticks(x)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle(f"Fixed checkpoint, training K={rows[0]['training_k']}, "
                 f"threshold={rows[0]['reject_threshold']}, split={rows[0]['split']}", fontsize=10)
    fig.savefig(output / "k_sensitivity.png", dpi=300)
    fig.savefig(output / "k_sensitivity.svg")
    plt.close(fig)


def sweep(cfg, ks, split, output, resume=False):
    import torch
    from cxrg.runtime.runner import run
    ks = list(ks)
    if not ks or any(type(k) is not int or k < 1 for k in ks) or len(set(ks)) != len(ks):
        raise ValueError("K values must be distinct positive integers")
    if split not in {"val", "test"}:
        raise ValueError("Use val or test")
    cfg = copy.deepcopy(cfg)
    cfg["experiment"].update(task="test")
    if cfg["experiment"].get("ablation_variant", "full") != "full":
        raise ValueError("Use the full-model config")
    cfg["checkpoint"]["resume"] = None
    output = Path(output).resolve()
    identity = dict(protocol="fixed_checkpoint_inference_k_v1", config=cfg, ks=ks, split=split,
                    **preflight(cfg))
    source_paths = sorted((ROOT / "cxrg").rglob("*.py")) + [Path(__file__)]
    identity["code_sha256"] = {str(p.relative_to(ROOT)): sha256(p) for p in source_paths}
    manifest = output / "manifest.json"
    if output.exists() and any(output.iterdir()):
        if not resume or not manifest.is_file():
            raise FileExistsError("Output is not empty; use a new directory or --resume with the same experiment")
        if json.loads(manifest.read_text(encoding="utf-8")) != identity:
            raise ValueError("Cannot resume: experiment configuration, files or code changed")
    output.mkdir(parents=True, exist_ok=True)
    save_json(manifest, identity)
    summaries, reference = [], None
    for k in ks:
        folder = output / f"k_{k}"
        result_path = folder / "result.json"
        if result_path.exists() and resume:
            row = json.loads(result_path.read_text(encoding="utf-8"))
        else:
            if folder.exists() and any(folder.iterdir()):
                raise FileExistsError(f"Incomplete run at {folder}; preserve it and use a fresh output root")
            logging.info("Inference K=%s, split=%s, fixed threshold=%s", k, split, cfg["model"]["reject_threshold"])
            scores = run(cfg, inference_k=k, inference_output=folder, inference_split=split)[0]
            scores = {name: float(value) for name, value in scores.items()}
            if not all(math.isfinite(v) for v in scores.values()):
                raise RuntimeError(f"Non-finite evaluation metric for K={k}")
            evidence = json.loads((folder / "evidence_summary.json").read_text(encoding="utf-8"))
            row = dict(inference_k=k, training_k=identity["training_k"], split=split,
                       reject_threshold=cfg["model"]["reject_threshold"], **scores, **evidence)
        reports = read_reports(folder, split)
        current = {key: value["labels"] for key, value in reports.items()}
        if len(reports) != row["samples"]:
            raise RuntimeError("Evidence count and generated report count disagree")
        if reference is not None and current != reference:
            raise RuntimeError("K runs must evaluate exactly the same samples and reference reports")
        reference = current
        save_json(result_path, row)
        summaries.append(row)
        write_summary(output, summaries)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    # Confirm all checkpoint/bank/annotation files stayed unchanged throughout evaluation.
    if preflight(cfg) != {key: identity[key] for key in ("fingerprints", "training_k", "training_k_source")}:
        raise RuntimeError("Experiment inputs changed during inference")
    save_json(output / "complete.json", dict(ks=ks, split=split, complete=True))
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs/test/iu_xray_test.yaml"))
    parser.add_argument("--k-values", type=int, nargs="+", default=[1, 3, 5, 7])
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--output-root")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    options = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    cfg = read_config(options.config)
    if options.check_only:
        print(json.dumps(preflight(cfg), ensure_ascii=False, indent=2))
        return
    output = options.output_root or str((ROOT / cfg["checkpoint"]["stage2"]).parent /
                                       "inference_sensitivity" / f"k_{options.split}_{datetime.now():%Y%m%d_%H%M%S}")
    sweep(cfg, options.k_values, options.split, output, options.resume)


if __name__ == "__main__":
    main()
