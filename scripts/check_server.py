"""Check actual server inputs, CUDA, imports and optionally real report evaluators."""
import argparse
import gc
import importlib
import json
import os
from pathlib import Path, PureWindowsPath
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cxrg.utils.config import read_config


def image_paths(value):
    if isinstance(value, dict):
        for key, child in value.items():
            if key == "image_path":
                yield from [child] if isinstance(child, str) else child
            else:
                yield from image_paths(child)
    elif isinstance(value, list):
        for child in value:
            yield from image_paths(child)


def check_files(cfg, all_images=True):
    errors = []
    file_keys = {"ann_path", "view_position_embed", "chexbert_path", "cvt2distilgpt2_path"}
    values = {**cfg["data"], **cfg["model"], **cfg["evaluation"]}
    for key, value in values.items():
        if not value or not (key.endswith("_path") or key in {"images_dir", "view_position_embed"}):
            continue
        path = (ROOT / value).resolve()
        if os.name != "nt" and PureWindowsPath(value).drive:
            errors.append(f"Windows path remains: {key}={value}")
        elif not (path.is_file() if key in file_keys else path.is_dir()):
            errors.append(f"Missing {key}: {path}")
    if errors:
        raise FileNotFoundError("\n".join(errors))
    for key in ("rad_dino_path", "cxr_bert_path", "distilgpt2_path", "bert_path", "radgraph_backbone_path"):
        folder = ROOT / values[key]
        if not (folder / "config.json").is_file():
            errors.append(f"Missing model config: {folder}/config.json")
        if key != "bert_path" and not any((folder / name).is_file() for name in
                ("model.safetensors", "pytorch_model.bin", "model.safetensors.index.json", "pytorch_model.bin.index.json")):
            errors.append(f"Missing model weights: {folder}")
    radgraph = ROOT / values["radgraph_path"]
    for name in ("config.json", "weights.th", "vocabulary"):
        if not (radgraph / name).exists():
            errors.append(f"Missing extracted RadGraph asset: {radgraph / name}")
    if not (ROOT / values["rad_dino_path"] / "preprocessor_config.json").is_file():
        errors.append("RAD-DINO preprocessor_config.json is missing")
    ann = json.loads((ROOT / values["ann_path"]).read_text(encoding="utf-8-sig"))
    for split in ("train", "val", "test"):
        if not ann.get(split):
            errors.append(f"Annotation split is empty or missing: {split}")
    paths = sorted(set(image_paths(ann)))
    selected = paths if all_images else paths[:10]
    missing = []
    for relative in selected:
        if PureWindowsPath(relative).drive or "\\" in relative or Path(relative).is_absolute():
            missing.append(f"Expected portable relative image path: {relative}")
        elif not (ROOT / values["images_dir"] / relative).is_file():
            missing.append(str(ROOT / values["images_dir"] / relative))
    if missing:
        errors.append(f"Invalid/missing images: {len(missing)}; examples:\n" + "\n".join(missing[:10]))
    if errors:
        raise ValueError("\n".join(errors))
    print(f"PASS: configs, model assets, annotation and {len(selected)} image paths", flush=True)
    print("Annotation rows:", {split: len(ann[split]) for split in ("train", "val", "test")}, flush=True)


def smoke_metrics(cfg):
    import torch
    from cxrg.evaluation.legacy_metrics.Radgraph import F1RadGraph
    from cxrg.evaluation.legacy_metrics.f1chexbert import F1CheXbert
    from pycocoevalcap.meteor.meteor import Meteor
    evaluation = {key: str(ROOT / value) for key, value in cfg["evaluation"].items()}
    reports = ["No pleural effusion or pneumothorax. Mild cardiomegaly."]
    with torch.inference_mode():
        print("Checking actual RadGraph inference on CPU...", flush=True)
        metric = F1RadGraph(reward_level="partial", batch_size=1, cuda=-1,
                           model_path=evaluation["radgraph_path"], backbone_path=evaluation["radgraph_backbone_path"])
        result = metric(refs=reports, hyps=reports)[0]
        if not float(result) > 0:
            raise RuntimeError("RadGraph smoke check returned no matching entities")
        del metric
        gc.collect()
        print("Checking actual CheXbert inference on CPU...", flush=True)
        metric = F1CheXbert(device="cpu", model_checkpoint=evaluation["bert_path"],
                           tokenizer_checkpoint=evaluation["bert_path"], chexbert_checkpoint=evaluation["chexbert_path"])
        metric.get_label(reports[0])
        del metric
        gc.collect()
    print("Checking actual Java METEOR inference...", flush=True)
    metric = Meteor()
    try:
        score, _ = metric.compute_score({0: reports}, {0: reports})
        if not float(score) > 0:
            raise RuntimeError("METEOR smoke check failed")
    finally:
        del metric
        gc.collect()
    print("PASS: actual CPU RadGraph/CheXbert and Java METEOR inference", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--files-only", action="store_true")
    parser.add_argument("--sample-images", action="store_true", help="Only check 10 paths instead of all image paths")
    parser.add_argument("--smoke-metrics", action="store_true")
    args = parser.parse_args()
    cfg = read_config(args.config)
    check_files(cfg, all_images=not args.sample_images)
    if args.files_only:
        return
    for name in ("torch", "torchvision", "transformers", "faiss", "pytorch_lightning", "torchmetrics",
                 "matplotlib", "radgraph", "cxrg.runtime.runner"):
        module = importlib.import_module(name)
        print(f"PASS: import {name} {getattr(module, '__version__', '')}", flush=True)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable: check the selected Python environment, NVIDIA driver and GPU allocation")
    device = torch.cuda.get_device_properties(0)
    tensor = torch.ones((32, 32), device="cuda")
    if (tensor @ tensor).sum().item() != 32768:
        raise RuntimeError("CUDA kernel check failed")
    torch.cuda.synchronize()
    print(f"PASS: GPU {device.name}, {device.total_memory / 1024**3:.1f} GiB, PyTorch CUDA {torch.version.cuda}", flush=True)
    java = shutil.which("java")
    if not java:
        raise RuntimeError("Java is required for METEOR; install an OpenJDK runtime")
    subprocess.run([java, "-version"], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    print("PASS: Java", flush=True)
    if args.smoke_metrics:
        smoke_metrics(cfg)
    print("Server checks passed. This checks availability, not a completed training experiment.", flush=True)


if __name__ == "__main__":
    main()
