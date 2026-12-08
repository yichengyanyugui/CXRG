"""Generate Linux/server configs without changing local Windows configs."""
import argparse
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cxrg.utils.config import read_config


def server_configs(dataset, data_root, checkpoint_root=None, workers=0):
    data_root = Path(data_root).expanduser().resolve()
    checkpoints = Path(checkpoint_root).expanduser().resolve() if checkpoint_root else data_root / "checkpoints"
    configs = {}
    for stage in ("pretrain", "build_index", "finetune", "test"):
        base = "pretrain" if stage in {"pretrain", "build_index"} else "finetune"
        cfg = read_config(ROOT / f"configs/{base}/{dataset}_{base}.yaml")
        cfg["experiment"].update(task=stage, ablation_variant="full")
        cfg["data"].update(images_dir=str(data_root),
                           ann_path=str(data_root / "radiology report" / f"{dataset}_annotation.json"),
                           view_position_embed=str(data_root / "radiology report/view_position.json"))
        cfg["model"].update(
            rad_dino_path=str(checkpoints / "microsoft/rad-dino"),
            cxr_bert_path=str(checkpoints / "microsoft/BiomedVLP-CXR-BERT-specialized"),
            distilgpt2_path=str(checkpoints / "distilbert/distilgpt2"),
            cvt2distilgpt2_path=str(checkpoints / "mimic_cxr_jpg_chen/cvt_21_to_gpt2/epoch=8-val_chen_cider=0.425092.ckpt"))
        cfg["evaluation"].update(
            bert_path=str(checkpoints / "bert-base-uncased"),
            chexbert_path=str(checkpoints / "chexbert.pth"),
            radgraph_backbone_path=str(checkpoints / "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext"),
            radgraph_path=str(checkpoints / "radgraph"))
        output = ROOT / "results" / dataset / "server_default"
        cfg["checkpoint"].update(stage1=str(output / "pretrain/best_model.ckpt"),
                                 stage2=str(output / "finetune/best_model.ckpt"),
                                 report_bank=str(output / "train_report_bank"), resume=None)
        cfg["runtime"].update(device="cuda", num_workers=workers)
        configs[stage] = cfg
    return configs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["iu_xray", "mimic_cxr"], default="iu_xray")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--checkpoint-root", help="Defaults to DATA_ROOT/checkpoints")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.workers < 0:
        parser.error("--workers must be nonnegative")
    output = args.output_dir or ROOT / "configs/server" / args.dataset
    output.mkdir(parents=True, exist_ok=True)
    configs = server_configs(args.dataset, args.data_root, args.checkpoint_root, args.workers)
    for stage, cfg in configs.items():
        path = output / f"{stage}.yaml"
        path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
        print(path)
    print("Configs created. Check inputs before training with scripts/check_server.py.")


if __name__ == "__main__":
    main()
