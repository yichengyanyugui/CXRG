"""Run one IU X-Ray ablation stage with isolated outputs."""
import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cxrg.utils.config import read_config


def experiment_config(variant, stage, output, pretrain_epochs):
    first_stage = stage in {"pretrain", "build_index"}
    if first_stage and variant != "no_mvafm":
        raise ValueError("Only no_mvafm needs separate pretraining and indexing. Other variants share the full bank.")
    config_stage = "pretrain" if first_stage else "finetune"
    cfg = read_config(ROOT / f"configs/{config_stage}/iu_xray_{config_stage}.yaml")
    cfg["experiment"].update(task=stage, ablation_variant=variant)
    folder = Path(output) / variant
    ck = cfg["checkpoint"]
    ck.update(stage2=str(folder / "finetune/best_model.ckpt"), test_ckpt_path=None, resume=None, load="")
    if variant == "no_mvafm":
        ck.update(stage1=str(folder / "pretrain/best_model.ckpt"), report_bank=str(folder / "train_report_bank"))
    if stage == "pretrain":
        cfg["runtime"]["epochs"] = pretrain_epochs
    return cfg


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=["full", "no_mvafm", "no_verm", "no_mmfm", "no_count"])
    parser.add_argument("stage", choices=["pretrain", "build_index", "finetune", "test"])
    parser.add_argument("--output-root", default="results/iu_xray/flowchart_v1/ablations")
    parser.add_argument("--pretrain-epochs", type=int, default=50)
    args = parser.parse_args()
    from cxrg.runtime.runner import run
    logging.basicConfig(level=logging.INFO)
    run(experiment_config(args.variant, args.stage, args.output_root, args.pretrain_epochs))
