import argparse
import json
import logging
from pathlib import Path

import pytorch_lightning as pl
import torch

from cxrg.data.annotation import load_pretrain_split_items
from cxrg.data.example_builder import has_valid_factual_serialization
from cxrg.data.patient_context import parse_patient_id_from_image_path
from cxrg.models.cxrg_model import AlignmentModel, ReportGenerator
from cxrg.retrieval.report_bank import ReportBank, build_bank, file_hash
from cxrg.runtime.tokenizer_factory import build_tokenizer
from cxrg.training.stages import Finetune, Pretrain
from cxrg.utils.config import ROOT, read_config


ABLATION_VARIANTS = ("full", "no_count", "no_verm", "no_mmfm", "no_mvafm")
MODEL_REVISION = "flowchart_v1"


def read_views(path):
    mapping = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    views = {key.upper(): int(value) for key, value in mapping.items()}
    views.setdefault("UNK", max(views.values(), default=-1) + 1)
    return views


def index_records(args):
    seen = set()
    for item in load_pretrain_split_items(args, "train"):
        if not has_valid_factual_serialization(item):
            continue
        study_key = parse_patient_id_from_image_path(item["anchor_scan"]["image_path"][0])
        if study_key in seen or not item["findings"].strip():
            continue
        seen.add(study_key)
        yield study_key.split("_", 1)[0], study_key, item["findings"].strip().lower()


def prepare_trainer(args, destination, extra_callbacks=()):
    direction = "min" if args["task"] == "pretrain" else "max"
    checkpoint = pl.callbacks.ModelCheckpoint(dirpath=str(destination.parent), filename=destination.stem,
                                              monitor=args["monitor_metric"], mode=direction,
                                              save_top_k=1, save_last=True, enable_version_counter=False)
    early_stop = pl.callbacks.EarlyStopping(monitor=args["monitor_metric"], mode=direction,
                                           patience=args["early_stop_patience"])
    gpu = args["device"].type == "cuda"
    use_bf16 = gpu and args["bf16"] and torch.cuda.is_bf16_supported()
    return pl.Trainer(accelerator="gpu" if gpu else "cpu", devices=1,
                      precision="bf16-mixed" if use_bf16 else "32-true",
                      callbacks=[checkpoint, early_stop, pl.callbacks.LearningRateMonitor(logging_interval="epoch"),
                                 *extra_callbacks],
                      default_root_dir=str(destination.parent), max_epochs=args["epochs"],
                      gradient_clip_val=args["gradient_clip"], accumulate_grad_batches=args["accumulate_grad_batches"],
                      check_val_every_n_epoch=1, deterministic=True, benchmark=False)


def run(cfg, *, test_only_ablation=None, inference_k=None, inference_output=None, inference_split="test"):
    stage = cfg["experiment"]["task"]
    if stage not in {"pretrain", "build_index", "finetune", "test"}:
        raise ValueError(f"Unknown stage {stage}")
    args = {k: v for group in cfg.values() for k, v in group.items()}
    if args.get("is_indication", False):
        raise ValueError("The flowchart uses previous reports only; set model.is_indication to false")
    args.setdefault("mpc_loss_weight", 1.0)
    variant = args.get("ablation_variant", "full")
    if variant not in ABLATION_VARIANTS:
        raise ValueError(f"Unknown ablation variant: {variant}")
    sensitivity = inference_output is not None
    if sensitivity or inference_k is not None or inference_split != "test":
        if stage != "test" or variant != "full" or test_only_ablation is not None:
            raise ValueError("Inference sensitivity requires the full model and the test entry point")
        if not sensitivity or type(inference_k) is not int or inference_k < 1:
            raise ValueError("Supply a positive inference_k and a separate inference_output directory")
        if inference_split not in {"val", "test"}:
            raise ValueError("Inference split must be val or test")
    args["inference_split"] = inference_split
    if test_only_ablation is not None:
        if stage != "test" or variant != "full":
            raise ValueError("Test-only ablation requires a test config for the full model")
        if test_only_ablation not in ABLATION_VARIANTS:
            raise ValueError(f"Unknown test-only ablation: {test_only_ablation}")
    for key in ("ann_path", "images_dir", "view_position_embed", "rad_dino_path", "cxr_bert_path",
                "distilgpt2_path", "cvt2distilgpt2_path", "chexbert_path", "bert_path", "radgraph_path",
                "radgraph_backbone_path"):
        if args.get(key):
            args[key] = str((ROOT / args[key]).resolve())
    args.setdefault("cvt2distilgpt2_path", None)
    args["monitor_metric"] = "val_epoch_loss" if stage == "pretrain" else "RCB"
    device = args["device"]
    args["device"] = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device)
    pl.seed_everything(args["seed"], workers=True)
    ck = cfg["checkpoint"]
    stage1, bank_dir, stage2 = (ROOT / ck[key] for key in ("stage1", "report_bank", "stage2"))
    test_dir = stage2.parent / "inference_ablations" / test_only_ablation if test_only_ablation else stage2.parent
    if sensitivity:
        test_dir = Path(inference_output).resolve()
        if test_dir == stage2.parent.resolve():
            raise ValueError("Sensitivity output must be separate from training output")
        test_dir.mkdir(parents=True, exist_ok=True)
    args["exp_dir_trial"] = str(test_dir)
    if stage == "pretrain" and args["batch_size"] < 2:
        raise ValueError("Use at least two anchors per contrastive training batch")
    views = read_views(args["view_position_embed"])
    num_views = max(views.values()) + 1
    signature = {k: args[k] for k in ("hidden_size", "num_heads", "text_encoder_num_layers",
                                      "text_max_length", "rad_dino_path", "cxr_bert_path")}
    signature.update(stage="pretrain", views=views, model_revision=MODEL_REVISION,
                     mpc_loss_weight=args["mpc_loss_weight"], temperature=args["temperature"])
    if variant == "no_mvafm":
        signature["ablation_variant"] = variant
    network = AlignmentModel(args, num_views)
    if stage == "pretrain":
        args["report_style"] = "report"  # Revised stage-one target is the current Findings.
        model = Pretrain(args, network, views, build_tokenizer(args), signature)
        destination = stage1
    else:
        payload = torch.load(stage1, map_location="cpu")
        if payload.get("cxrg") != signature:
            raise ValueError("Stage-one checkpoint does not match the flowchart configuration. "
                             "Pretrain with MPC, then rebuild the report bank using that checkpoint.")
        network.load_state_dict({k[len("network."):]: v for k, v in payload["state_dict"].items()
                                 if k.startswith("network.")}, strict=True)
        del payload
        digest = file_hash(stage1)
        if stage == "build_index":
            encoder = network.text.eval().to(args["device"])
            del network
            build_bank(bank_dir, index_records(args), encoder.cls, args["hidden_size"], args["max_sentences"],
                       args["index_batch_size"], digest)
            return
        bank = ReportBank(bank_dir, digest)
        tokenizer = build_tokenizer(args)
        network = ReportGenerator(network, args, num_views, bank, tokenizer)
        if sensitivity:
            # Keep cfg and its training K unchanged; override this non-parameter attribute only.
            network.k = inference_k
        if test_only_ablation:
            network.variant = test_only_ablation
            network.aligned.mean_views = test_only_ablation == "no_mvafm"
        signature = dict(stage="finetune", stage1_sha256=digest, bank_sha256=file_hash(bank_dir / "metadata.json"),
                         decoder=args["distilgpt2_path"], model_revision=MODEL_REVISION,
                         is_prior_report=args["is_prior_report"], report_style=args["report_style"])
        if variant != "full":
            signature["ablation_variant"] = variant
        model = Finetune(args, network, views, tokenizer, signature)
        destination = stage2
    try:
        callbacks = []
        if sensitivity:
            from cxrg.evaluation.inference_evidence import InferenceEvidenceLogger
            callbacks.append(InferenceEvidenceLogger(test_dir))
            model.test_report_logger.split = f"{inference_split}_reports"
        trainer = prepare_trainer(args, test_dir / destination.name
                                  if test_only_ablation or sensitivity else destination, callbacks)
        if stage == "test":
            return trainer.test(model, ckpt_path=str(destination))
        resume = ck.get("resume")
        trainer.fit(model, ckpt_path=str(ROOT / resume) if resume else None)
    finally:
        if stage in {"finetune", "test"}:
            bank.close()


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="CXRG on the MLRG training and generation pipeline")
    parser.add_argument("--config", required=True)
    parser.add_argument("--test-only-ablation", choices=ABLATION_VARIANTS,
                        help="Test the full checkpoint with one inference switch; full is the control")
    options = parser.parse_args()
    run(read_config(options.config), test_only_ablation=options.test_only_ablation)
