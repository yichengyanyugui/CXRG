import logging

import torch
from torch import nn
from torchmetrics import MeanMetric
from transformers import AutoImageProcessor

from cxrg.data.model_batch import patient_prompts, unwrap_report, visual_batch
from cxrg.evaluation.finetune_metrics import attach_finetune_metric_state
from cxrg.training.mlrg_hooks import PretrainHooks, FinetuneHooks


class TrainingStage:
    def configure_stage(self, args, network, views, tokenizer):
        self.args = args
        self.network = network
        self.views = views
        self.tokenizer = tokenizer
        self.mylog = logging.getLogger("cxrg")
        self.image_processor = AutoImageProcessor.from_pretrained(args["rad_dino_path"])

    def configure_optimizers(self):
        pretrain = self.args["task"] == "pretrain"
        if pretrain:
            groups = [dict(params=[p for p in self.network.parameters() if p.requires_grad],
                           lr=self.args["pt_lr"])]
        else:
            # Fine-tune inherited visual/text modules at the stage-one learning rate.
            modules = (self.network.history, self.network.aligned.global_head, self.network.aligned.mvafm)
            transferred = [p for module in modules for p in module.parameters() if p.requires_grad]
            inherited = {id(p) for p in transferred}
            new = [p for p in self.network.parameters() if p.requires_grad and id(p) not in inherited]
            groups = [dict(params=transferred, lr=self.args["pt_lr"]), dict(params=new, lr=self.args["ft_lr"])]
        optimizer = torch.optim.AdamW(groups)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min" if pretrain else "max", factor=0.1, patience=self.args["lr_patience"])
        return dict(optimizer=optimizer, lr_scheduler=dict(scheduler=scheduler, monitor=self.args["monitor_metric"]))

    def on_save_checkpoint(self, checkpoint):
        checkpoint["cxrg"] = self.signature
        checkpoint["cxrg_training_config"] = {
            key: str(value) if isinstance(value, torch.device) else value
            for key, value in self.args.items()
        }

    def on_load_checkpoint(self, checkpoint):
        if checkpoint.get("cxrg") != self.signature:
            raise ValueError("The checkpoint architecture, training stage or retrieval bank differs")


class Pretrain(TrainingStage, PretrainHooks):
    def __init__(self, args, network, views, tokenizer, signature):
        super().__init__()
        self.configure_stage(args, network, views, tokenizer)
        self.signature = signature
        self.val_min_losses = {"loss": float("inf")}
        self.train_loss_metric = nn.ModuleDict({name: MeanMetric() for name in ("instance_loss", "mpc_loss", "loss")})
        self.val_loss_metric = nn.ModuleDict({name: MeanMetric() for name in ("instance_loss", "mpc_loss", "loss")})

    def forward(self, images, reports, patient_ids, view_positions):
        batch = visual_batch(images, patient_ids, view_positions, len(reports), self.views)
        return self.network(batch, [unwrap_report(text) for text in reports])


class Finetune(TrainingStage, FinetuneHooks):
    def __init__(self, args, network, views, tokenizer, signature):
        super().__init__()
        self.configure_stage(args, network, views, tokenizer)
        self.signature = signature
        attach_finetune_metric_state(self, args)

    def forward(self, images, patient_ids, view_positions, indications, prior_reports, reports=None, mode="train"):
        batch = visual_batch(images, patient_ids, view_positions, len(indications), self.views)
        indications, histories = patient_prompts(indications, prior_reports, self.args)
        return self.network(batch, indications, histories, reports if mode == "train" else None)
