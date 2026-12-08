"""Short, isolated training/validation probe; never saves a training checkpoint."""
import argparse
import copy
import json
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def probe(cfg, output, train_batches=20, val_batches=4, require_cuda=True):
    import torch
    import pytorch_lightning as pl
    from cxrg.runtime import runner

    if train_batches < 3 or val_batches < 1:
        raise ValueError("Probe requires at least 3 training and 1 validation batches")
    if require_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the server memory probe")
    cfg = copy.deepcopy(cfg)
    stage = cfg["experiment"]["task"]
    if stage not in ("pretrain", "finetune"):
        raise ValueError("Probe only supports pretrain/finetune")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    cfg["checkpoint"]["resume"] = None
    cfg["checkpoint"]["stage2"] = str(output / "unused_stage2.ckpt")
    if stage == "pretrain":
        cfg["checkpoint"]["stage1"] = str(output / "unused_stage1.ckpt")
    cfg["runtime"]["epochs"] = 1
    if require_cuda:
        cfg["runtime"]["device"] = "cuda"
    result = dict(status="running", stage=stage, batch_size=cfg["runtime"]["batch_size"],
                  accumulation=cfg["training"]["accumulate_grad_batches"], training_k=cfg["model"]["rag_topk"],
                  requested_train_batches=train_batches, requested_val_batches=val_batches,
                  scope="Short train + validation (including evaluators); not an all-data memory guarantee")
    gpu = require_cuda or cfg["runtime"]["device"] == "cuda"

    class Measurement(pl.Callback):
        def __init__(self):
            self.count = self.val_count = self.timed_samples = 0
            self.start = self.end = None

        def on_fit_start(self, trainer, module):
            if gpu:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()

        def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
            if gpu:
                torch.cuda.synchronize()
            self.count += 1
            # Discard the first two batches; retain data-loading time thereafter.
            if self.count == 2:
                self.start = time.perf_counter()
            elif self.count > 2:
                self.timed_samples += len(batch[0])
                self.end = time.perf_counter()

        def on_validation_batch_end(self, trainer, module, outputs, batch, batch_idx, dataloader_idx=0):
            self.val_count += 1

    measurement = Measurement()

    def make_trainer(args, destination, extra_callbacks=()):
        bf16 = gpu and args["bf16"] and torch.cuda.is_bf16_supported()
        return pl.Trainer(accelerator="gpu" if gpu else "cpu", devices=1,
                          precision="bf16-mixed" if bf16 else "32-true", max_epochs=1,
                          limit_train_batches=train_batches, limit_val_batches=val_batches,
                          num_sanity_val_steps=0, enable_checkpointing=False, logger=False,
                          default_root_dir=str(output), callbacks=[measurement, *extra_callbacks],
                          gradient_clip_val=args["gradient_clip"],
                          accumulate_grad_batches=args["accumulate_grad_batches"], deterministic=True)

    original = runner.prepare_trainer
    started = time.perf_counter()
    try:
        runner.prepare_trainer = make_trainer
        runner.run(cfg)
        if measurement.count < 1 or measurement.val_count < 1:
            raise RuntimeError("Probe did not exercise both training and validation")
        result["status"] = "passed"
    except BaseException as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        runner.prepare_trainer = original
        result.update(train_batches=measurement.count, val_batches=measurement.val_count,
                      wall_seconds=time.perf_counter() - started)
        if measurement.start is not None and measurement.end is not None:
            result["train_samples_per_second_after_warmup"] = measurement.timed_samples / (measurement.end - measurement.start)
        if gpu:
            result.update(peak_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3,
                          peak_reserved_gib=torch.cuda.max_memory_reserved() / 1024**3,
                          device_total_gib=torch.cuda.get_device_properties(0).total_memory / 1024**3)
        (output / "probe.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    from cxrg.utils.config import read_config
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--train-batches", type=int, default=20)
    parser.add_argument("--val-batches", type=int, default=4)
    args = parser.parse_args()
    probe(read_config(args.config), args.output, args.train_batches, args.val_batches)


if __name__ == "__main__":
    main()
