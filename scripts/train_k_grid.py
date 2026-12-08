"""Train a shared stage one, independent training-K models, then all inference Ks."""
import argparse
import copy
import csv
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cxrg.utils.config import read_config
from scripts.train_and_sweep import run_with_live_log
from scripts.export_sensitivity_metrics import CLINICAL, NLG, display_value


def save_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def validate_ks(values):
    if not values or any(type(k) is not int or k < 1 for k in values) or len(set(values)) != len(values):
        raise ValueError("K values must be distinct positive integers")


def prepare_plan(config_dir, output, train_ks=(1, 3, 5, 7), inference_ks=(1, 3, 5, 7),
                 pretrain_batch=8, finetune_batch=2, accumulation=1, workers=4,
                 probe_train_batches=20, probe_val_batches=4):
    validate_ks(train_ks)
    validate_ks(inference_ks)
    if pretrain_batch < 2 or finetune_batch < 1 or accumulation < 1 or workers < 0:
        raise ValueError("Invalid batch/accumulation/workers setting")
    if probe_train_batches < 3 or probe_val_batches < 1:
        raise ValueError("Probe requires >=3 training and >=1 validation batches")
    config_dir, output = Path(config_dir).resolve(), Path(output).resolve()
    base_pt = read_config(config_dir / "pretrain.yaml")
    base_ft = read_config(config_dir / "finetune.yaml")
    if base_pt["runtime"]["seed"] != base_ft["runtime"]["seed"]:
        raise ValueError("Use the same configured seed for both stages")
    # A new root is mandatory: never rewrite run_bg01 or resume another K's weights.
    output.mkdir(parents=True, exist_ok=False)
    (output / "configs").mkdir()
    (output / "logs").mkdir()
    stage1 = str(output / "shared/pretrain/best_model.ckpt")
    bank = str(output / "shared/train_report_bank")
    configs, jobs = {}, []

    def config(name, base, stage, k, batch, stage2):
        cfg = copy.deepcopy(base)
        cfg["experiment"].update(task=stage, ablation_variant="full")
        cfg["model"]["rag_topk"] = k
        cfg["runtime"].update(batch_size=batch, num_workers=workers, device="cuda")
        cfg["training"]["accumulate_grad_batches"] = accumulation
        cfg["checkpoint"].update(stage1=stage1, report_bank=bank, stage2=str(stage2), resume=None)
        path = output / "configs" / f"{name}.yaml"
        path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
        configs[name] = str(path)
        return path

    def job(name, script, *arguments):
        jobs.append(dict(name=name, command=[sys.executable, "-u", str(ROOT / script), *map(str, arguments)]))

    def probe_job(name, path):
        job(name, "scripts/probe_training_batch.py", "--config", path, "--output", output / "probes" / name,
            "--train-batches", probe_train_batches, "--val-batches", probe_val_batches)

    pt = config("pretrain", base_pt, "pretrain", base_pt["model"]["rag_topk"], pretrain_batch,
                output / "shared/unused_stage2.ckpt")
    index = config("build_index", base_pt, "build_index", base_pt["model"]["rag_topk"], pretrain_batch,
                   output / "shared/unused_stage2.ckpt")
    for k in train_ks:
        for stage in ("finetune", "test"):
            config(f"train_k{k}_{stage}", base_ft, stage, k,
                   finetune_batch if stage == "finetune" else 1,
                   output / f"train_k{k}/finetune/best_model.ckpt")
    job("check_inputs", "scripts/check_server.py", "--config", configs[f"train_k{train_ks[0]}_finetune"])
    probe_job("probe_pretrain", pt)
    job("pretrain", "main.py", "--config", pt)
    job("build_index", "main.py", "--config", index)
    # Probe every K before starting any formal stage-two training. No probe checkpoint is retained.
    for k in train_ks:
        probe_job(f"probe_train_k{k}", configs[f"train_k{k}_finetune"])
    for k in train_ks:
        job(f"finetune_k{k}", "main.py", "--config", configs[f"train_k{k}_finetune"])
        job(f"evaluate_k{k}", "scripts/run_inference_sensitivity.py", "--config", configs[f"train_k{k}_test"],
            "--k-values", *inference_ks, "--split", "val", "--output-root", output / f"train_k{k}/inference_sensitivity/k_val")
    sources = [ROOT / "main.py", *sorted((ROOT / "cxrg").rglob("*.py")),
               *[ROOT / "scripts" / name for name in ("train_k_grid.py", "probe_training_batch.py",
                 "run_inference_sensitivity.py", "export_sensitivity_metrics.py", "train_and_sweep.py")]]
    plan = dict(protocol="shared_stage1_train_k_by_inference_k_v1", output=str(output),
                training_ks=list(train_ks), inference_ks=list(inference_ks), split="val",
                pretrain_batch=pretrain_batch, finetune_batch=finetune_batch, evaluation_batch=1,
                accumulation=accumulation, workers=workers, seed=base_ft["runtime"]["seed"],
                configs=configs, jobs=jobs,
                code_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                config_sha256={name: hashlib.sha256(Path(path).read_bytes()).hexdigest() for name, path in configs.items()})
    save_json(output / "pipeline_plan.json", plan)
    return plan


def write_grid(output, train_ks, inference_ks, require_complete=False):
    """Read completed evaluations only and verify identical IDs/references across models."""
    from scripts.run_inference_sensitivity import read_reports
    output = Path(output)
    rows, reference = [], None
    for train_k in train_ks:
        folder = output / f"train_k{train_k}/inference_sensitivity/k_val"
        marker = folder / "complete.json"
        if not marker.exists():
            if require_complete:
                raise RuntimeError(f"Missing completed inference sweep for training K={train_k}")
            continue
        completion = json.loads(marker.read_text(encoding="utf-8"))
        if completion != dict(ks=list(inference_ks), split="val", complete=True):
            raise ValueError(f"Unexpected completion metadata: {marker}")
        for inference_k in inference_ks:
            group = folder / f"k_{inference_k}"
            row = json.loads((group / "result.json").read_text(encoding="utf-8"))
            if (row["training_k"], row["inference_k"], row["split"]) != (train_k, inference_k, "val"):
                raise ValueError(f"K/split mismatch in {group}")
            reports = read_reports(group, "val")
            labels = {key: value["labels"] for key, value in reports.items()}
            if len(labels) != row["samples"] or (reference is not None and labels != reference):
                raise ValueError("Grid cells must have the same sample IDs and reference reports")
            reference = labels
            rows.append(row)
    if not rows:
        return
    fields = list(dict.fromkeys(["training_k", "inference_k", "split"] + [key for row in rows for key in row]))
    with (output / "grid_summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# 训练 K × 推理 K 验证集实验", "",
             f"已完成 {len(rows)}/{len(train_ks) * len(inference_ks)} 组。所有模型共享一次第一阶段训练和报告库。",
             "每个训练 K 独立微调，按自身 K 的验证集 RCB 选模；随后固定该权重评估全部推理 K。",
             "各组评估批次固定为 1，拒绝阈值、生成设置沿用配置。以下结果不等同于最终测试集成绩。", ""]
    for title, columns in [("临床指标", CLINICAL), ("文本指标", NLG)]:
        lines.extend(["## " + title, "", "| 训练 K | 推理 K | " + " | ".join(label for _, label in columns) + " |",
                      "|---|---|" + "---|" * len(columns)])
        for row in rows:
            lines.append(f"| {row['training_k']} | {row['inference_k']} | " +
                         " | ".join(display_value(row.get(key)) for key, _ in columns) + " |")
        lines.append("")
    for key, label in CLINICAL + [("chen_bleu_4", "BLEU-4"), ("RCB", "RCB")]:
        lines.extend(["## " + label + " 矩阵", "", "行：训练 K；列：推理 K。未完成的组合留空。", "",
                      "| 训练 K / 推理 K | " + " | ".join(map(str, inference_ks)) + " |",
                      "|---|" + "---|" * len(inference_ks)])
        lookup = {(row["training_k"], row["inference_k"]): row for row in rows}
        for train_k in train_ks:
            lines.append(f"| {train_k} | " + " | ".join(
                display_value(lookup[(train_k, k)].get(key)) if (train_k, k) in lookup else "—"
                for k in inference_ks) + " |")
        lines.append("")
    (output / "训练推理K汇总.md").write_text("\n".join(lines), encoding="utf-8")
    return rows


def execute_plan(plan):
    output = Path(plan["output"])
    state = dict(status="running", pid=os.getpid(), started=datetime.now().isoformat(), completed=[],
                 training_ks=plan["training_ks"], inference_ks=plan["inference_ks"],
                 pretrain_batch=plan["pretrain_batch"], finetune_batch=plan["finetune_batch"],
                 accumulation=plan["accumulation"], split="val")
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", MPLBACKEND="Agg",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    try:
        for number, job in enumerate(plan["jobs"], 1):
            state.update(current_stage=job["name"], command=job["command"], stage_started=datetime.now().isoformat())
            save_json(output / "pipeline_status.json", state)
            print(f"\n[{number}/{len(plan['jobs'])}] {job['name']}", flush=True)
            result = run_with_live_log(job["command"], output / "logs" / f"{job['name']}.log", env)
            if result:
                raise RuntimeError(f"{job['name']} exited with code {result}; see stage log")
            state["completed"].append(job["name"])
            if job["name"].startswith("evaluate_"):
                write_grid(output, plan["training_ks"], plan["inference_ks"])
            save_json(output / "pipeline_status.json", state)
        write_grid(output, plan["training_ks"], plan["inference_ks"], require_complete=True)
        state["status"] = "complete"
    except BaseException as error:
        state.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed", error=str(error))
        raise
    finally:
        state["ended"] = datetime.now().isoformat()
        save_json(output / "pipeline_status.json", state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", type=Path, default=ROOT / "configs/server/iu_xray")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--train-ks", type=int, nargs="+", default=[1, 3, 5, 7])
    parser.add_argument("--inference-ks", type=int, nargs="+", default=[1, 3, 5, 7])
    parser.add_argument("--pretrain-batch", type=int, default=8)
    parser.add_argument("--finetune-batch", type=int, default=2)
    parser.add_argument("--accumulation", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--probe-train-batches", type=int, default=20)
    parser.add_argument("--probe-val-batches", type=int, default=4)
    args = parser.parse_args()
    plan = prepare_plan(args.config_dir, args.output_root, args.train_ks, args.inference_ks,
                        args.pretrain_batch, args.finetune_batch, args.accumulation, args.workers,
                        args.probe_train_batches, args.probe_val_batches)
    execute_plan(plan)


if __name__ == "__main__":
    main()
