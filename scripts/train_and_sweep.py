"""Train both stages, build the bank, and run validation inference-K sensitivity."""
import argparse
import codecs
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cxrg.utils.config import read_config


def run_with_live_log(command, log_path, env):
    """Tee output immediately, including tqdm's carriage-return progress updates."""
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    with Path(log_path).open("w", encoding="utf-8", newline="") as log:
        child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, bufsize=0)
        try:
            while True:
                chunk = os.read(child.stdout.fileno(), 4096)
                text = decoder.decode(chunk, final=not chunk)
                if text:
                    sys.stdout.write(text)
                    sys.stdout.flush()
                    log.write(text)
                    log.flush()
                if not chunk:
                    break
            return child.wait()
        except BaseException:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            raise
        finally:
            child.stdout.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["iu_xray", "mimic_cxr"], default="iu_xray")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--config-dir", type=Path,
                        help="Directory containing resolved pretrain.yaml and finetune.yaml (e.g. server configs)")
    options = parser.parse_args()
    output = Path(options.output_root).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Fresh training requires a new output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    (output / "configs").mkdir()
    (output / "logs").mkdir()
    configurations = {}
    for stage in ("pretrain", "build_index", "finetune", "test"):
        base = "pretrain" if stage in {"pretrain", "build_index"} else "finetune"
        config_path = (options.config_dir / f"{base}.yaml" if options.config_dir
                       else ROOT / f"configs/{base}/{options.dataset}_{base}.yaml")
        cfg = read_config(config_path)
        cfg["experiment"].update(task=stage, ablation_variant="full")
        cfg["checkpoint"].update(stage1=str(output / "pretrain/best_model.ckpt"),
                                 stage2=str(output / "finetune/best_model.ckpt"),
                                 report_bank=str(output / "train_report_bank"), resume=None)
        destination = output / "configs" / f"{stage}.yaml"
        destination.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
        configurations[stage] = destination
    commands = [(stage, [sys.executable, "-u", str(ROOT / "main.py"), "--config", str(configurations[stage])])
                for stage in ("pretrain", "build_index", "finetune")]
    commands.append(("k_sensitivity_val", [sys.executable, "-u", str(ROOT / "scripts/run_inference_sensitivity.py"),
                     "--config", str(configurations["test"]), "--k-values", "1", "3", "5", "7", "--split", "val",
                     "--output-root", str(output / "inference_sensitivity/k_val")]))
    state = dict(pid=os.getpid(), dataset=options.dataset, started=datetime.now().isoformat(),
                 status="running", completed=[], protocol="Fresh two-stage training; fixed checkpoint; validation K sweep",
                 training_k=3, inference_ks=[1, 3, 5, 7], fixed_threshold=0.5)
    def record():
        (output / "pipeline_status.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    for stage_number, (stage, command) in enumerate(commands, start=1):
        state.update(current_stage=stage, stage_started=datetime.now().isoformat(), command=command)
        record()
        log_path = output / "logs" / f"{stage}.log"
        print(f"\n[{stage_number}/{len(commands)}] Starting {stage}; log={log_path}", flush=True)
        try:
            returncode = run_with_live_log(command, log_path, env)
        except KeyboardInterrupt:
            state.update(status="interrupted", ended=datetime.now().isoformat())
            record()
            print(f"\nInterrupted. Logs and existing checkpoints are kept in {output}", flush=True)
            raise SystemExit(130)
        except Exception as error:
            state.update(status="failed", error=str(error), ended=datetime.now().isoformat())
            record()
            raise
        if returncode:
            state.update(status="failed", returncode=returncode, ended=datetime.now().isoformat())
            record()
            raise SystemExit(returncode)
        state["completed"].append(stage)
        record()
    state.update(status="complete", ended=datetime.now().isoformat())
    record()
    print("Completed training and inference sensitivity.", flush=True)


if __name__ == "__main__":
    main()
