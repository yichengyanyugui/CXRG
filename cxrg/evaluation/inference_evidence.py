"""Observe VERM outputs without changing inference or storing patient text."""
import csv
import json
from pathlib import Path

from pytorch_lightning import Callback


class InferenceEvidenceLogger(Callback):
    def __init__(self, directory):
        self.directory = Path(directory)
        self.handle = None
        self.stream = None
        self.pending = []
        self.seen = set()
        self.retrieved = self.retained = self.empty = self.short = 0

    def on_test_start(self, trainer, pl_module):
        self.directory.mkdir(parents=True, exist_ok=True)
        self.stream = (self.directory / "evidence_counts.csv").open("w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.stream, fieldnames=["dicom_id", "requested_k", "retrieved", "retained"])
        self.writer.writeheader()
        self.handle = pl_module.network.verm.register_forward_hook(self.observe)

    def observe(self, module, inputs, output):
        self.pending.append((len(inputs[2]), len(output)))

    def on_test_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        ids = batch[0]
        if len(ids) != len(self.pending):
            raise RuntimeError("VERM evidence counts do not match the generated report batch")
        k = pl_module.network.k
        for image_id, (retrieved, retained) in zip(ids, self.pending):
            image_id = str(image_id)
            if image_id in self.seen:
                raise RuntimeError(f"Duplicate inference sample: {image_id}")
            self.seen.add(image_id)
            self.writer.writerow(dict(dicom_id=image_id, requested_k=k, retrieved=retrieved, retained=retained))
            self.retrieved += retrieved
            self.retained += retained
            self.empty += retained == 0
            self.short += retrieved < k
        self.pending.clear()
        self.stream.flush()

    def on_test_end(self, trainer, pl_module):
        self.close()
        n = len(self.seen)
        if not n:
            raise RuntimeError("Inference produced no samples")
        stats = dict(samples=n, mean_retrieved=self.retrieved / n, mean_retained=self.retained / n,
                     rejection_rate=1 - self.retained / self.retrieved if self.retrieved else None,
                     no_evidence_rate=self.empty / n, fewer_than_k_rate=self.short / n,
                     aggregation="per generated anchor report")
        (self.directory / "evidence_summary.json").write_text(
            json.dumps(stats, indent=2), encoding="utf-8")

    def on_exception(self, trainer, pl_module, exception):
        self.close()

    def close(self):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None
        if self.stream is not None:
            self.stream.close()
            self.stream = None
