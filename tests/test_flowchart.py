"""Behavioral checks for the reviewed CXRG.drawio training and tensor flow."""
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from cxrg.data.model_batch import visual_batch
from cxrg.modeling.alignment import compute_multi_positive_contrastive_loss as mpc
from cxrg.models.cxrg_model import AlignmentModel, ReportGenerator
from cxrg.training.stages import TrainingStage


class TinyVision(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=8, num_register_tokens=0)
        self.projection = nn.Linear(3, 8)

    def forward(self, pixel_values):
        tokens = self.projection(pixel_values)
        return SimpleNamespace(pooler_output=tokens.mean(1), last_hidden_state=tokens)


class TinyText(nn.Module):
    def __init__(self, *args):
        super().__init__()
        self.embedding = nn.Embedding(16, 8)
        self.calls = []

    def forward(self, texts):
        self.calls.append(list(texts))
        ids = torch.tensor([[len(text) % 16, 2, 3] for text in texts])
        return self.embedding(ids), torch.ones_like(ids, dtype=torch.bool)

    def cls(self, texts):
        return self(texts)[0][:, 0]


class FrozenBank:
    def __init__(self):
        self.vectors = torch.randn(3, 8)

    @torch.no_grad()
    def retrieve(self, queries, patients, k):
        # Real FAISS search detaches queries too; f must still have downstream gradients.
        self.last_queries = queries.detach().clone()
        return [[(self.vectors[:2], ["opacity", "effusion"]),
                 (self.vectors[2:], ["opacity"])] for _ in patients]


class FlowchartTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(43)
        torch.set_num_threads(1)

    def test_mpc_multiple_positives_prior_exclusion_and_singletons(self):
        features = torch.tensor([[1., 0.]] * 3 + [[0., 1.]] * 2 + [[9., -4.]], requires_grad=True)
        studies = np.array(["p1_s1"] * 3 + ["p1_s2"] * 2 + ["p1_s1"])
        prior = torch.tensor([False] * 5 + [True])
        loss = mpc(features, studies, prior, 1.)
        expected = (3 * (math.log(2 * math.e + 2) - 1) + 2 * (math.log(math.e + 3) - 1)) / 5
        self.assertAlmostEqual(loss.item(), expected, places=6)
        loss.backward()
        self.assertEqual(features.grad[-1].abs().sum().item(), 0)
        self.assertGreater(features.grad[:-1].abs().sum().item(), 0)
        # An unpaired study is still a negative for studies with positive pairs.
        extra = torch.cat([features.detach(), torch.tensor([[1., 0.]])])
        self.assertGreater(mpc(extra, np.append(studies, "p2_s1"), torch.cat([prior, torch.tensor([False])]), 1.), loss)
        # Interleaved priors must be filtered by mask, never by slicing a prefix.
        order = torch.tensor([5, 0, 3, 1, 4, 2])
        torch.testing.assert_close(mpc(features[order], studies[order.numpy()], prior[order], 1.), loss)

    def test_mpc_no_positive_is_finite_differentiable_zero(self):
        features = torch.randn(3, 8, requires_grad=True)
        loss = mpc(features, ["a", "b", "a"], torch.tensor([False, False, True]), .5)
        self.assertEqual(loss.item(), 0.)
        loss.backward()
        torch.testing.assert_close(features.grad, torch.zeros_like(features))
        self.assertEqual(mpc(features, ["a", "b", "c"], torch.ones(3, dtype=torch.bool), .5).item(), 0.)

    def build_alignment(self, variant="full"):
        cfg = dict(hidden_size=8, rad_dino_path="unused", cxr_bert_path="unused", num_heads=2,
                   text_encoder_num_layers=1, text_max_length=12, temperature=.5, mpc_loss_weight=.7,
                   reject_threshold=.5, max_length=12, num_beams=1, rag_topk=2, ablation_variant=variant)
        with patch("cxrg.models.cxrg_model.AutoModel.from_pretrained", return_value=TinyVision()), \
                patch("cxrg.models.cxrg_model.FindingsEncoder", TinyText):
            aligned = AlignmentModel(cfg, 3)
        # Anchor order repeats the same current images across studies' anchor examples.
        batch = visual_batch(torch.randn(4, 4, 3), np.array(["a_s1", "b_s1", "a_s1", "a_s1"]),
                             ["AP", "AP", "LL", "AP_latest_prior"], 3, {"AP": 0, "LL": 1, "UNK": 2})
        return cfg, aligned, batch

    def test_pretrain_uses_unique_images_and_logs_combined_objective(self):
        cfg, aligned, batch = self.build_alignment()
        self.assertEqual(len(batch["order"]), 7)
        with patch("cxrg.models.cxrg_model.compute_multi_positive_contrastive_loss", wraps=mpc) as compute:
            losses = aligned(batch, ["report a", "report bbb", "report a"])
        self.assertEqual(compute.call_args.args[0].shape, (4, 8))
        torch.testing.assert_close(losses["loss"], losses["instance_loss"] + .7 * losses["mpc_loss"])
        losses["loss"].backward()
        for module in (aligned.global_head, aligned.mvafm, aligned.text):
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters()))
        self.assertTrue(all(p.grad is None for p in aligned.vision.parameters()))

    def test_finetune_updates_global_branch_and_history_only(self):
        cfg, aligned, batch = self.build_alignment()
        bank = FrozenBank()
        decoder = SimpleNamespace(encoder_decoder=SimpleNamespace(
            decoder=SimpleNamespace(config=SimpleNamespace(n_embd=8))))
        with patch("cxrg.models.cxrg_model.build_gpt2_text_decoder", return_value=decoder):
            model = ReportGenerator(aligned, cfg, 3, bank, None).train()
        self.assertTrue(model.aligned.training and model.aligned.global_head.training and model.aligned.mvafm.training)
        self.assertFalse(model.aligned.vision.training)
        old_vision = {k: v.clone() for k, v in model.aligned.vision.state_dict().items()}
        old_bank = bank.vectors.clone()
        modules = (model.aligned.global_head, model.aligned.mvafm, model.history, model.patch_head, model.verm, model.mmfm)
        old = [[p.detach().clone() for p in module.parameters()] for module in modules]
        stage = TrainingStage()
        stage.network = model
        stage.args = dict(task="finetune", pt_lr=.01, ft_lr=.02, lr_patience=2, monitor_metric="RCB")
        optimizer = stage.configure_optimizers()["optimizer"]
        inherited_ids = {id(p) for group in modules[:3] for p in group.parameters() if p.requires_grad}
        self.assertEqual({id(p) for p in optimizer.param_groups[0]["params"]}, inherited_ids)
        all_ids = [id(p) for group in optimizer.param_groups for p in group["params"]]
        self.assertEqual(len(all_ids), len(set(all_ids)))
        self.assertEqual(set(all_ids), {id(p) for p in model.parameters() if p.requires_grad})
        captured = []
        hook = model.mmfm.register_forward_pre_hook(lambda _, args: captured.append([x.shape for x in args]))
        memory, mask = model.memory(batch, ["ignored indication"] * 3, ["old report", "", "old report"])
        hook.remove()
        self.assertEqual(model.history.calls, [["old report", "old report"]])
        self.assertEqual(mask.sum(1).tolist(), [7, 4, 7])  # 1 global + 3 patches/current image
        self.assertEqual([shapes[3][0] for shapes in captured], [3, 0, 3])
        self.assertTrue(all(shapes[1][0] in (3, 6) for shapes in captured))
        loss = (memory.last_hidden_state * torch.randn_like(memory.last_hidden_state))[mask].sum()
        loss.backward()
        for module in modules:
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters()), type(module))
        optimizer.step()
        for module, previous in zip(modules, old):
            self.assertTrue(any(not torch.equal(p, before) for p, before in zip(module.parameters(), previous)))
        for key, value in model.aligned.vision.state_dict().items():
            torch.testing.assert_close(value, old_vision[key])
        torch.testing.assert_close(bank.vectors, old_bank)
        self.assertIsNone(bank.vectors.grad)
        model.eval()
        with torch.no_grad():
            a, _ = model.memory(batch, ["indication a"] * 3, ["old report", "", "old report"])
            b, _ = model.memory(batch, ["completely different indication"] * 3, ["old report", "", "old report"])
        torch.testing.assert_close(a.last_hidden_state, b.last_hidden_state)
        self.assertEqual(model.encode_prompts(["pain"] * 3, ["", " ", ""]), {})
        model.train()
        self.assertFalse(model.aligned.vision.training)


if __name__ == "__main__":
    unittest.main()
