import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image
from tokenizers import ByteLevelBPETokenizer
from transformers import (BertConfig, BertModel, Dinov2Config, Dinov2Model,
                          BitImageProcessor, GPT2Config, GPT2LMHeadModel, GPT2TokenizerFast)

from cxrg.modeling.mmfm import MMFM
from cxrg.modeling.mvafm import MVAFM
from cxrg.modeling.verm import VERM
from contextlib import ExitStack
from transformers import EncoderDecoderModel
from cxrg.data.model_batch import visual_batch, patient_prompts
from cxrg.modeling.text_decoder_factory import build_gpt2_text_decoder
from cxrg.runtime.tokenizer_factory import build_tokenizer
from cxrg.evaluation.legacy_metrics.chexbert import F1CheXbertMetrics, RadGraphMetrics
from cxrg.evaluation.legacy_metrics.coco import COCOCaptionMetrics
import numpy as np
from cxrg.retrieval.report_bank import ReportBank, build_bank, sentences
from cxrg.runtime.runner import read_config, run, ROOT


class RevisedCXRGTests(unittest.TestCase):
    def test_single_sentence_gradient_and_rejected_evidence(self):
        torch.manual_seed(6)
        verm = VERM(16, 2, 0.5)
        patches = torch.randn(5, 16, requires_grad=True)
        candidates = [(torch.randn(1, 16), ["no effusion"])]
        f = torch.randn(16)
        evidence = verm(f, patches, candidates)
        evidence.square().mean().backward()
        self.assertGreater(verm.local_score.weight.grad.abs().sum().item(), 0)
        self.assertGreater(patches.grad.abs().sum().item(), 0)
        with torch.no_grad():
            verm.null_score.fill_(100)
        self.assertEqual(verm.eval()(f, patches, candidates).shape, (0, 16))
        self.assertEqual(verm(f, patches, []).shape, (0, 16))
        mmfm = MMFM(16, 2).eval()
        memory = mmfm(f, patches, patches[:0], patches[:0])
        torch.testing.assert_close(memory, mmfm.norm(torch.cat([f[None], patches])))

    def test_report_count_feature_and_order(self):
        torch.manual_seed(17)
        model = VERM(8, 2, 0.5)
        f, patches = torch.randn(8), torch.randn(4, 8)
        reports = [(torch.randn(3, 8), ["cardiomegaly", "cardiomegaly", "left opacity"]),
                   (torch.randn(2, 8), ["cardiomegaly", "right opacity"])]
        features = []
        handle = model.score.register_forward_pre_hook(lambda _, args: features.append(args[0].detach()))
        evidence = model(f, patches, reports)
        handle.remove()
        self.assertEqual(features[0][:, 2].tolist(), [2, 2, 1, 2, 1])
        torch.testing.assert_close(model(f, patches, reports[::-1]), evidence.flip(0))
        evidence.square().mean().backward()
        self.assertGreater(model.score[0].weight.grad[:, 2].abs().sum().item(), 0)

    def test_anchor_only(self):
        fusion = MVAFM(8, 2, 3)
        g = torch.randn(1, 8)
        v = torch.tensor([1])
        prior = torch.tensor([False])
        expected = g + fusion.view_embedding(v) + fusion.time_embedding(prior.long())
        torch.testing.assert_close(fusion(g, v, prior, [1]), expected)

    def test_external_patients_and_temporal_filter(self):
        self.assertEqual(sentences("Stable effusion. Left opacity measures 1.2 cm.", 4),
                         ["Left opacity measures 1.2 cm"])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"检索库"
            path.mkdir()
            records = [("self", str(i), "Self report.") for i in range(10)] + [("other","20","Other report. Other report.")]
            def encode(texts):
                return torch.tensor([[1., 0.] if "Self" in t else [0., 1.] for t in texts])
            build_bank(path, records, encode, 2, 4, 3, "fixture")
            self.assertEqual(sentences("One. One. Two.", 2), ["One", "Two"])
            bank = ReportBank(path, "fixture")
            # Old banks can store the same sentence ID twice in one document.
            bank.docs[-1]["sentences"] *= 2
            entries = bank.retrieve(torch.tensor([[1.,0.]]), ["self"], 3)[0]
            self.assertEqual([keys for _, keys in entries], [["other report"]])
            del bank  # Release the NumPy memory mapping before Windows removes the fixture.
            with self.assertRaises(ValueError):
                ReportBank(path, "another checkpoint")

    def test_all_four_stages_with_local_hf_models(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            for name in ("vision","bert","gpt"):
                (p/name).mkdir()
            Dinov2Model(Dinov2Config(hidden_size=16,num_hidden_layers=1,num_attention_heads=2,
                                     image_size=16,patch_size=4)).save_pretrained(p/"vision")
            BitImageProcessor(size={"shortest_edge":16},crop_size={"height":16,"width":16}).save_pretrained(p/"vision")
            (p/"bert"/"vocab.txt").write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nno\nmild\nopacity\neffusion\n.\n")
            BertModel(BertConfig(vocab_size=10,hidden_size=16,num_hidden_layers=1,num_attention_heads=2,
                                  intermediate_size=32)).save_pretrained(p/"bert")
            bpe = ByteLevelBPETokenizer()
            bpe.train_from_iterator(["mild opacity. no effusion."],vocab_size=260,special_tokens=["<|endoftext|>"])
            bpe.save_model(str(p/"gpt"))
            tok = GPT2TokenizerFast(vocab_file=str(p/"gpt"/"vocab.json"),merges_file=str(p/"gpt"/"merges.txt"))
            tok.save_pretrained(p/"gpt")
            GPT2LMHeadModel(GPT2Config(vocab_size=len(tok),n_embd=16,n_layer=1,n_head=2,n_positions=32)
                            ).save_pretrained(p/"gpt")
            # MLRG's CvT checkpoint nests GPT-2 weights under decoder.encoder_decoder.decoder.
            pretrained_key = "transformer.h.0.crossattention.c_attn.weight"
            checkpoint = p/"cvt.ckpt"
            reference_weight = torch.full((16,32), 0.03125)
            tok.add_tokens(["[PAD]", "[BOS]"])
            old_table = torch.randn(len(tok), 16)
            prefix = "decoder.encoder_decoder.decoder."
            torch.save({"state_dict": {prefix + pretrained_key: reference_weight,
                                       prefix + "transformer.wte.weight": old_table},
                        "hyper_parameters": {"tokenizer": tok}}, checkpoint)
            decoder_cfg = dict(distilgpt2_path=str(p/"gpt"), cvt2distilgpt2_path=str(checkpoint))
            new_tok = build_tokenizer(decoder_cfg)
            decoder = build_gpt2_text_decoder(decoder_cfg, new_tok)
            gpt = decoder.encoder_decoder.decoder
            table = gpt.get_input_embeddings().weight
            self.assertEqual(table.data_ptr(), gpt.get_output_embeddings().weight.data_ptr())
            for token, old_id in tok.get_vocab().items():
                torch.testing.assert_close(table[new_tok.convert_tokens_to_ids(token)], old_table[old_id])
            torch.testing.assert_close(table[new_tok.eos_token_id], old_table[tok.eos_token_id])
            self.assertFalse(torch.equal(table[new_tok.cls_token_id], table[new_tok.sep_token_id]))
            torch.testing.assert_close(decoder.encoder_decoder.decoder.state_dict()[pretrained_key], reference_weight)
            (p/"views.json").write_text('{"AP":0,"LL":1,"unk":2}')
            def exam(i):
                folder = f"p00/p{i:03}/s{i:03}/"
                (p/folder).mkdir(parents=True, exist_ok=True)
                anchor, aux, old = [folder + name + ".png" for name in ("front", "side", "old")]
                for name in (anchor, aux, old):
                    Image.new("RGB",(16,16),color=(22*i,30,40)).save(p/name)
                extra = {"image_path":[aux] if i%2 else [], "view_position":["LL"] if i%2 else []}
                prior = {"latest_study":{"image_path":old, "view_position":"AP","findings":"mild opacity.",
                                         "findings_factual_serialization":["opacity"]}} if i%2==0 else None
                return dict(id=f"scan-{i}",anchor_scan={"image_path":[anchor],"view_position":["AP"]},
                            auxiliary_references=extra,prior_study=prior,indication_pure="chest pain" if i%2 else "",
                            findings_factual_serialization=["opacity"],findings=["mild opacity.","no effusion."][i%2])
            ann = {s:[exam(i) for i in indices] for s,indices in
                   [("train",range(4)),("val",range(4,6)),("test",range(6,8))]}
            (p/"ann.json").write_text(json.dumps(ann))
            cfg = read_config(ROOT/"configs/base.yaml")
            cfg["data"].update(ann_path=str(p/"ann.json"),images_dir=temp,view_position_embed=str(p/"views.json"))
            cfg["model"].update(rad_dino_path=str(p/"vision"),cxr_bert_path=str(p/"bert"),distilgpt2_path=str(p/"gpt"),
                                hidden_size=16,num_heads=2,text_encoder_num_layers=1,text_max_length=16,cvt2distilgpt2_path=str(checkpoint),
                                max_length=20,num_beams=2,rag_topk=2)
            cfg["checkpoint"].update(stage1=str(p/"pre"/"best.ckpt"),stage2=str(p/"ft"/"best.ckpt"),
                                     report_bank=str(p/"bank"))
            cfg["runtime"].update(batch_size=2,epochs=1,device="cpu",index_batch_size=2)
            calls = []
            original = EncoderDecoderModel.forward
            def traced(module, *args, **kwargs):
                mask = kwargs["attention_mask"]
                self.assertEqual(kwargs["encoder_outputs"].last_hidden_state.shape[:2], mask.shape)
                calls.append(mask.sum(1).tolist())
                return original(module, *args, **kwargs)
            # Keep tests independent of external radiology weights and the Java METEOR process.
            with ExitStack() as stack:
                stack.enter_context(patch("cxrg.evaluation.legacy_metrics.coco.Meteor"))
                for cls, key in [(F1CheXbertMetrics,"chexbert_all_micro_f1"),(RadGraphMetrics,"F1-Radgraph-partial"),
                                 (COCOCaptionMetrics,"chen_bleu_4")]:
                    stack.enter_context(patch.object(cls,"compute",return_value={key:0.25}))
                for stage in ("pretrain","build_index","finetune"):
                    cfg["experiment"]["task"] = stage
                    if stage in ("pretrain", "finetune"):
                        from scripts.probe_training_batch import probe
                        original_config = json.dumps(cfg, sort_keys=True)
                        stage1_before = Path(cfg["checkpoint"]["stage1"]).read_bytes() if stage == "finetune" else None
                        probe_result = probe(cfg, p / f"probe_{stage}", train_batches=3, val_batches=1, require_cuda=False)
                        self.assertEqual(probe_result["status"], "passed")
                        self.assertGreater(probe_result["train_batches"], 0)
                        self.assertGreater(probe_result["val_batches"], 0)
                        self.assertFalse(list((p / f"probe_{stage}").rglob("*.ckpt")))
                        self.assertEqual(json.dumps(cfg, sort_keys=True), original_config)
                        if stage1_before is not None:
                            self.assertEqual(Path(cfg["checkpoint"]["stage1"]).read_bytes(), stage1_before)
                    run(cfg)
                cfg["experiment"]["task"] = "test"
                with patch.object(EncoderDecoderModel,"forward",traced):
                    scores = run(cfg)
                full_ckpt = Path(cfg["checkpoint"]["stage2"])
                modified = full_ckpt.stat().st_mtime_ns
                from scripts.run_inference_sensitivity import sweep
                before = full_ckpt.read_bytes()
                summary = sweep(cfg, [1, 2, 3], "test", p/"sensitivity")
                self.assertEqual([row["inference_k"] for row in summary], [1, 2, 3])
                self.assertTrue(all(row["training_k"] == 2 and row["samples"] == 2 for row in summary))
                self.assertEqual([row["mean_retrieved"] for row in summary], [1, 2, 3])
                self.assertTrue(all(0 <= row["mean_retained"] <= row["inference_k"] for row in summary))
                self.assertEqual(cfg["model"]["rag_topk"], 2)
                self.assertEqual(full_ckpt.read_bytes(), before)
                self.assertFalse(list((p/"sensitivity").rglob("*.ckpt")))
                from scripts.run_inference_sensitivity import read_reports
                self.assertEqual(read_reports(p/"sensitivity/k_2", "test"), read_reports(p/"ft", "test"))
                self.assertEqual(sweep(cfg, [1, 2, 3], "test", p/"sensitivity", resume=True), summary)
                val_summary = sweep(cfg, [2], "val", p/"sensitivity_val")
                self.assertEqual(val_summary[0]["samples"], 2)
                self.assertEqual(set(read_reports(p/"sensitivity_val/k_2", "val")), {"scan-4", "scan-5"})
                for switch in ("full", "no_count", "no_verm", "no_mmfm", "no_mvafm"):
                    run(cfg, test_only_ablation=switch)
                    folder = full_ckpt.parent / "inference_ablations" / switch
                    report = next((folder / "generated_reports").glob("test_reports_epoch-*.csv"))
                    with report.open(encoding="utf8") as stream:
                        # The random byte-level test decoder can emit NUL, unsupported by Python 3.8 csv.
                        rows = csv.DictReader(line.replace("\0", "") for line in stream)
                        self.assertEqual([r["dicom_id"] for r in rows], ["scan-6", "scan-7"])
                    if switch == "full":
                        control = next((full_ckpt.parent / "generated_reports").glob("test_reports_epoch-*.csv"))
                        self.assertEqual(report.read_bytes(), control.read_bytes())
                    self.assertFalse(list(folder.rglob("*.ckpt")))
                self.assertEqual(full_ckpt.stat().st_mtime_ns, modified)
                for variant in ("no_count", "no_verm", "no_mmfm", "no_mvafm"):
                    cfg["experiment"]["ablation_variant"] = variant
                    cfg["checkpoint"]["stage2"] = str(p/variant/"best.ckpt")
                    stages = ["finetune", "test"]
                    if variant == "no_mvafm":
                        cfg["checkpoint"].update(stage1=str(p/"mean"/"best.ckpt"), report_bank=str(p/"mean_bank"))
                        stages = ["pretrain", "build_index"] + stages
                    for stage in stages:
                        cfg["experiment"]["task"] = stage
                        run(cfg)
                    self.assertTrue(list((p/variant/"generated_reports").glob("test_reports_epoch-*.csv")))
            self.assertAlmostEqual(scores[0]["RCB"], 0.75)
            self.assertTrue(calls and all(mask == [17,17,33,33] for mask in calls))
            csv_path = next((p/"ft"/"generated_reports").glob("test_reports_epoch-*.csv"))
            with csv_path.open(encoding="utf8") as stream:
                rows = list(csv.DictReader(line.replace("\0", "") for line in stream))
            self.assertEqual([r["dicom_id"] for r in rows], ["scan-6","scan-7"])
            self.assertEqual(rows[0]["labels"], "mild opacity.")

    def test_original_anchor_order_and_patient_filter(self):
        keys = np.array(["p1_s1","p2_s1","p1_s1","p1_s1"])
        views = ["AP","LL","LL","AP_latest_prior"]
        batch = visual_batch(torch.zeros(4,3,4,4),keys,views,3,{"AP":0,"LL":1,"UNK":2})
        self.assertEqual(batch["order"].tolist(), [0,2,3,1,2,0,3])
        self.assertEqual(batch["counts"], [3,1,3])
        self.assertEqual(batch["patient"], ["p1","p2","p1"])
        prompts = patient_prompts(["[CLS]pain[SEP]","[CLS][NHI][SEP]"],
                                  ["old finding[SEP]","[NHPR][SEP]"],
                                  dict(is_indication=True,is_prior_report=True))
        self.assertEqual(prompts, (["pain",""], ["old finding",""]))
