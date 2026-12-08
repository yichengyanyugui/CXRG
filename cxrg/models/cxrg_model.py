from copy import deepcopy

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModel, BertConfig, BertModel, BertTokenizerFast
from transformers.modeling_outputs import BaseModelOutput

from cxrg.modeling.alignment import (compute_global_alignment_loss,
                                     compute_multi_positive_contrastive_loss)
from cxrg.modeling.decoder_inputs import build_decoder_inputs_from_tokenized
from cxrg.modeling.text_decoder_factory import build_gpt2_text_decoder
from cxrg.modeling.mvafm import MVAFM, ProjectionHead
from cxrg.modeling.verm import VERM
from cxrg.modeling.mmfm import MMFM


class FindingsEncoder(nn.Module):
    def __init__(self, path, dim, layers, max_length):
        super().__init__()
        self.tokenizer = BertTokenizerFast.from_pretrained(path)
        cfg = BertConfig.from_pretrained(path, num_hidden_layers=layers)
        self.encoder = BertModel.from_pretrained(path, config=cfg, add_pooling_layer=False)
        self.projection = ProjectionHead(cfg.hidden_size, dim)
        self.max_length = max_length

    def forward(self, texts, pairs=None):
        encoded = self.tokenizer(texts, text_pair=pairs, return_tensors="pt", padding=True,
                                 truncation=True, max_length=200 if pairs else self.max_length)
        encoded = encoded.to(self.encoder.device)
        hidden = self.encoder(**encoded).last_hidden_state
        mask = encoded.attention_mask.bool()
        valid = self.projection(hidden[mask])
        projected = valid.new_zeros((*mask.shape, valid.size(-1)))
        projected[mask] = valid
        return projected, mask

    def cls(self, texts):
        return self(texts)[0][:, 0]


class AlignmentModel(nn.Module):
    def __init__(self, cfg, num_views):
        super().__init__()
        dim = cfg["hidden_size"]
        self.vision = AutoModel.from_pretrained(cfg["rad_dino_path"])
        self.vision.requires_grad_(False).eval()
        self.global_head = ProjectionHead(self.vision.config.hidden_size, dim)
        self.mvafm = MVAFM(dim, cfg["num_heads"], num_views)
        self.text = FindingsEncoder(cfg["cxr_bert_path"], dim, cfg["text_encoder_num_layers"],
                                    cfg["text_max_length"])
        self.mean_views = cfg.get("ablation_variant") == "no_mvafm"
        if self.mean_views:
            self.mvafm.requires_grad_(False)
        self.temperature = cfg["temperature"]
        self.mpc_loss_weight = cfg.get("mpc_loss_weight", 1.0)
        if self.temperature <= 0 or self.mpc_loss_weight < 0:
            raise ValueError("Temperature must be positive and MPC weight nonnegative")

    def train(self, mode=True):
        super().train(mode)
        self.vision.eval()
        return self

    def visual(self, batch, *, return_image_globals=False):
        with torch.no_grad():
            out = self.vision(pixel_values=batch["pixels"])
        # The collator already removed duplicate auxiliary images. Encode each image once.
        image_globals = self.global_head(out.pooler_output)
        global_features = image_globals[batch["order"]]
        if self.mean_views:
            global_token = torch.stack([group.mean(0) for group in global_features.split(batch["counts"])])
        else:
            global_token = self.mvafm(global_features, batch["views"], batch["prior"], batch["counts"])
        n_register = getattr(self.vision.config, "num_register_tokens", 0)
        patches = out.last_hidden_state[:, 1+n_register:]
        if return_image_globals:
            return global_token, patches, image_globals
        return global_token, patches

    def forward(self, batch, reports):
        image, _, image_globals = self.visual(batch, return_image_globals=True)
        text = self.text.cls(reports)
        instance_loss = compute_global_alignment_loss(image.float(), text.float(), batch["study"], self.temperature)
        mpc_loss = compute_multi_positive_contrastive_loss(
            image_globals, batch["image_study"], batch["image_prior"], self.temperature)
        return dict(loss=instance_loss + self.mpc_loss_weight * mpc_loss,
                    instance_loss=instance_loss, mpc_loss=mpc_loss)


class ReportGenerator(nn.Module):
    def __init__(self, aligned, cfg, num_views, bank, tokenizer):
        super().__init__()
        dim = cfg["hidden_size"]
        self.history = deepcopy(aligned.text).requires_grad_(True)
        del aligned.text
        # Stage two fine-tunes Head-G and MVAFM; only RAD-DINO stays frozen.
        # The retrieval bank holds separately cached, frozen stage-one text vectors.
        self.aligned = aligned
        self.aligned.vision.requires_grad_(False).eval()
        self.aligned.global_head.requires_grad_(True)
        self.aligned.mvafm.requires_grad_(not aligned.mean_views)
        self.patch_head = ProjectionHead(aligned.vision.config.hidden_size, dim)
        self.patch_view = nn.Embedding(num_views, dim)
        self.verm = VERM(dim, cfg["num_heads"], cfg["reject_threshold"])
        self.mmfm = MMFM(dim, cfg["num_heads"])
        self.tokenizer = tokenizer
        self.text_decoder = build_gpt2_text_decoder(cfg, tokenizer)
        decoder_dim = self.text_decoder.encoder_decoder.decoder.config.n_embd
        self.decoder_map = nn.Identity() if dim == decoder_dim else nn.Linear(dim, decoder_dim)
        self.max_length = cfg["max_length"]
        self.beams = cfg["num_beams"]
        self.bank = bank
        self.k = cfg["rag_topk"]
        self.variant = cfg.get("ablation_variant", "full")
        if self.variant == "no_verm":
            self.verm.requires_grad_(False)
        if self.variant == "no_mmfm":
            self.mmfm.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        self.aligned.vision.eval()
        return self

    def encode_prompts(self, indications, histories):
        # Keep the original batch API, but H contains previous-report tokens only.
        # An indication must never substitute for a missing previous report.
        encoded = {}
        indices = [i for i, text in enumerate(histories) if text.strip()]
        if indices:
            seq, mask = self.history([histories[i] for i in indices])
            encoded.update({i: states[keep] for i, states, keep in zip(indices, seq, mask)})
        return encoded

    def memory(self, batch, indications, histories):
        globals_, raw = self.aligned.visual(batch)
        current = ~batch["prior"]
        patches = self.patch_head(raw[batch["order"][current]]) + self.patch_view(batch["views"][current])[:, None]
        counts = [int(mask.sum()) for mask in current.split(batch["counts"])]
        candidates = self.bank.retrieve(globals_, batch["patient"], self.k)
        prompts = self.encode_prompts(indications, histories)
        memories = []
        for i, views in enumerate(patches.split(counts)):
            local = views.flatten(0, 1)
            if self.variant == "no_verm":
                means = [tokens.to(local).mean(0) for tokens, _ in candidates[i]]
                evidence = torch.stack(means) if means else local[:0]
            else:
                evidence = self.verm(globals_[i], local, candidates[i], use_counts=self.variant != "no_count")
            prompt = prompts.get(i, local[:0])
            if self.variant == "no_mmfm":
                memories.append(torch.cat((globals_[i:i+1], local, evidence, prompt)))
            else:
                memories.append(self.mmfm(globals_[i], local, evidence, prompt))
        memory = pad_sequence(memories, batch_first=True)
        lengths = torch.tensor([len(m) for m in memories], device=memory.device)
        mask = torch.arange(memory.size(1), device=memory.device)[None] < lengths[:, None]
        return BaseModelOutput(last_hidden_state=self.decoder_map(memory)), mask

    def forward(self, batch, indications, histories, reports=None):
        output, mask = self.memory(batch, indications, histories)
        tok = self.tokenizer
        decoder = self.text_decoder.encoder_decoder
        if reports is None:
            ids = decoder.generate(encoder_outputs=output, attention_mask=mask, max_length=self.max_length,
                                   bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id,
                                   pad_token_id=tok.pad_token_id, num_beams=self.beams, use_cache=True)
            return tok.batch_decode(ids, skip_special_tokens=True)
        tokens = tok(reports, padding=True, return_tensors="pt", truncation=True,
                     max_length=self.max_length + 1).to(mask.device)
        ids, attention, labels = build_decoder_inputs_from_tokenized(tokens, tok.sep_token_id, tok.pad_token_id)
        return decoder(encoder_outputs=output, attention_mask=mask, decoder_input_ids=ids,
                       decoder_attention_mask=attention, labels=labels, return_dict=True).loss
