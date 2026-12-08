import torch
import torch.nn as nn
import transformers
from transformers import PretrainedConfig


class DummyEncoder:
    main_input_name = "dummy"

    class DummyConfig(PretrainedConfig):
        model_type = "bert"

    config = DummyConfig()

    def __init__(self, hidden_size):
        self.config = self.DummyConfig(hidden_size=hidden_size)

    def forward(self, *args, **kwargs):
        pass

    def get_output_embeddings(cls):
        return None


class Decoder(nn.Module):
    def __init__(self, encoder_decoder):
        super().__init__()
        self.encoder_decoder = encoder_decoder


@torch.no_grad()
def load_cvt_weights(decoder, tokenizer, path):
    payload = torch.load(path, map_location="cpu")
    source_tokenizer = payload.get("hyper_parameters", {}).get("tokenizer")
    prefix = "decoder.encoder_decoder.decoder."
    weights = {k.removeprefix(prefix): v for k, v in payload["state_dict"].items()}
    target = decoder.state_dict()
    vocab_keys = ("transformer.wte.weight", "lm_head.weight")
    matched = {k: v for k, v in weights.items()
               if k in target and k not in vocab_keys and target[k].shape == v.shape}
    if not matched and not any(k in weights for k in vocab_keys):
        raise ValueError("No compatible GPT-2 decoder weights in the configured CvT checkpoint")
    decoder.load_state_dict(matched, strict=False)

    pairs = None
    if source_tokenizer is not None:
        old = source_tokenizer.get_vocab()
        new = tokenizer.get_vocab()
        pairs = {i: old[token] for token, i in new.items() if token in old}
        # The CvT checkpoint used <|endoftext|> as EOS; CXRG generates [EOS].
        if tokenizer.eos_token_id not in pairs and source_tokenizer.eos_token in old:
            pairs[tokenizer.eos_token_id] = old[source_tokenizer.eos_token]

    seen = set()
    for k in vocab_keys:
        if k not in weights or target[k].data_ptr() in seen:
            continue
        src, dst = weights[k], target[k]
        if src.ndim != 2 or src.shape[1] != dst.shape[1]:
            raise ValueError(f"Incompatible embedding width for {k}")
        if pairs is None:
            if src.shape != dst.shape:
                raise ValueError("CvT vocabulary size changed and its checkpoint has no tokenizer")
            dst.copy_(src)
        else:
            if not pairs or max(pairs.values()) >= len(src):
                raise ValueError("CvT tokenizer does not match the saved embeddings")
            dst.index_copy_(0, torch.tensor(list(pairs)), src[list(pairs.values())].to(dst))
        seen.add(dst.data_ptr())
    decoder.tie_weights()


def build_gpt2_text_decoder(args, tokenizer):
    """
    Build GPT2-based text decoder for MLRG finetuning.

    Preserves original Finetune.build_text_decoder behavior:
        - GPT2Config from distilgpt2_path
        - add cross attention
        - set decoder mode
        - resize token embeddings
        - optionally load cvt2distilgpt2 checkpoint
        - wrap GPT2 decoder with HuggingFace EncoderDecoderModel
    """
    config = transformers.GPT2Config.from_pretrained(args["distilgpt2_path"])
    config.add_cross_attention = True
    config.is_decoder = True

    if args["cvt2distilgpt2_path"] is None:
        decoder = transformers.GPT2LMHeadModel.from_pretrained(
            args["distilgpt2_path"],
            config=config,
        )
        decoder.resize_token_embeddings(len(tokenizer))
    else:
        decoder = transformers.GPT2LMHeadModel(config=config)
        decoder.resize_token_embeddings(len(tokenizer))

        load_cvt_weights(decoder, tokenizer, args["cvt2distilgpt2_path"])

    dummy_encoder = DummyEncoder(hidden_size=decoder.config.hidden_size)

    encoder_decoder = transformers.EncoderDecoderModel(
        encoder=dummy_encoder,
        decoder=decoder,
    )

    return Decoder(encoder_decoder)
