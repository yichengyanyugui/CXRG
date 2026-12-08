from transformers import GPT2TokenizerFast


def build_tokenizer(args):
    tokenizer = GPT2TokenizerFast.from_pretrained(args["distilgpt2_path"])

    tokenizer.add_special_tokens(
        {
            "bos_token": "[BOS]",
            "pad_token": "[PAD]",
            "cls_token": "[CLS]",
            "sep_token": "[SEP]",
            "mask_token": "[MASK]",
            "eos_token": "[EOS]",
            "unk_token": "[UNK]",
        }
    )

    tokenizer.add_tokens(["[NHI]", "[NHPR]"])

    print_tokenizer_special_tokens(tokenizer)

    return tokenizer


def print_tokenizer_special_tokens(tokenizer):
    print("Description, Special token, Index")

    for key, value in tokenizer.special_tokens_map.items():
        if key != "additional_special_tokens":
            print(f'{key}, {value}, {getattr(tokenizer, key + "_id")}')
        else:
            for token, token_id in zip(
                tokenizer.additional_special_tokens,
                tokenizer.additional_special_tokens_ids,
            ):
                print(f"additional_special_token, {token}, {token_id}")