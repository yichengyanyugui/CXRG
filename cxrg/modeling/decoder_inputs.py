def build_decoder_inputs_from_tokenized(inputs, sep_token_id, pad_token_id):
    """
    Build decoder_input_ids, decoder_attention_mask, and label_ids.

    Preserves original Finetune.obtain_decoder_input_ids behavior.
    """
    decoder_input_ids = inputs["input_ids"]
    decoder_attention_mask = inputs["attention_mask"][:, :-1]  # string + [eos]
    label_ids = decoder_input_ids[:, 1:].detach().clone()
    label_ids[label_ids == pad_token_id] = -100

    decoder_input_ids = decoder_input_ids[:, :-1]
    decoder_input_ids[decoder_input_ids == sep_token_id] = pad_token_id

    return decoder_input_ids, decoder_attention_mask, label_ids


def decode_reference_reports(tokenizer, text, max_length):
    """
    Tokenize and decode reference reports.

    Preserves original Finetune.obtain_reference_reports behavior.
    """
    inputs = tokenizer(
        text,
        padding=True,
        max_length=max_length,
        truncation=True,
        return_tensors="pt",
    )

    ref_reports = tokenizer.batch_decode(
        inputs["input_ids"],
        skip_special_tokens=True,
    )

    return ref_reports
