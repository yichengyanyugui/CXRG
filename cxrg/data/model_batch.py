"""Map MLRG's anchor-first batch to the per-anchor groups consumed by MVAFM."""
import numpy as np
import torch


def unwrap_report(text):
    return text.removeprefix("[CLS]").removesuffix("[SEP]").strip()


def visual_batch(images, study_keys, positions, count, vocabulary):
    # Two anchors from the same study each remain an example and keep their own query view.
    groups = []
    for i, key in enumerate(study_keys[:count]):
        related = np.flatnonzero(study_keys == key).tolist()
        groups.append([i] + [j for j in related if j != i])
    order = [i for group in groups for i in group]
    tagged = [str(positions[j]) for j in order]
    prior = [tag.endswith("_prior") for tag in tagged]
    views = [vocabulary.get(tag.removesuffix("_latest_prior").upper(), vocabulary["UNK"])
             for tag in tagged]
    return dict(pixels=images, order=torch.tensor(order, device=images.device),
                prior=torch.tensor(prior, device=images.device), counts=list(map(len, groups)),
                views=torch.tensor(views, device=images.device), study=study_keys[:count],
                image_study=study_keys,
                image_prior=torch.tensor([str(tag).endswith("_prior") for tag in positions],
                                         device=images.device),
                patient=[str(key).split("_", 1)[0] for key in study_keys[:count]])


def patient_prompts(indications, histories, args):
    first, second = [], []
    for i in range(len(indications)):
        indication = unwrap_report(indications[i]).strip() if args["is_indication"] else ""
        history = unwrap_report(histories[i]) if args["is_prior_report"] else ""
        indication = indication.replace("[SEP]", "").strip()
        first.append("" if indication == "[NHI]" else indication)
        second.append("" if history == "[NHPR]" else history)
    return first, second
