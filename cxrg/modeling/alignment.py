import torch
import torch.nn.functional as F


def compute_multi_positive_contrastive_loss(image_embeddings, study_ids, is_prior, temp):
    """Contrast distinct current images of the same study before MVAFM fusion.

    Input rows correspond to the original image batch, not the repeated MVAFM
    groups. Prior images and self-pairs never participate. Images without a
    positive are retained as negatives but do not contribute query losses.
    """
    if temp <= 0:
        raise ValueError("Contrastive temperature must be positive")
    if len(study_ids) != len(image_embeddings) or len(is_prior) != len(image_embeddings):
        raise ValueError("MPC requires one study ID and prior flag per image")
    current = ~is_prior.to(device=image_embeddings.device, dtype=torch.bool)
    features = image_embeddings[current].float()
    if len(features) < 2:
        return features.sum() * 0.0
    keys = [str(key) for key, keep in zip(study_ids, current.tolist()) if keep]
    same_study = torch.tensor([[a == b for b in keys] for a in keys],
                              device=features.device, dtype=torch.bool)
    diagonal = torch.eye(len(features), device=features.device, dtype=torch.bool)
    positives = same_study & ~diagonal
    valid = positives.any(dim=1)
    if not valid.any():
        return features.sum() * 0.0
    unit = F.normalize(features, dim=-1)
    logits = (unit @ unit.t() / temp).masked_fill(diagonal, float("-inf"))
    log_probs = F.log_softmax(logits[valid], dim=-1)
    # Mask before summation: multiplying a masked -inf by zero produces NaN.
    positive_log_probs = log_probs.masked_fill(~positives[valid], 0.0)
    return -(positive_log_probs.sum(1) / positives[valid].sum(1)).mean()


def build_patient_alignment_labels(patient_ids, target_device):
    """
    Build multi-positive labels from patient ids.

    Preserves original behavior:
        labels = (patient_ids.reshape(-1, 1) == patient_ids.reshape(1, -1)).astype(int)
        labels = torch.from_numpy(labels).float().to(global_image_embed.device)
        labels = labels / labels.sum(1, keepdim=True)
    """
    labels = (patient_ids.reshape(-1, 1) == patient_ids.reshape(1, -1)).astype(int)
    labels = torch.from_numpy(labels).float().to(target_device)
    labels = labels / labels.sum(1, keepdim=True)

    return labels


def compute_global_alignment_loss(global_image_embed, global_text_embed, patient_ids, temp):
    """
    Compute bidirectional image-text global alignment loss.

    Preserves original Pretrain/Finetune global_alignment_loss behavior.
    """
    patient_ids = patient_ids[: global_image_embed.shape[0]]
    labels = build_patient_alignment_labels(
        patient_ids,
        target_device=global_image_embed.device,
    )

    global_image_embed = F.normalize(global_image_embed, dim=-1, p=2)
    global_text_embed = F.normalize(global_text_embed, dim=-1, p=2)

    instance_sim_image_to_text = global_image_embed @ global_text_embed.t()
    instance_sim_text_to_image = global_text_embed @ global_image_embed.t()

    loss_image_to_text = F.cross_entropy(
        instance_sim_image_to_text / temp,
        labels,
    )
    loss_text_to_image = F.cross_entropy(
        instance_sim_text_to_image / temp,
        labels,
    )

    instance_loss = (loss_image_to_text + loss_text_to_image) / 2.0

    return instance_loss
