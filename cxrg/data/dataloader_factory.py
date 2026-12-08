from torch.utils.data import DataLoader

from cxrg.data.legacy_datasets import PretrainDinov2CollateFn, FinetuneDinov2CollateFn


def build_pretrain_dataloader(dataset, args, image_processor, split: str):
    collate_fn = PretrainDinov2CollateFn(
        args["images_dir"],
        image_processor,
        args["is_multiview_learning"],
        args["is_prior_scan"],
    )

    return DataLoader(
        dataset,
        batch_size=args["batch_size"],
        num_workers=args["num_workers"],
        shuffle=(split == "train"),
        collate_fn=collate_fn,
    )


def build_finetune_dataloader(dataset, args, image_processor, split: str):
    collate_fn = FinetuneDinov2CollateFn(args, image_processor)

    return DataLoader(
        dataset,
        batch_size=args["batch_size"],
        num_workers=args["num_workers"],
        shuffle=(split == "train"),
        collate_fn=collate_fn,
    )
