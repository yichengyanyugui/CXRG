import json
from typing import Any, Dict, List


def load_annotation(ann_path: str) -> Dict[str, Any]:
    """
    Load MLRG annotation json.
    """
    with open(ann_path, "r", encoding="utf-8") as file:
        return json.loads(file.read())


def get_split_items(annotation: Dict[str, Any], split: str) -> List[Dict[str, Any]]:
    if split not in annotation:
        raise KeyError(
            f"Split '{split}' not found in annotation. "
            f"Available splits: {list(annotation.keys())}"
        )

    return annotation[split]


def count_current_view_images(item: Dict[str, Any]) -> int:
    anchor_num = len(item["anchor_scan"]["image_path"])
    auxiliary_num = len(item["auxiliary_references"]["image_path"])

    return anchor_num + auxiliary_num


def filter_twoview_items(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Keep only samples with exactly two current-view images.
    """
    filtered_items = []

    for item in items:
        if count_current_view_images(item) != 2:
            continue

        filtered_items.append(item)

    return filtered_items


def load_pretrain_split_items(args: Dict[str, Any], split: str) -> List[Dict[str, Any]]:
    annotation = load_annotation(args["ann_path"])
    return get_split_items(annotation, split)


def load_finetune_split_items(args: Dict[str, Any], split: str) -> List[Dict[str, Any]]:
    annotation = load_annotation(args["ann_path"])
    items = get_split_items(annotation, split)

    if args["data_name"] == "twoview_cxr":
        items = filter_twoview_items(items)

    return items
