from typing import Any, Dict, List


def has_valid_factual_serialization(item: Dict[str, Any]) -> bool:
    return len(item["findings_factual_serialization"]) != 0


def build_pretrain_report(item: Dict[str, Any], report_style: str) -> str:
    if report_style == "factual_serialization":
        findings_fs = list(
            map(
                lambda x: str(x).strip().lower(),
                item["findings_factual_serialization"],
            )
        )
        return "[CLS]" + "[SEP]".join(findings_fs) + "[SEP]"

    findings = item["findings"].strip().lower()
    return "[CLS]" + findings + "[SEP]"


def build_pretrain_examples(args: Dict[str, Any], items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    examples = []

    for item in items:
        if not has_valid_factual_serialization(item):
            continue

        examples.append(
            {
                "id": item["id"],
                "anchor_scan": item["anchor_scan"],
                "auxiliary_references": item["auxiliary_references"],
                "report": build_pretrain_report(item, args["report_style"]),
                "prior_study": item["prior_study"],
            }
        )

    return examples


def build_finetune_indication(item: Dict[str, Any]) -> str:
    indication = (
        item["indication_pure"].strip().lower()
        if len(item["indication_pure"]) != 0
        else "[NHI]"
    )

    return "[CLS]" + indication + "[SEP]"


def build_finetune_report(item: Dict[str, Any]) -> str:
    return "[BOS]" + item["findings"].strip().lower() + "[EOS]"


def build_finetune_examples(args: Dict[str, Any], items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    examples = []

    for item in items:
        if not has_valid_factual_serialization(item):
            continue

        examples.append(
            {
                "id": item["id"],
                "anchor_scan": item["anchor_scan"],
                "auxiliary_references": item["auxiliary_references"],
                "report": build_finetune_report(item),
                "indication": build_finetune_indication(item),
                "prior_study": item["prior_study"],
            }
        )

    return examples
