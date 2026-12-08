from typing import Any, Dict, List, Sequence, Tuple


def build_latest_prior_report(prior_study: Dict[str, Any], args: Dict[str, Any]) -> str:
    """
    Build prior report text from latest_study.

    Preserves original MLRG behavior:
        default report = '[NHPR][SEP]'
        if factual_serialization:
            join findings_factual_serialization with [SEP]
        else:
            use findings + [SEP]
        if not is_indication:
            prepend [CLS]
    """
    report = "[NHPR][SEP]"

    if prior_study:
        cur_prior_report = []

        for key, prior_item in prior_study.items():
            if key != "latest_study":
                continue

            if len(cur_prior_report) == 0 and prior_item["findings"] is not None:
                if args["report_style"] == "factual_serialization":
                    findings_fs = list(
                        map(
                            lambda x: x.strip().lower(),
                            prior_item["findings_factual_serialization"],
                        )
                    )
                    item = "[SEP]".join(findings_fs) + "[SEP]"
                    cur_prior_report.append(item)
                else:
                    cur_prior_report.append(
                        prior_item["findings"].strip().lower() + "[SEP]"
                    )

        if len(cur_prior_report) != 0:
            report = cur_prior_report[0]

    if not args["is_indication"]:
        report = "[CLS]" + report

    return report


def build_prior_reports_and_indications(
    args: Dict[str, Any],
    prior_scans: Sequence[Dict[str, Any]],
    patient_ids,
    indications,
) -> Tuple[List[str], Sequence[str]]:
    """
    Build prior_reports and possibly update indications.

    Preserves original behavior:
        if is_prior_report:
            build prior_reports from prior_scans
        else:
            indications = [i + '[SEP]' for i in indications]
    """
    prior_reports = []

    if args["is_prior_report"]:
        for prior_study, _prior_patient_id in zip(
            prior_scans,
            patient_ids[: len(prior_scans)],
        ):
            report = build_latest_prior_report(prior_study, args)
            prior_reports.append(report)
    else:
        indications = [indication + "[SEP]" for indication in indications]

    return prior_reports, indications
