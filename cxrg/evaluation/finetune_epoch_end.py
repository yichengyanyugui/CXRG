def add_report_composite_scores(scores):
    """
    Add composite report-generation scores.

    Preserves original MLRG definitions:
        RB  = F1-Radgraph-partial + chen_bleu_4
        RC  = F1-Radgraph-partial + chexbert_all_micro_f1
        RCB = F1-Radgraph-partial + chen_bleu_4 + chexbert_all_micro_f1
    """
    scores["RB"] = scores["F1-Radgraph-partial"] + scores["chen_bleu_4"]
    scores["RC"] = scores["F1-Radgraph-partial"] + scores["chexbert_all_micro_f1"]
    scores["RCB"] = (
        scores["F1-Radgraph-partial"]
        + scores["chen_bleu_4"]
        + scores["chexbert_all_micro_f1"]
    )

    return scores


def compute_and_reset_report_scores(
    radgraph_metrics,
    f1chexbert_metrics,
    coco_metrics,
):
    """
    Compute and reset report-generation metrics.

    Preserves original metric order:
        RadGraph
        F1-CheXbert
        COCO
        composite RB/RC/RCB
    """
    scores = {}

    output = radgraph_metrics.compute()
    scores.update(output)
    radgraph_metrics.reset()

    output = f1chexbert_metrics.compute()
    scores.update(output)
    f1chexbert_metrics.reset()

    output = coco_metrics.compute()
    scores.update(output)
    coco_metrics.reset()

    return add_report_composite_scores(scores)


def run_finetune_validation_epoch_end(
    current_epoch,
    args,
    val_report_logger,
    val_radgraph_metrics,
    val_f1chexbert_metrics,
    val_coco_metrics,
    val_best_scores,
    log_dict_fn,
    logger,
):
    """
    Run Finetune validation epoch-end reporting.

    Returns updated val_best_scores.
    """
    val_report_logger.compute(current_epoch)
    val_report_logger.reset()

    scores = compute_and_reset_report_scores(
        val_radgraph_metrics,
        val_f1chexbert_metrics,
        val_coco_metrics,
    )

    log_dict_fn(
        {f"{k}": v for k, v in scores.items()},
        on_step=False,
        on_epoch=True,
    )

    monitor_metric = args["monitor_metric"]

    if scores[monitor_metric] > val_best_scores["best_monitor_metric"]:
        val_best_scores = {
            "best_epoch": current_epoch,
            "best_monitor_metric": scores[monitor_metric],
        }

    metrics_item = "\n".join([f"{k}: {v}" for k, v in scores.items()])
    logger.info(
        "###############################################################\n"
        f"Epoch {current_epoch}, Validation is over, current metrics:\n"
        f"best validation epoch: {val_best_scores['best_epoch']}, "
        f"best val_metrics: {monitor_metric} = {val_best_scores['best_monitor_metric']}\n"
        f"{metrics_item} \n"
    )

    return val_best_scores


def run_finetune_test_epoch_end(
    current_epoch,
    time_sum,
    test_set,
    test_report_logger,
    test_radgraph_metrics,
    test_f1chexbert_metrics,
    test_coco_metrics,
    log_dict_fn,
    logger,
):
    """
    Run Finetune test epoch-end reporting.

    Preserves original stdout prints, report logging, metric aggregation,
    Lightning logging and logger output.
    """
    print(f"all time is {time_sum}, the average time of each image is {time_sum / len(test_set)}")

    test_report_logger.log(1)
    test_report_logger.compute(current_epoch)
    test_report_logger.reset()

    scores = compute_and_reset_report_scores(
        test_radgraph_metrics,
        test_f1chexbert_metrics,
        test_coco_metrics,
    )

    print("\n")
    print(scores)

    log_dict_fn(
        {f"{k}": v for k, v in scores.items()},
        on_step=False,
        on_epoch=True,
    )

    metrics_item = "\n".join([f"{k}: {v}" for k, v in scores.items()])
    logger.info(
        "###############################################################\n"
        f"test is over, current metrics:"
        f"{metrics_item} \n"
    )

    return scores
