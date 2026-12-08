import torchmetrics

from cxrg.evaluation.legacy_metrics.chexbert import RadGraphMetrics, F1CheXbertMetrics
from cxrg.evaluation.legacy_metrics.coco import COCOCaptionMetrics
from cxrg.evaluation.legacy_metrics.report_logger import ReportLogger


def build_finetune_metric_state(args):
    """
    Build Finetune metric and report-logger state.

    Preserves original Finetune.__init__ behavior:
        - val_best_scores
        - time_sum
        - train loss metric
        - val/test COCO metrics
        - val/test F1-CheXbert metrics
        - val/test RadGraph metrics
        - val/test ReportLogger
    """
    return {
        "val_best_scores": {
            "best_epoch": -1,
            "best_monitor_metric": -1.0,
        },
        "time_sum": 0,
        "train_loss_metric": torchmetrics.MeanMetric(),
        "val_coco_metrics": COCOCaptionMetrics(
            metrics=["bleu", "cider", "rouge", "meteor"],
        ),
        "test_coco_metrics": COCOCaptionMetrics(
            metrics=["bleu", "cider", "rouge", "meteor"],
            save=False,
        ),
        "val_f1chexbert_metrics": F1CheXbertMetrics(
            chexbert_path=args["chexbert_path"],
            model_path=args["bert_path"],
            mbatch_size=16,
            exp_dir=args["exp_dir_trial"],
        ),
        "test_f1chexbert_metrics": F1CheXbertMetrics(
            chexbert_path=args["chexbert_path"],
            model_path=args["bert_path"],
            mbatch_size=16,
            exp_dir=args["exp_dir_trial"],
        ),
        "val_radgraph_metrics": RadGraphMetrics(
            radgraph_path=args["radgraph_path"],
            backbone_path=args.get("radgraph_backbone_path"),
            mbatch_size=16,
            exp_dir=args["exp_dir_trial"],
        ),
        "test_radgraph_metrics": RadGraphMetrics(
            radgraph_path=args["radgraph_path"],
            backbone_path=args.get("radgraph_backbone_path"),
            mbatch_size=16,
            exp_dir=args["exp_dir_trial"],
        ),
        "val_report_logger": ReportLogger(
            exp_dir=args["exp_dir_trial"],
            split="val_reports",
        ),
        "test_report_logger": ReportLogger(
            exp_dir=args["exp_dir_trial"],
            split="test_reports",
        ),
    }


def attach_finetune_metric_state(module, args):
    """
    Attach Finetune metric/report-logger objects to the LightningModule.

    Keeps public attribute names unchanged.
    """
    state = build_finetune_metric_state(args)

    for name, value in state.items():
        setattr(module, name, value)

    return module
