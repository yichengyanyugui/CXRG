"""Export saved K-sensitivity metrics using only the Python standard library."""
import argparse
import csv
import math
from pathlib import Path


IDENTIFIERS = [("inference_k", "K"), ("split", "数据划分")]
CLINICAL = [
    ("F1-Radgraph-partial", "RadGraph-F1 (partial)"),
    ("chexbert_all_micro_p", "Precision (CheXbert-micro)"),
    ("chexbert_all_micro_r", "Recall (CheXbert-micro)"),
    ("chexbert_all_micro_f1", "F1 (CheXbert-micro)"),
]
NLG = [
    ("chen_bleu_1", "BLEU-1"), ("chen_bleu_2", "BLEU-2"),
    ("chen_bleu_3", "BLEU-3"), ("chen_bleu_4", "BLEU-4"),
    ("chen_meteor", "METEOR"), ("chen_rouge", "ROUGE-L"),
    ("chen_cider", "CIDEr"),
]
OTHER_CLINICAL = [
    ("chexbert_all_macro_p", "14标签 macro P"),
    ("chexbert_all_macro_r", "14标签 macro R"),
    ("chexbert_all_macro_f1", "14标签 macro F1"),
    ("chexbert_5_micro_f1", "5类 micro F1"),
    ("chexbert_5_macro_f1", "5类 macro F1"),
    ("chexbert_accuracy", "5类标签完全匹配准确率"),
]
EVIDENCE = [
    ("mean_retrieved", "平均检索数"), ("mean_retained", "平均保留数"),
    ("rejection_rate", "拒绝率"), ("no_evidence_rate", "无证据比例"),
    ("fewer_than_k_rate", "检索不足K比例"),
]


def display_value(value):
    if value is None or value == "":
        return "未记录"
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Non-finite metric: {value!r}")
    return f"{number:.4f}"


def markdown_table(rows, metrics):
    columns = IDENTIFIERS + metrics
    lines = ["| " + " | ".join(label for _, label in columns) + " |",
             "|" + "---|" * len(columns)]
    for row in rows:
        values = [str(row["inference_k"]), str(row["split"])]
        values.extend(display_value(row.get(key)) for key, _ in metrics)
        lines.append("| " + " | ".join(values) + " |")
    return lines


def render_summary(rows):
    lines = ["# 推理阶段检索数量敏感性分析", "",
             "固定同一训练权重、报告库、拒绝阈值与生成设置，仅改变推理 K。",
             "下表直接整理已保存的评估结果，缺失值标记为“未记录”，不补零、不重算指标。", ""]
    for title, metrics in [("临床指标", CLINICAL), ("自然语言生成指标", NLG),
                           ("其他 CheXbert 统计口径", OTHER_CLINICAL), ("证据数量统计", EVIDENCE)]:
        lines.extend(["## " + title, "", *markdown_table(rows, metrics), ""])
    lines.extend([
        "## 统计口径", "",
        "- RadGraph-F1 对应 F1-Radgraph-partial，使用项目已有的 partial 口径。",
        "- 主表 Precision、Recall、F1 分别对应 chexbert_all_micro_p、"
        "chexbert_all_micro_r、chexbert_all_micro_f1；使用全部 14 个标签（含 No Finding）的 micro 统计。",
        "- 当前 CheXbert 实现将阳性及不确定标签（1、3）映射为 1，其余映射为 0。"
        "主表的 P/R/F1 不属于 RadGraph，亦不能与 macro 或 5 类指标混用。",
        "- 证据数量按生成报告样本平均；拒绝率、无证据比例等均使用保存的原始统计值。",
        "- Markdown 保留四位小数，CSV 保留源结果精度；所有分数保持原始量纲，未乘以 100。",
        "- 本表只包含已保存的 K 组。汇总文件的存在不表示整个实验完成，应同时检查原目录 complete.json。",
        "- 验证集结果用于参数选择；测试集结果用于预先声明的评价，不能据此反复选参。",
        "- 本实验不比较不同训练 K，不据此宣称某个训练 K 最优。", "",
    ])
    return "\n".join(lines)


def export_metrics(summary_path, output_dir=None):
    summary_path = Path(summary_path).resolve()
    with summary_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        rows = list(reader)
    if not rows or not {"inference_k", "split"}.issubset(fields):
        raise ValueError("Expected a nonempty sensitivity summary.csv with inference_k and split")
    if len({(row["inference_k"], row["split"]) for row in rows}) != len(rows):
        raise ValueError("Duplicate K/split rows in summary.csv")
    markdown = render_summary(rows)
    destination = (Path(output_dir).resolve() if output_dir else summary_path.parent / "完整指标汇总")
    filenames = ["完整指标汇总.md", "clinical_metrics.csv", "nlp_metrics.csv", "all_metrics.csv"]
    if summary_path in [destination / name for name in filenames]:
        raise ValueError("Output must not overwrite the source CSV")
    destination.mkdir(parents=True, exist_ok=True)
    (destination / filenames[0]).write_text(markdown, encoding="utf-8")
    for name, columns in [("clinical_metrics.csv", IDENTIFIERS + CLINICAL),
                          ("nlp_metrics.csv", IDENTIFIERS + NLG),
                          ("all_metrics.csv", [(key, key) for key in fields])]:
        with (destination / name).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow([label for _, label in columns])
            writer.writerows([[row.get(key, "") for key, _ in columns] for row in rows])
    print(f"Read {len(rows)} saved K groups from: {summary_path}")
    for name in filenames:
        print(destination / name)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", required=True, type=Path, help="Existing sensitivity summary.csv")
    parser.add_argument("--output-dir", type=Path, help="Default: sibling 完整指标汇总 directory")
    args = parser.parse_args()
    export_metrics(args.summary, args.output_dir)


if __name__ == "__main__":
    main()
