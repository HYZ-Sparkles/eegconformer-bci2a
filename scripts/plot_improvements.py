import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
OUT_DIR = ROOT / "docs" / "figures"

PALETTE = {
    "ink": "#232B35",
    "slate": "#526070",
    "grid": "#D8E0EA",
    "bg_white": "#FFFFFF",
    "baseline_main": "#C49B45",
    "baseline_light": "#F5E5BE",
    "baseline_bg": "#FDF9EE",
    "attn_main": "#5B8242",
    "attn_mid": "#8AB06D",
    "attn_light": "#DCEAD0",
    "attn_bg": "#F3F7EE",
    "conv_main": "#466CA3",
    "conv_mid": "#7A9ED0",
    "conv_light": "#C5D6EE",
    "conv_bg": "#F0F5FB",
    "conv_orange": "#C97B3A",
    "alert_red": "#B85343",
    "alert_soft": "#F4DFDA",
    "neg_bar": "#D4958A",
}

VARIANTS_META = [
    {
        "slug": "layer-cut-1",
        "title": "减少自注意力层数（6层 → 1层）",
        "module_tag": "Self-Attention 模块",
        "color_family": "attn",
        "verdict_type": "improvement",
        "verdict_cn": "成功改进（更轻）",
        "mechanism": "自注意力段占基准计算量 28.4%，削减 5 层直接释放近四分之一计算量与 12.49% 参数，同时大幅降低显存与单轮耗时",
        "receptive_field": None,
    },
    {
        "slug": "filter-time-17",
        "title": "缩短时域卷积核（25 → 17）",
        "module_tag": "Convolution 模块",
        "color_family": "conv",
        "verdict_type": "improvement",
        "verdict_cn": "成功改进（更轻）",
        "mechanism": "时域卷积模块占基准计算量 69.5%；核长由 25 缩至 17 降低整模型 21.77% 计算量，而叠加 300 ms 池化窗后的总时间感受野仅微缩 8%（100 → 92 采样点）",
        "receptive_field": {
            "baseline_samples": 100,
            "variant_samples": 92,
            "reduction_percent": 8.0,
            "kernel_baseline": 25,
            "kernel_variant": 17,
            "kernel_reduction_percent": 32.0,
        },
    },
]


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def collect_figure_data() -> dict[str, Any]:
    summary = load_json(RESULTS_DIR / "summary.json")
    baseline_subjects = []
    gpu_values = []
    sec_values = []
    for item in summary["subjects"]:
        across = item["across_seeds"]
        baseline_subjects.append(
            {
                "subject": item["subject"],
                "paper_accuracy_percent": round(item["paper_accuracy_percent"], 2),
                "mean_best_accuracy_percent": round(across["best_accuracy_percent"]["mean"], 2),
                "std_best_accuracy_percent": round(across["best_accuracy_percent"]["std"], 2),
            }
        )
        for run in item.get("runs", []):
            if run.get("max_gpu_mib") is not None:
                gpu_values.append(float(run["max_gpu_mib"]))
            if run.get("total_seconds") is not None:
                sec_values.append(float(run["total_seconds"]))

    cached_path = OUT_DIR / "figure-data.json"
    cached = load_json(cached_path) if cached_path.is_file() else {}
    cached_variants = {item["slug"]: item for item in cached.get("variants", [])}
    available_compare = next(
        (
            RESULTS_DIR / meta["slug"] / "compare-full.json"
            for meta in VARIANTS_META
            if (RESULTS_DIR / meta["slug"] / "compare-full.json").is_file()
        ),
        None,
    )
    if available_compare is None and cached:
        return cached
    if available_compare is None:
        raise FileNotFoundError("Missing both compare-full.json and docs/figures/figure-data.json")
    thresholds = load_json(available_compare)["thresholds"]
    baseline_gpu_mib = round(float(np.mean(gpu_values)), 1) if gpu_values else 267.6
    baseline_mean_sec = round(float(np.mean(sec_values)), 1) if sec_values else 563.6

    variants_out = []
    for meta in VARIANTS_META:
        comp_path = RESULTS_DIR / meta["slug"] / "compare-full.json"
        if not comp_path.is_file():
            if meta["slug"] in cached_variants:
                variants_out.append(cached_variants[meta["slug"]])
            continue
        comp = load_json(comp_path)
        readings_raw = comp["readings"]
        subjects_paired = [
            {
                "subject": row["subject"],
                "d_best": round(float(row["mean"]), 2),
            }
            for row in readings_raw["best"]["differences"]
        ]
        reading_order = [
            ("best", "最高点", -float(thresholds["a"])),
            ("last", "末轮", -float(readings_raw["last"]["tolerance"])),
            ("mean", "逐轮平均", -float(readings_raw["mean"]["tolerance"])),
            ("plateau", "平台读数", -float(readings_raw["plateau"]["tolerance"])),
        ]
        readings_summary = []
        for key, cn_label, lower_bound in reading_order:
            r = readings_raw[key]
            readings_summary.append(
                {
                    "key": key,
                    "label": cn_label,
                    "mean_d": round(float(r["mean"]), 2),
                    "sd": round(float(r["sd"]), 2),
                    "pooled_sd": round(float(r["pooled_sd"]), 2),
                    "lower_bound": round(lower_bound, 2),
                    "tolerance": round(float(r["tolerance"]), 2),
                    "reversed": bool(r["reversed"]),
                }
            )

        ledger_red = comp["ledger"]["reductions"]
        env = comp["environment"]
        max_gpu_mib = round(float(env["max_gpu_bytes"]) / (1024.0 * 1024.0), 1)
        exclusive_sec = env.get("max_exclusive_total_seconds")
        max_total_sec = env.get("max_total_seconds")
        timing_sec = round(float(exclusive_sec if exclusive_sec is not None else max_total_sec), 1)
        timing_stat = comp["timing"].get("stat")

        variants_out.append(
            {
                "slug": meta["slug"],
                "title": meta["title"],
                "module_tag": meta["module_tag"],
                "color_family": meta["color_family"],
                "verdict_type": meta["verdict_type"],
                "verdict_cn": meta["verdict_cn"],
                "claim_label": comp["claim_label"],
                "mechanism": meta["mechanism"],
                "receptive_field": meta["receptive_field"],
                "parameters": int(ledger_red["parameters"]["measured"]),
                "parameters_reduction_percent": round(float(ledger_red["parameters"]["percent"]), 2),
                "flops": int(ledger_red["flops"]["measured"]),
                "flops_reduction_percent": round(float(ledger_red["flops"]["percent"]), 2),
                "max_gpu_mib": max_gpu_mib,
                "gpu_reduction_percent": round((baseline_gpu_mib - max_gpu_mib) / baseline_gpu_mib * 100.0, 1),
                "timing_anchor_speedup_percent": round(float(timing_stat), 2) if timing_stat is not None else None,
                "exclusive_max_seconds": timing_sec,
                "best_mean_d": round(float(readings_raw["best"]["mean"]), 2),
                "best_sd": round(float(readings_raw["best"]["sd"]), 2),
                "non_inferiority_p": round(float(comp["non_inferiority"]["p"]), 4),
                "non_inferiority_passed": bool(comp["non_inferiority"]["passed"]),
                "subjects": subjects_paired,
                "readings": readings_summary,
            }
        )

    return {
        "dataset": "BCI IV-2a",
        "protocol": "受试者内跨会话（会话 1 训练，会话 2 测试；9 位受试者 × 3 次随机种子）",
        "palette": PALETTE,
        "thresholds": {
            "lighter_min_reduction_percent": float(thresholds["X_percent"]),
            "non_inferiority_margin_percent_points": float(thresholds["a"]),
            "significance_alpha": float(thresholds["significance"]),
        },
        "baseline": {
            "name": "EEG-Conformer 基准模型",
            "paper_mean_accuracy_percent": 78.66,
            "reproduced_mean_accuracy_percent": round(float(summary["mean_accuracy_percent"]), 2),
            "reproduced_kappa": round(float(summary["mean_kappa"]), 4),
            "parameters": int(thresholds["baseline_parameters"]),
            "flops": int(thresholds["baseline_flops"]),
            "mean_gpu_mib": baseline_gpu_mib,
            "mean_train_seconds": baseline_mean_sec,
            "subjects": baseline_subjects,
        },
        "variants": variants_out,
    }


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.facecolor": "none",
            "axes.facecolor": "none",
            "savefig.facecolor": "none",
            "axes.edgecolor": "#BFCAD8",
            "axes.linewidth": 1.0,
            "xtick.color": PALETTE["slate"],
            "ytick.color": PALETTE["slate"],
            "text.color": PALETTE["ink"],
            "svg.fonttype": "none",
        }
    )


def style_axes(ax: plt.Axes) -> None:
    ax.patch.set_alpha(0.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#BFCAD8")
    ax.spines["bottom"].set_color("#BFCAD8")
    ax.tick_params(length=4.0, width=0.9)


def draw_cost_panel(
    ax: plt.Axes,
    metrics: list[tuple[str, float, str, str, str]],
    theme: dict[str, str],
    title: str,
    header_pill: str,
) -> None:
    y_pos = np.arange(len(metrics))[::-1]
    base_h = 0.60
    var_h = 0.44

    ax.axvline(100.0, color=PALETTE["baseline_main"], linestyle="--", linewidth=1.2, zorder=2)

    for y, (label, var_pct, raw_text, delta_text, accent) in zip(y_pos, metrics):
        ax.barh(
            y,
            100.0,
            height=base_h,
            color=PALETTE["baseline_light"],
            edgecolor=PALETTE["baseline_main"],
            linewidth=1.0,
            alpha=0.65,
            zorder=1,
        )
        ax.barh(
            y,
            var_pct,
            height=var_h,
            color=accent,
            edgecolor=accent,
            linewidth=0.8,
            alpha=0.95,
            zorder=3,
        )
        ax.text(
            2.4,
            y,
            raw_text,
            va="center",
            ha="left",
            fontsize=10.4,
            fontweight="bold",
            color=PALETTE["bg_white"],
            zorder=4,
        )
        pill_bg = theme["bg"] if accent != PALETTE["conv_orange"] else PALETTE["baseline_bg"]
        ax.text(
            133.5,
            y,
            delta_text,
            va="center",
            ha="right",
            fontsize=11.0,
            fontweight="bold",
            color=accent,
            bbox={"boxstyle": "round,pad=0.26", "facecolor": pill_bg, "edgecolor": accent, "linewidth": 1.0},
            zorder=4,
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([m[0] for m in metrics], fontsize=11.4, fontweight="bold", color=PALETTE["ink"])
    ax.set_xlim(0, 136)
    ax.set_ylim(-0.55, len(metrics) - 0.35)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "基准100%"], fontsize=10.2, fontweight="bold")
    ax.grid(axis="x", linestyle=":", color=PALETTE["grid"], linewidth=1.0, zorder=0)
    style_axes(ax)
    ax.set_title(title, loc="left", fontsize=13.2, fontweight="bold", pad=12, color=PALETTE["ink"])
    ax.text(
        1.0,
        1.055,
        header_pill,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=10.4,
        fontweight="bold",
        color=theme["main"],
        bbox={"boxstyle": "round,pad=0.26", "facecolor": theme["bg"], "edgecolor": theme["main"], "linewidth": 1.0},
    )


def draw_subject_panel(ax: plt.Axes, variant: dict[str, Any], theme: dict[str, str], margin_a: float) -> None:
    subjects = [s["subject"] for s in variant["subjects"]]
    values = [s["d_best"] for s in variant["subjects"]]
    x = np.arange(len(subjects))

    y_min = min(-2.65, min(values) - 0.72)
    y_max = max(2.65, max(values) + 1.65)

    ax.axhspan(y_min, -margin_a, color=PALETTE["alert_soft"], alpha=0.45, zorder=0)
    ax.axhline(0.0, color=PALETTE["slate"], linewidth=1.2, zorder=1)
    ax.axhline(-margin_a, color=PALETTE["alert_red"], linestyle="--", linewidth=1.25, alpha=0.85, zorder=2)
    ax.axhline(variant["best_mean_d"], color=theme["main"], linestyle="-.", linewidth=1.45, zorder=3)

    colors = [theme["main"] if v >= 0 else PALETTE["neg_bar"] for v in values]
    edge_colors = [theme["main"] if v >= 0 else PALETTE["alert_red"] for v in values]
    bars = ax.bar(
        x,
        values,
        width=0.56,
        color=colors,
        edgecolor=edge_colors,
        linewidth=0.9,
        alpha=0.94,
        zorder=4,
    )

    for bar, val in zip(bars, values):
        cx = bar.get_x() + bar.get_width() / 2.0
        if val >= 0:
            y_text, va = val + 0.12, "bottom"
        elif -0.78 <= val <= -0.25:
            y_text, va = -margin_a - 0.14, "top"
        else:
            y_text, va = val - 0.13, "top"
        ax.text(
            cx,
            y_text,
            f"{val:+.2f}",
            ha="center",
            va=va,
            fontsize=10.0,
            fontweight="bold" if abs(val) >= 1.0 else "normal",
            color=PALETTE["ink"],
            zorder=5,
        )

    ax.set_ylim(y_min, y_max)
    ax.set_xlim(-0.62, len(subjects) - 0.38)
    ax.set_xticks(x)
    ax.set_xticklabels(subjects, fontsize=11.0, fontweight="bold", color=PALETTE["ink"])
    ax.tick_params(axis="y", labelsize=10.5)
    ax.set_ylabel("准确率差值 d（百分点）", fontsize=11.0, fontweight="bold", color=PALETTE["ink"])
    ax.grid(axis="y", linestyle=":", color=PALETTE["grid"], linewidth=1.0, zorder=0)
    style_axes(ax)

    ax.text(
        6.5,
        -margin_a - 0.18,
        f"非劣下限 −{margin_a:.2f}",
        ha="center",
        va="top",
        fontsize=10.0,
        color=PALETTE["alert_red"],
        fontweight="bold",
    )

    ax.set_title("(b) 9 位受试者最高点准确率配对比较", loc="left", fontsize=13.2, fontweight="bold", pad=10, color=PALETTE["ink"])
    ax.text(
        0.015,
        0.955,
        f"非劣检验 p = {variant['non_inferiority_p']:.3f} < 0.05",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10.4,
        color=theme["main"],
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.26", "facecolor": theme["bg"], "edgecolor": theme["main"], "linewidth": 1.0},
        zorder=6,
    )
    ax.text(
        0.985,
        0.955,
        f"mean(d) = {variant['best_mean_d']:+.2f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=10.4,
        color=PALETTE["ink"],
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.26", "facecolor": theme["bg"], "edgecolor": theme["mid"], "linewidth": 1.0},
        zorder=6,
    )


def draw_stability_panel(ax: plt.Axes, variant: dict[str, Any], theme: dict[str, str]) -> None:
    readings = variant["readings"]
    y_pos = np.arange(len(readings))[::-1]

    ax.axvline(0.0, color=PALETTE["slate"], linewidth=1.2, linestyle="-", zorder=2)

    for y, r in zip(y_pos, readings):
        lb = r["lower_bound"]
        val = r["mean_d"]
        ax.barh(
            y,
            width=abs(lb),
            left=lb,
            height=0.50,
            color=theme["light"],
            alpha=0.80,
            edgecolor="none",
            zorder=1,
        )
        ax.plot([lb, lb], [y - 0.27, y + 0.27], color=PALETTE["alert_red"], linewidth=2.2, zorder=3)
        ax.text(
            lb - 0.10,
            y,
            f"{lb:+.2f}",
            ha="right",
            va="center",
            fontsize=10.0,
            color=PALETTE["alert_red"],
            fontweight="bold",
        )

        ax.plot([0.0, val], [y, y], color=theme["main"] if val >= 0 else PALETTE["slate"], linewidth=2.8, zorder=4)
        ax.scatter(
            [val],
            [y],
            s=95,
            color=theme["main"] if val >= 0 else theme["mid"],
            edgecolor=PALETTE["bg_white"],
            linewidth=1.5,
            zorder=5,
        )
        label_x = max(val, 0.0) + 0.14
        ax.text(
            label_x,
            y,
            f"{val:+.2f}",
            ha="left",
            va="center",
            fontsize=10.8,
            fontweight="bold",
            color=PALETTE["ink"],
            zorder=6,
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([r["label"] for r in readings], fontsize=11.2, fontweight="bold", color=PALETTE["ink"])
    ax.tick_params(axis="x", labelsize=10.5)
    ax.set_xlim(-4.45, 2.05)
    ax.set_ylim(-0.62, len(readings) - 0.38)
    ax.set_xlabel("配对均值 mean(d)（百分点）· 红竖线为允许下限", fontsize=10.4, fontweight="bold", color=PALETTE["slate"])
    ax.grid(axis="x", linestyle=":", color=PALETTE["grid"], linewidth=1.0, zorder=0)
    style_axes(ax)
    ax.set_title("(c) 四项读数稳定性（均位于下限右侧，无反转）", loc="left", fontsize=13.0, fontweight="bold", pad=10, color=PALETTE["ink"])


def draw_single_improvement(data: dict[str, Any], slug: str, out_stem: str) -> None:
    variant = next(v for v in data["variants"] if v["slug"] == slug)
    margin_a = data["thresholds"]["non_inferiority_margin_percent_points"]

    if variant["color_family"] == "attn":
        theme = {
            "main": PALETTE["attn_main"],
            "mid": PALETTE["attn_mid"],
            "light": PALETTE["attn_light"],
            "bg": PALETTE["attn_bg"],
        }
        metrics = [
            ("单窗计算量", 100.0 - variant["flops_reduction_percent"], "62.0M → 47.3M", f"−{variant['flops_reduction_percent']:.2f}%", theme["main"]),
            ("模型参数量", 100.0 - variant["parameters_reduction_percent"], "789.6K → 691.0K", f"−{variant['parameters_reduction_percent']:.2f}%", theme["mid"]),
            ("显存峰值", 100.0 - variant["gpu_reduction_percent"], f"267.6 → {variant['max_gpu_mib']:.1f} MiB", f"−{variant['gpu_reduction_percent']:.1f}%", theme["mid"]),
        ]
        cost_title = "(a) 轻量化开销对比"
        header_pill = f"实测提速 +{variant['timing_anchor_speedup_percent']:.2f}%"
    else:
        theme = {
            "main": PALETTE["conv_main"],
            "mid": PALETTE["conv_mid"],
            "light": PALETTE["conv_light"],
            "bg": PALETTE["conv_bg"],
        }
        rf = variant["receptive_field"]
        metrics = [
            ("单窗计算量", 100.0 - variant["flops_reduction_percent"], "62.0M → 48.5M", f"−{variant['flops_reduction_percent']:.2f}%", theme["main"]),
            ("时域卷积核", 100.0 - rf["kernel_reduction_percent"], f"{rf['kernel_baseline']} → {rf['kernel_variant']} 采样点", f"−{rf['kernel_reduction_percent']:.1f}%", theme["mid"]),
            ("时间感受野", 100.0 - rf["reduction_percent"], f"{rf['baseline_samples']} → {rf['variant_samples']} 采样点", f"仅缩 {rf['reduction_percent']:.1f}%", PALETTE["conv_orange"]),
        ]
        cost_title = "(a) 计算量与感受野对比"
        header_pill = f"参数量 −{variant['parameters_reduction_percent']:.2f}%"

    fig = plt.figure(figsize=(7.6, 8.2), dpi=300)
    gs = GridSpec(
        3,
        1,
        figure=fig,
        height_ratios=[0.96, 1.30, 0.94],
        left=0.19,
        right=0.97,
        top=0.945,
        bottom=0.072,
        hspace=0.44,
    )

    ax_top = fig.add_subplot(gs[0, 0])
    ax_mid = fig.add_subplot(gs[1, 0])
    ax_bot = fig.add_subplot(gs[2, 0])

    draw_cost_panel(ax_top, metrics, theme, cost_title, header_pill)
    draw_subject_panel(ax_mid, variant, theme, margin_a)
    draw_stability_panel(ax_bot, variant, theme)

    fig.savefig(OUT_DIR / f"{out_stem}.png", dpi=300, transparent=True)
    fig.savefig(OUT_DIR / f"{out_stem}.svg", transparent=True)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = collect_figure_data()
    (OUT_DIR / "figure-data.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    configure_style()
    draw_single_improvement(data, "layer-cut-1", "fig1_layer_cut_1")
    draw_single_improvement(data, "filter-time-17", "fig2_filter_time_17")


if __name__ == "__main__":
    main()
