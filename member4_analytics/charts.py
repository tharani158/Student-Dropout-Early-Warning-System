"""Generate a downloadable SVG of aggregate analytics."""
from html import escape


def report_chart(report: dict) -> str:
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="840" role="img">',
        '<title>Student dropout analytics charts</title>',
        '<style>text{font:14px sans-serif;fill:#162b39}.heading{font:bold 21px sans-serif}</style>',
    ]
    y = 36

    def heading(label: str) -> None:
        nonlocal y
        svg.append(f'<text class="heading" x="24" y="{y}">{escape(label)}</text>')
        y += 27

    def bar(label: str, value: float, maximum: float, suffix: str = "") -> None:
        nonlocal y
        width = 395 * max(0, min(1, value / maximum))
        svg.append(f'<text x="24" y="{y}">{escape(label)}</text>')
        svg.append(f'<rect x="330" y="{y - 12}" width="{width:.2f}" height="14" fill="#287a82"/>')
        svg.append(f'<text x="740" y="{y}">{value:.4g}{suffix}</text>')
        y += 24

    heading("Predicted risk distribution")
    risks = report["summary"]["risk_distribution"]
    for label, count in sorted(risks.items()):
        bar(label, count, max(risks.values(), default=1) or 1)
    y += 22
    heading("Holdout ROC AUC")
    for row in report["model_comparison"]["metrics"]:
        if row["ROC AUC"] is not None:
            bar(str(row["Model"]), row["ROC AUC"], 1)
    y += 22
    heading("Recorded dropout rates by cluster")
    for name, algorithm in report["clustering"]["algorithms"].items():
        for cluster in algorithm["clusters"]:
            if cluster["dropout_rate"] is not None:
                bar(f"{name} / cluster {cluster['cluster'] + 1}", cluster["dropout_rate"], 100, "%")
    y += 22
    heading("PCA explained variance")
    for index, variance in enumerate(report["pca"]["explained_variance_ratio"], 1):
        if variance is not None:
            bar(f"PC{index}", variance * 100, 100, "%")
    svg[0] = svg[0].replace('role="img"', f'height="{y + 12}" viewBox="0 0 840 {y + 12}" role="img"')
    svg.append("</svg>")
    return "\n".join(svg)
