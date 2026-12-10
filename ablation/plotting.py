"""Standalone scientific plots; no interactive windows or model execution."""
from pathlib import Path
import numpy as np


def pyplot():
    try:
        import matplotlib
    except ImportError as exc:
        raise RuntimeError("Install plotting dependencies: python -m pip install -r ablation/requirements.txt") from exc
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def finish(fig, path, plt):
    path = Path(path)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def curves(path, series, title):
    plt = pyplot()
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    for (label, y), color in zip(series, ("#222222", "#137c8b", "#bd4776")):
        ax.plot(np.linspace(-4, 4, len(y)), y, label=label, color=color, linewidth=1.8)
    ax.set(title=title, xlabel="Activation input z", ylabel="Activation output")
    ax.grid(alpha=.2)
    ax.legend(fontsize=8)
    finish(fig, path, plt)


def latency(path, rows):
    measured = [r for r in rows if r["measured"]]
    if not measured:
        return False
    plt = pyplot()
    fig, ax = plt.subplots(figsize=(8.5, max(3, .65*len(measured)+1.8)))
    y = np.arange(len(measured))
    largest = 0.
    for key, offset, color, label in (
            ("online_segment_seconds", -.18, "#137c8b", "Preparation excluded (segment sums)"),
            ("server_seconds", .18, "#9da9b5", "Preparation included")):
        center = np.array([r[key+"_median"] for r in measured])
        low = np.array([r[key+"_min"] for r in measured])
        high = np.array([r[key+"_max"] for r in measured])
        largest = max(largest, float(high.max()))
        ax.barh(y+offset, center, height=.32, xerr=np.stack((center-low, high-center)),
                color=color, label=label, capsize=2)
        for pos, value, maximum in zip(y+offset, center, high):
            ax.annotate(f"{value:.3f}", (maximum, pos), xytext=(5, 0), textcoords="offset points",
                        va="center", fontsize=8)
    ax.set_yticks(y, [r.get("display_arm", r["arm"]) for r in measured])
    ax.invert_yaxis()
    ax.set_xlim(0, max(largest*1.23, .01))
    ax.set_xlabel("Seconds; median with observed min–max")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=1, fontsize=8)
    ax.grid(axis="x", alpha=.2)
    ax.set_axisbelow(True)
    finish(fig, path, plt)
    return True
