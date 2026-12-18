from pathlib import Path
import json
import numpy as np
from scipy.stats import spearmanr, kendalltau


def analyze(path):
    out = []
    pairs = []
    for i in range(2):
        with np.load(path / f"emittance-objective-replay-{i}.npz") as data:
            a, b = data["joint"].ravel(), data["independent"].ravel()
            assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
            pairs.append((a, b))
            out.append(
                dict(
                    n=len(a),
                    spearman=float(spearmanr(a, b).statistic),
                    kendall=float(kendalltau(a, b).statistic),
                    top5=len(set(np.argsort(a)[:5]) & set(np.argsort(b)[:5])),
                    joint_winner=int(a.argmin()),
                    independent_winner=int(b.argmin()),
                )
            )
    a, b = pairs[0]
    c, d = pairs[1]
    promotion = int(a.argmin())
    order = np.arange(len(a))
    order[[0, promotion]] = order[[promotion, 0]]
    j = c <= a[order]
    k = d <= b[order]
    return dict(
        rankings=out,
        paired_comparison=dict(
            joint=int(j.sum()),
            independent=int(k.sum()),
            disagree=int((j != k).sum()),
            n=len(j),
            promotion_slot=promotion,
        ),
    )


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = Path(__file__).resolve().parent
    result = analyze(root / "evidence")
    (root / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    fig, ax = plt.subplots(figsize=(6, 2.5))
    ax.barh(
        ["Initial population", "First trial population"],
        [r["spearman"] for r in result["rankings"]],
    )
    ax.set(xlim=(-1, 1), xlabel="Spearman rank correlation")
    ax.axvline(0, color="gray")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(root / "ranking.png", dpi=150)
    plt.close(fig)
    print(json.dumps(result, indent=2))
