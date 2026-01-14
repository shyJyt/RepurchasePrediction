from __future__ import annotations

import argparse
from pathlib import Path

from graphviz import Digraph


def build_stacking_diagram(
    outpath: Path,
    fmt: str = "png",
    title: str = "StackingClassifier Architecture (Binary Classification)",
    dot_only: bool = False,
) -> Path:
    g = Digraph(
        name="stacking",
        format=fmt,
        graph_attr={
            "rankdir": "LR",
            "splines": "spline",
            "nodesep": "0.35",
            "ranksep": "0.55",
            "pad": "0.25",
            "fontname": "Helvetica",
            "fontsize": "18",
            "labelloc": "t",
            "label": title,
            "bgcolor": "white",
        },
        node_attr={
            "shape": "box",
            "style": "rounded,filled",
            "fillcolor": "#F7F9FC",
            "color": "#2D3A4A",
            "penwidth": "1.2",
            "fontname": "Helvetica",
            "fontsize": "11",
        },
        edge_attr={
            "color": "#2D3A4A",
            "penwidth": "1.1",
            "arrowsize": "0.8",
            "fontname": "Helvetica",
            "fontsize": "10",
        },
    )

    # ---- Nodes ----
    g.node(
        "X",
        "Input features X\n(n_samples × n_features)",
        fillcolor="#E8F1FF",
        color="#1F4B99",
    )

    with g.subgraph(name="cluster_base") as c:
        c.attr(
            label="Level-0 (Base Estimators)",
            fontsize="12",
            fontname="Helvetica",
            style="rounded",
            color="#B7C3D0",
            penwidth="1.2",
        )
        c.node(
            "rf",
            "RandomForestClassifier\npredict_proba → P(y=1|x)",
            fillcolor="#F3FBF6",
            color="#2C7A4B",
        )
        c.node(
            "xgb",
            "XGBoost (XGBClassifier)\npredict_proba → P(y=1|x)",
            fillcolor="#F3FBF6",
            color="#2C7A4B",
        )
        c.node(
            "lgb",
            "LightGBM (LGBMClassifier)\npredict_proba → P(y=1|x)",
            fillcolor="#F3FBF6",
            color="#2C7A4B",
        )

    g.node(
        "meta",
        "Meta-features Z\n(out-of-fold probabilities)\n(n_samples × n_base_models)",
        fillcolor="#FFF7E6",
        color="#A45A00",
    )

    g.node(
        "lr",
        "Final estimator (Level-1)\nLogisticRegression\nfit(Z, y)",
        fillcolor="#FFF0F0",
        color="#9B2C2C",
    )

    g.node(
        "yhat",
        "Final output\nP(y=1|x)",
        fillcolor="#E8F1FF",
        color="#1F4B99",
    )

    # ---- Edges ----
    g.edge("X", "rf", label="train & predict_proba")
    g.edge("X", "xgb", label="train & predict_proba")
    g.edge("X", "lgb", label="train & predict_proba")

    g.edge("rf", "meta", label="OOF prob (CV)")
    g.edge("xgb", "meta", label="OOF prob (CV)")
    g.edge("lgb", "meta", label="OOF prob (CV)")

    g.edge("meta", "lr", label="fit / predict_proba")
    g.edge("lr", "yhat", label="probability")

    # ---- Footnote (rigor) ----
    g.node(
        "note",
        "Training detail:\n"
        "Z is built via internal cross-validation (out-of-fold predictions).\n"
        "Inference detail:\n"
        "Base estimators are fit on full training data; their probabilities form Z for the meta model.",
        shape="note",
        style="filled",
        fillcolor="#F7F7F7",
        color="#8A8A8A",
        fontsize="10",
        fontname="Helvetica",
    )
    g.edge("meta", "note", style="dashed", arrowhead="none", color="#8A8A8A")

    outpath_no_suffix = outpath.with_suffix("")  # graphviz adds suffix

    if dot_only:
        dot_path = outpath_no_suffix.with_suffix(".dot")
        dot_path.write_text(g.source, encoding="utf-8")
        return dot_path

    rendered = g.render(str(outpath_no_suffix), cleanup=True)
    return Path(rendered)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="stacking_architecture.png", help="Output file path (png/svg/pdf).")
    ap.add_argument("--format", type=str, default="", help="Override format: png|svg|pdf (optional).")
    ap.add_argument("--dot-only", action="store_true", help="Only write .dot source (no Graphviz 'dot' needed).")
    args = ap.parse_args()

    out = Path(args.out)
    fmt = (args.format.strip().lower() or out.suffix.lstrip(".").lower() or "png")
    saved = build_stacking_diagram(out, fmt=fmt, dot_only=args.dot_only)
    print(f"[OK] saved: {saved}")


if __name__ == "__main__":
    main()