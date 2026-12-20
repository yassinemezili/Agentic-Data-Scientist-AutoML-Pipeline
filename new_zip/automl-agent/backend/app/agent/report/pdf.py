from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (CondPageBreak, Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

from ..catalog import LOWER_BETTER

INDIGO, SLATE, LIGHT = colors.HexColor("#4f46e5"), colors.HexColor("#334155"), colors.HexColor("#eef2ff")
FONT, BOLD = "Helvetica", "Helvetica-Bold"
try:  # matplotlib ships DejaVu Sans: wider unicode coverage than the built-in fonts
    _d = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    pdfmetrics.registerFont(TTFont("DejaVu", str(_d / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(_d / "DejaVuSans-Bold.ttf")))
    FONT, BOLD = "DejaVu", "DejaVu-Bold"
except Exception:  # noqa: BLE001
    pass

_ss = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=_ss["BodyText"], fontName=FONT, fontSize=9.5, leading=13)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=8, leading=10)
H1 = ParagraphStyle("h1", parent=BODY, fontName=BOLD, fontSize=14, leading=18, textColor=INDIGO, spaceBefore=14, spaceAfter=6)
H2 = ParagraphStyle("h2", parent=BODY, fontName=BOLD, fontSize=11, leading=14, textColor=SLATE, spaceBefore=8, spaceAfter=4)
TITLE = ParagraphStyle("title", parent=BODY, fontName=BOLD, fontSize=22, leading=26, textColor=INDIGO)
HDR = ParagraphStyle("hdr", parent=SMALL, fontName=BOLD, fontSize=7.5, leading=9, textColor=colors.white)
MONO = ParagraphStyle("mono", parent=BODY, fontName="Courier", fontSize=7.5, leading=9, backColor=colors.HexColor("#f1f5f9"))
W = A4[0] - 4 * cm


def p(text, style=BODY):
    return Paragraph(escape(str(text)), style)


def pb(text, style=BODY):
    return Paragraph(f"<b>{escape(str(text))}</b>", style)


def f(x, d=3):
    return "–" if x is None else (f"{x:,.{d}f}" if isinstance(x, (int, float)) else str(x))


def ms(cv):
    return "–" if not cv or cv.get("mean") is None else f"{cv['mean']:.3f} ± {cv['std'] or 0:.3f}"


def img(path: Path, max_w=W, max_h=8 * cm):
    if not path.is_file():
        return None
    w, h = ImageReader(str(path)).getSize()
    s = min(max_w / w, max_h / h)
    return Image(str(path), width=w * s, height=h * s)


def table(rows, widths=None, header=True, highlight=None, font=8.5):
    t = Table(rows, colWidths=widths, repeatRows=1 if header else 0)
    st = [("FONTNAME", (0, 0), (-1, -1), FONT), ("FONTSIZE", (0, 0), (-1, -1), font),
          ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#cbd5e1")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        st += [("BACKGROUND", (0, 0), (-1, 0), INDIGO), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
               ("FONTNAME", (0, 0), (-1, 0), BOLD)]
    if highlight is not None:
        st += [("BACKGROUND", (0, highlight), (-1, highlight), LIGHT), ("FONTNAME", (0, highlight), (-1, highlight), BOLD)]
    t.setStyle(TableStyle(st))
    return t


def kv(rows):
    t = table([[pb(k, SMALL), p(v, SMALL)] for k, v in rows], [5 * cm, W - 5 * cm], header=False)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (0, -1), LIGHT)]))
    return t


def _cols(task):
    if task == "regression":
        return "rmse", [("CV RMSE", lambda r: ms(r["cv"].get("rmse"))), ("Test RMSE", lambda r: f(r["test"].get("rmse"))),
                        ("Test MAE", lambda r: f(r["test"].get("mae"))), ("Test R²", lambda r: f(r["test"].get("r2")))]
    if task == "binary_classification":
        return "roc_auc", [("CV ROC-AUC", lambda r: ms(r["cv"].get("roc_auc"))), ("Test ROC-AUC", lambda r: f(r["test"].get("roc_auc"))),
                           ("Test F1", lambda r: f(r["test"].get("f1"))), ("Precision", lambda r: f(r["test"].get("precision"))),
                           ("Recall", lambda r: f(r["test"].get("recall"))), ("Accuracy", lambda r: f(r["test"].get("accuracy")))]
    return "roc_auc_ovr", [("CV ROC-AUC (OvR)", lambda r: ms(r["cv"].get("roc_auc_ovr"))),
                           ("Test ROC-AUC (OvR)", lambda r: f(r["test"].get("roc_auc_ovr"))),
                           ("Test F1 (macro)", lambda r: f(r["test"].get("f1_macro"))), ("Precision", lambda r: f(r["test"].get("precision"))),
                           ("Recall", lambda r: f(r["test"].get("recall"))), ("Accuracy", lambda r: f(r["test"].get("accuracy")))]


def build_report(ctx, state: dict) -> Path:
    prof, eda, plan = state.get("profile") or {}, state.get("eda") or {}, state.get("plan") or {}
    m, failed, task = state.get("metrics"), state.get("failed"), ctx.task_type
    path = ctx.dir / "report.pdf"
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm,
                            bottomMargin=1.8 * cm, title=f"AutoML report - {ctx.objective[:60]}")
    S = []

    S += [p("AutoML Analysis Report", TITLE), Spacer(1, 6),
          kv([("Objective", ctx.objective), ("Target column", ctx.target), ("Task type", task.replace("_", " ")),
              ("Generated", datetime.now().strftime("%Y-%m-%d %H:%M")),
              ("Status", "FAILED: code could not be fixed automatically" if failed else "Completed")])]
    if failed:
        S += [Spacer(1, 6), p("The training script kept failing after the maximum number of automatic fix attempts. "
                              "Dataset and cleaning sections are below; model results are not available.", BODY)]

    st = eda.get("stats", {})
    S += [p("1. Dataset summary", H1)]
    rows = [("Rows", f(st.get("rows"), 0)), ("Columns", f(st.get("columns"), 0)),
            ("Missing values", f"{f(st.get('missing_values'), 0)} ({st.get('missing_pct', 0)}% of cells)"),
            ("Duplicate rows", f(st.get("duplicate_rows"), 0))]
    if "target_rate" in st:
        rows.append(("Positive class rate", f"{st['target_rate']}% (class '{prof['target'].get('positive_class')}')"))
    if "target_mean" in st:
        rows.append(("Target mean", f(st["target_mean"])))
    bal = (prof.get("target") or {}).get("class_balance")
    if bal:
        rows.append(("Class balance", ", ".join(f"{k}: {v * 100:.1f}%" for k, v in bal.items())))
    S.append(kv(rows))
    cols = prof.get("columns_info", [])
    if cols:
        drops = set(plan.get("drop_columns", []))
        data = [["Column", "Kind", "Unique", "Missing %", "Role"]]
        for c in cols[:30]:
            role = "target" if c["name"] == ctx.target else ("dropped" if c["name"] in drops else "feature")
            data.append([p(c["name"], SMALL), c["kind"], c["unique"], f(c["missing_pct"], 2), role])
        S += [Spacer(1, 6), p("Columns", H2), table(data, [6 * cm, 2.5 * cm, 2.2 * cm, 2.5 * cm, W - 13.2 * cm])]
        if len(cols) > 30:
            S.append(p(f"Showing 30 of {prof['columns']} columns.", SMALL))

    lead = [p("2. Exploratory data analysis", H1)]
    charts = eda.get("charts", {})
    for key, title in [("target_distribution", "Target distribution"), ("feature_distributions", "Numeric feature distributions"),
                       ("missing_values", "Missing values by column"), ("correlation", "Correlation (numeric features + target)")]:
        im = img(ctx.eda_dir / charts[key]) if key in charts else None
        if im:
            S.append(KeepTogether(lead + [p(title, H2), im, Spacer(1, 6)]))
            lead = []
    S += lead  # only if no chart was available
    summ = eda.get("numeric_summary", [])
    if summ:
        data = [["Feature", "Mean", "Std", "Min", "Median", "Max"]] + [
            [p(r["feature"], SMALL), f(r["mean"]), f(r["std"]), f(r["min"]), f(r["median"]), f(r["max"])] for r in summ]
        S += [p("Numeric summary", H2), table(data, [4.5 * cm] + [(W - 4.5 * cm) / 5] * 5)]

    S += [p("3. Cleaning decisions", H1)]
    steps = plan.get("cleaning_steps", [])
    if steps:
        data = [["Action", "Column", "Reason"]] + [
            [p(s["action"], SMALL), p(s.get("column") or "all applicable", SMALL), p(s.get("reason", ""), SMALL)] for s in steps]
        S.append(table(data, [4 * cm, 4.5 * cm, W - 8.5 * cm]))
    if plan.get("drop_columns"):
        S.append(p("Dropped columns: " + ", ".join(plan["drop_columns"]), BODY))
    S += [Spacer(1, 4), p("Preprocessing is refit on training data only in every cross-validation fold and for the final model; "
                          "the generated code was instructed to keep all data-dependent steps (imputation, scaling, encoding) "
                          "inside that pipeline to avoid leakage.", SMALL)]

    if failed:
        S += [p("4. Failure details", H1),
              p(f"Fix attempts used: {state.get('retries', 0)}", BODY), Spacer(1, 4),
              p("Last error (tail):", H2), Paragraph(escape((state.get("run", {}).get("error") or "")[-1800:]).replace("\n", "<br/>"), MONO)]
    elif m:
        sel, cols_spec = _cols(task)
        sel = m.get("selection_metric", sel)
        S += [CondPageBreak(9 * cm), p("4. Model comparison", H1),
              p(f"Models are ranked by cross-validated {sel} (mean ± std over {m['cv_folds']} folds on the training split). "
                f"Test metrics come from a held-out set of {m['n_test']} rows that was not used for selection.", BODY), Spacer(1, 6)]
        cand = sorted([r for r in m["models"] if r["key"] != "baseline"], key=lambda r: r["cv"][sel]["mean"],
                      reverse=sel not in LOWER_BETTER)
        ordered = cand + [r for r in m["models"] if r["key"] == "baseline"]
        data = [[Paragraph(h, HDR) for h in ["#", "Model"] + [h for h, _ in cols_spec] + ["Fit (s)"]]]
        hi = None
        for i, r in enumerate(ordered):
            if r["name"] == m["best_model"]:
                hi = i + 1
            label = r["name"] + (" (reference)" if r["key"] == "baseline" else "")
            data.append([str(i + 1) if r["key"] != "baseline" else "–", p(label, SMALL)] + [g(r) for _, g in cols_spec] + [f(r["fit_seconds"], 1)])
        rest = (W - 0.7 * cm - 3.3 * cm - 1.2 * cm - 2.7 * cm) / (len(cols_spec) - 1)
        S.append(table(data, [0.7 * cm, 3.3 * cm, 2.7 * cm] + [rest] * (len(cols_spec) - 1) + [1.2 * cm],
                       highlight=hi, font=7.5))
        im = img(ctx.output_dir / "model_comparison.png", max_h=7 * cm)
        if im:
            S += [Spacer(1, 8), im]

        best = next(r for r in m["models"] if r["name"] == m["best_model"])
        S += [PageBreak(), p("5. Best model", H1), p(m["best_model"], H2)]
        rows = [("Selection metric (CV)", f"{sel} = {ms(best['cv'].get(sel))}")]
        rows += [(f"Test {k}", f(v)) for k, v in best["test"].items()]
        rows += [("Training / test rows", f"{m['n_train']:,} / {m['n_test']:,}"),
                 ("Features after preprocessing", f(m.get("n_features"), 0))]
        if task == "binary_classification":
            rows.append(("Decision threshold", f(m.get("threshold"), 2)))
        S.append(kv(rows))
        pics = [img(ctx.output_dir / n, max_w=W / 2 - 6, max_h=7 * cm) for n in ("roc_curve.png", "confusion_matrix.png")]
        pics = [x for x in pics if x]
        if pics:
            S += [Spacer(1, 8), Table([pics], colWidths=[W / len(pics)] * len(pics))]
        fi = img(ctx.output_dir / "feature_importance.png", max_h=7 * cm)
        if fi:
            S += [Spacer(1, 8), p("Most influential features", H2), fi]

    head = p(f"{'5' if failed else '6'}. Limitations", H1)
    lims = ["Model results are not available because the run failed."] if failed else state.get("limitations", [])
    S.append(KeepTogether([head, p("• " + lims[0], BODY)]) if lims else head)
    for l in lims[1:]:
        S.append(p("• " + l, BODY))

    def footer(c, d):
        c.saveState()
        c.setFont(FONT, 7.5)
        c.setFillColor(colors.HexColor("#64748b"))
        c.drawString(2 * cm, 1.1 * cm, "Agentic Data Scientist & AutoML Pipeline")
        c.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"Page {d.page}")
        c.restoreState()

    doc.build(S, onFirstPage=footer, onLaterPages=footer)
    return path
