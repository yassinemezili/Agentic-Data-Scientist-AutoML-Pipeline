import { api, artifact, MetricRow, reportUrl, Task, useFetch } from "../api";
import { Badge, Card, Err, Img, Loading, PageHead, f3, go } from "../ui";

const ms = (r: MetricRow, k: string) => { const c = r.cv[k]; return c?.mean == null ? "–" : `${c.mean.toFixed(3)} ± ${(c.std ?? 0).toFixed(3)}`; };
const t = (k: string) => (r: MetricRow) => f3(r.test[k]);
const COLS: Record<Task, [string, (r: MetricRow) => string][]> = {
  binary_classification: [["CV ROC-AUC", (r) => ms(r, "roc_auc")], ["Test ROC-AUC", t("roc_auc")], ["F1", t("f1")], ["Precision", t("precision")], ["Recall", t("recall")], ["Accuracy", t("accuracy")]],
  multiclass_classification: [["CV ROC-AUC (OvR)", (r) => ms(r, "roc_auc_ovr")], ["Test ROC-AUC (OvR)", t("roc_auc_ovr")], ["F1 (macro)", t("f1_macro")], ["Precision", t("precision")], ["Recall", t("recall")], ["Accuracy", t("accuracy")]],
  regression: [["CV RMSE", (r) => ms(r, "rmse")], ["Test RMSE", t("rmse")], ["MAE", t("mae")], ["R²", t("r2")]],
};

export default function Models({ id }: { id: string }) {
  const { data: r, err } = useFetch(() => api.results(id), [id]);
  if (err) return <Err msg={err} />;
  if (!r) return <Loading />;
  const m = r.models;
  if (!m) return <Err msg="No model results for this analysis (the run may have failed)." />;
  const sel = m.selection_metric, lower = sel === "rmse";
  const cand = m.models.filter((x) => x.key !== "baseline").sort((a, b) => ((a.cv[sel].mean ?? 0) - (b.cv[sel].mean ?? 0)) * (lower ? 1 : -1));
  const rows = [...cand, ...m.models.filter((x) => x.key === "baseline")];
  const best = rows.find((x) => x.name === m.best_model)!;
  const spec = COLS[m.task_type];
  const imgs: [string, string][] = [["roc_curve.png", "ROC curve"], ["confusion_matrix.png", "Confusion matrix"], ["model_comparison.png", "Model comparison"], ["feature_importance.png", "Feature importance"]];
  return (
    <div className="stack">
      <div className="spread"><PageHead title="Model comparison" sub={r.objective} />
        <div style={{ display: "flex", gap: 10 }}><a className="btn ghost" onClick={() => go(`/analysis/${id}/eda`)}>EDA results</a>
          <a className="btn" href={reportUrl(id, true)}>Download PDF report</a></div></div>
      <Card><div className="spread"><div><div className="muted sm">Best model</div><div className="h2 lg">{m.best_model}</div>
        <div className="muted sm" style={{ marginTop: 4 }}>CV {sel}: {ms(best, sel)} · {m.n_features ?? "–"} features · {m.n_train.toLocaleString()} train / {m.n_test.toLocaleString()} test rows</div></div>
        <Badge kind="ok">Selected by CV {sel}</Badge></div></Card>
      <Card><div className="h2 sm" style={{ marginBottom: 10 }}>Metrics</div>
        <div style={{ overflowX: "auto" }}><table className="tbl big"><thead><tr><th>Model</th>{spec.map(([h]) => <th key={h}>{h}</th>)}<th>Fit (s)</th></tr></thead>
          <tbody>{rows.map((x) => <tr key={x.key} className={x.name === m.best_model ? "best" : ""}>
            <td>{x.name}{x.key === "baseline" ? " (reference)" : ""}</td>{spec.map(([h, g]) => <td key={h}>{g(x)}</td>)}<td>{x.fit_seconds}</td></tr>)}</tbody></table></div>
        <div className="muted xs" style={{ marginTop: 10 }}>Ranked by cross-validated {sel} on the training split; test columns come from a held-out set that was not used for selection.</div></Card>
      <div className="imgs">{imgs.filter(([n]) => m.plots.includes(n)).map(([n, title]) =>
        <Card key={n}><div className="h2 sm" style={{ marginBottom: 10 }}>{title}</div><Img src={artifact(id, n)} alt={title} /></Card>)}</div>
      {r.limitations && r.limitations.length > 0 && <Card><div className="h2 sm" style={{ marginBottom: 10 }}>Limitations</div>
        {r.limitations.map((l, i) => <div key={i} className="sm" style={{ marginBottom: 6 }}>• {l}</div>)}</Card>}
    </div>
  );
}
