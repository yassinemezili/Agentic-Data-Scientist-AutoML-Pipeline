import { api, artifact, useFetch } from "../api";
import { Card, Err, Img, Loading, PageHead, go, n0 } from "../ui";

const CHARTS: [string, string][] = [["target_distribution", "Target distribution"], ["feature_distributions", "Feature distributions"],
  ["missing_values", "Missing values"], ["correlation", "Correlation heatmap"]];

export default function Eda({ id }: { id: string }) {
  const { data: r, err } = useFetch(() => api.results(id), [id]);
  if (err) return <Err msg={err} />;
  if (!r) return <Loading />;
  const e = r.eda;
  if (!e) return <Err msg="No EDA available for this analysis." />;
  const s = e.stats;
  const cards: [string, string][] = [["Total rows", n0(s.rows)], ["Columns", n0(s.columns)], ["Missing values", n0(s.missing_values)],
    ["Duplicate rows", n0(s.duplicate_rows)]];
  if (s.target_rate != null) cards.push([`${r.target} rate`, `${s.target_rate}%`]);
  if (s.target_mean != null) cards.push([`${r.target} mean`, s.target_mean.toFixed(2)]);
  const cols = ["feature", "mean", "std", "min", "median", "max"];
  return (
    <div className="stack">
      <div className="spread"><PageHead title="EDA results" sub={r.objective} />
        <a className="btn ghost" onClick={() => go(`/analysis/${id}`)}>Back to analysis</a></div>
      <div className="stats">{cards.map(([t, v]) => <Card key={t}><div className="muted sm">{t}</div><div className="stat"><div className="v">{v}</div></div></Card>)}</div>
      {e.imbalance && <div className="note"><b>Class imbalance detected</b>Accuracy can be misleading; compare ROC-AUC and F1.</div>}
      <div className="imgs">{CHARTS.filter(([k]) => e.charts[k]).map(([k, t]) =>
        <Card key={k}><div className="h2 sm" style={{ marginBottom: 10 }}>{t}</div><Img src={artifact(id, e.charts[k])} alt={t} /></Card>)}</div>
      {e.numeric_summary.length > 0 && <Card><div className="h2 sm" style={{ marginBottom: 10 }}>Numerical feature summary</div>
        <table className="tbl big"><thead><tr>{cols.map((c) => <th key={c}>{c}</th>)}</tr></thead>
          <tbody>{e.numeric_summary.map((row, i) => <tr key={i}>{cols.map((c) => <td key={c}>{row[c] == null ? "–" : String(row[c])}</td>)}</tr>)}</tbody></table></Card>}
    </div>
  );
}
