import { useRef, useState } from "react";
import { api, TASK_LABEL, Task, UploadResp } from "../api";
import { Badge, Card, Err, fmtBytes, go, n0 } from "../ui";

export default function NewAnalysis() {
  const [up, setUp] = useState<UploadResp | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [over, setOver] = useState(false);
  const [objective, setObjective] = useState("");
  const [target, setTarget] = useState("");
  const [taskSel, setTaskSel] = useState<"auto" | Task>("auto");
  const input = useRef<HTMLInputElement>(null);

  async function upload(f: File | undefined) {
    if (!f) return;
    setBusy(true); setErr(null);
    try { const r = await api.upload(f); setUp(r); setTarget(r.suggested_target); setTaskSel("auto"); }
    catch (e) { setErr((e as Error).message); }
    finally { setBusy(false); if (input.current) input.current.value = ""; }
  }

  const detected = up?.targets.find((t) => t.name === target)?.task_type ?? null;
  const task = detected ? (taskSel === "auto" ? detected : taskSel) : null;
  const feats = up ? Object.keys(up.kinds).filter((c) => c !== target) : [];
  const nNum = feats.filter((c) => up!.kinds[c] === "numeric").length;
  const canStart = !!up && objective.trim().length >= 3 && !!task && !busy;

  async function start() {
    if (!up || !task) return;
    setBusy(true); setErr(null);
    try {
      const r = await api.run({ dataset_id: up.dataset_id, objective: objective.trim(), target, task_type: taskSel });
      go(`/analysis/${r.job_id}`);
    } catch (e) { setErr((e as Error).message); setBusy(false); }
  }

  const drop = (
    <div className={"drop" + (over ? " over" : "")} onClick={() => input.current?.click()}
      onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
      onDrop={(e) => { e.preventDefault(); setOver(false); upload(e.dataTransfer.files[0]); }}>
      <b>{busy ? "Uploading…" : "Drop your CSV here, or browse files"}</b>
      <span className="muted sm">CSV files up to 100 MB · Your data stays on this machine</span>
      <input ref={input} type="file" accept=".csv,text/csv" hidden onChange={(e) => upload(e.target.files?.[0])} />
    </div>
  );

  return (
    <div className="cols">
      <div className="stack" style={{ width: 748 }}>
        {err && <Err msg={err} />}
        <Card>
          <div className="spread" style={{ marginBottom: 12 }}><div className="h2 lg">1. Upload your dataset</div><Badge>CSV</Badge></div>
          {drop}
          {up && <div className="file" style={{ marginTop: 12 }}>
            <div style={{ flex: 1 }}><b>{up.filename}</b><span className="muted xs">{fmtBytes(up.size_bytes)} · Uploaded just now</span></div>
            <Badge kind="ok">✓  Ready</Badge><a className="sm" onClick={() => input.current?.click()}>Replace</a></div>}
        </Card>
        {up && <>
          <Card>
            <div className="spread" style={{ marginBottom: 10 }}><div className="h2 sm">Dataset preview</div>
              <span className="muted sm">First {up.preview.length} of {n0(up.rows)} rows</span></div>
            <div style={{ overflowX: "auto" }}><table className="tbl"><thead><tr>{Object.keys(up.preview[0] ?? {}).map((c) => <th key={c}>{c}</th>)}</tr></thead>
              <tbody>{up.preview.map((r, i) => <tr key={i}>{Object.entries(r).map(([c, v]) => <td key={c} className={c === target ? "pos" : ""}>{v}</td>)}</tr>)}</tbody></table></div>
          </Card>
          <Card>
            <div className="spread" style={{ marginBottom: 10 }}><div className="h2 lg">2. What would you like to predict?</div><Badge>AI-assisted</Badge></div>
            <textarea className="field" value={objective} onChange={(e) => setObjective(e.target.value)}
              placeholder="Describe your goal, e.g. Predict which customers are likely to churn and what drives it." />
            <div className="muted xs" style={{ margin: "8px 0 14px" }}>Try: “Predict sales” or “Find the strongest drivers of churn”</div>
            <div className="cols">
              <div className="grow"><label className="l">Target variable</label>
                <select className="field" value={target} onChange={(e) => { setTarget(e.target.value); setTaskSel("auto"); }}>
                  {up.targets.map((t) => <option key={t.name} value={t.name}>{t.name}</option>)}</select></div>
              <div className="grow"><label className="l">Task type</label>
                <select className="field" value={taskSel} onChange={(e) => setTaskSel(e.target.value as "auto" | Task)}>
                  <option value="auto">{detected ? `${TASK_LABEL[detected]} · Auto-detected` : "Not suitable as a target"}</option>
                  {(Object.keys(TASK_LABEL) as Task[]).map((t) => <option key={t} value={t}>{TASK_LABEL[t]}</option>)}</select></div>
            </div>
            {!task && <div className="err" style={{ marginTop: 12 }}>This column cannot be used as a target (too many distinct values or only one value). Pick another.</div>}
          </Card>
          <div><button className="btn" disabled={!canStart} onClick={start}>{busy ? "Starting…" : "Start analysis"}</button></div>
        </>}
      </div>
      <div className="grow stack">
        {up && <Card>
          <div className="spread" style={{ marginBottom: 12 }}><div className="h2">Dataset overview</div><Badge kind="ok">Validated</Badge></div>
          <div className="stack" style={{ gap: 12 }}>
            <div className="kv"><span className="muted">Rows</span><b>{n0(up.rows)}</b></div>
            <div className="kv"><span className="muted">Columns</span><b>{up.cols}</b></div>
            <div className="kv"><span className="muted">Numeric features</span><b>{nNum}</b></div>
            <div className="kv"><span className="muted">Categorical features</span><b>{feats.length - nNum}</b></div>
            <div className="kv"><span className="muted">Target variable</span><b style={{ color: "var(--primary)" }}>{target}</b></div>
            {up.missing_total > 0 && <div className="note"><b>{n0(up.missing_total)} missing values detected</b>Your agent will handle these during preprocessing.</div>}
            {up.duplicates > 0 && <div className="note"><b>{n0(up.duplicates)} duplicate rows detected</b>They will be removed before training.</div>}
          </div>
        </Card>}
        <Card><div className="h2 sm" style={{ marginBottom: 12 }}>Your agent takes it from here</div>
          {["Inspect & explore your dataset", "Clean data & engineer features", "Train & compare 5 models", "Explain results & generate a PDF"].map((t, i) =>
            <div key={t} style={{ marginBottom: 12 }}><span className="num">0{i + 1}</span><span className="muted sm">{t}</span></div>)}</Card>
        <div className="priv"><div className="h2" style={{ fontSize: 12, marginBottom: 8 }}>Private by design</div>
          <div className="muted sm">Your dataset stays on this machine. Generated code runs in an isolated container with no network access.</div></div>
      </div>
    </div>
  );
}
