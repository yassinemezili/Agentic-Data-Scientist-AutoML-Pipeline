import { useEffect, useRef } from "react";
import { reportUrl, useJob } from "../api";
import { Badge, Card, Err, Loading, StatusBadge, go } from "../ui";

const DEFAULT_SUB = ["Schema & data quality", "Distributions & correlations", "Missing values & encoding", "Features for modeling",
  "Train & compare models", "Cross-validation & metrics", "Rank by ROC-AUC", "Insights & final report"];

export default function Workspace({ id }: { id: string }) {
  const { s, logs, err } = useJob(id);
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => { box.current?.scrollTo({ top: box.current.scrollHeight }); }, [logs.length]);
  if (err && !s) return <Err msg={err} />;
  if (!s) return <Loading />;

  const doneCount = s.steps.filter((x) => x.state === "done").length;
  const status = s.status === "queued" && s.steps.some((x) => x.state !== "pending") ? "running" : s.status;
  const active = status === "queued" || status === "running";
  const reg = s.task_type === "regression";
  const done = s.models.filter((m) => m.state === "done").length;
  const sub = (i: number) => s.steps[i].detail ?? (i === 6 && reg ? "Rank by RMSE" : DEFAULT_SUB[i]);
  const right = (st: (typeof s.steps)[number]) =>
    st.state === "done" ? (st.duration_s != null ? `${String(Math.round(st.duration_s)).padStart(2, "0")}s` : "Done")
      : st.state === "running" ? "Running" : st.state === "error" ? "Failed" : "Queued";

  return (
    <div className="stack">
      <Card>
        <div className="spread">
          <div><div className="h2 lg">{s.project_name}</div><div className="muted sm" style={{ marginTop: 2 }}>{s.objective}</div></div>
          <StatusBadge status={status} />
        </div>
        <div className="spread" style={{ margin: "14px 0 6px" }}>
          <span className="muted sm">{doneCount} of 8 steps complete</span>
          {s.retries > 0 && <Badge kind="warn">Fix attempt {s.retries}/{s.max_retries}</Badge>}
        </div>
        <div className="prog"><i style={{ width: `${(doneCount / 8) * 100}%` }} /></div>
        {s.status === "failed" && s.error && <div className="note bad" style={{ marginTop: 14 }}><b>Analysis failed</b>{s.error}</div>}
        {!active && <div style={{ display: "flex", gap: 10, marginTop: 14, flexWrap: "wrap" }}>
          {s.status === "succeeded" && <>
            <a className="btn" onClick={() => go(`/analysis/${id}/models`)}>Model comparison</a>
            <a className="btn ghost" onClick={() => go(`/analysis/${id}/eda`)}>EDA results</a></>}
          {s.status === "failed" && <a className="btn ghost" onClick={() => go(`/analysis/${id}/eda`)}>EDA results</a>}
          {s.has_report && <a className="btn ghost" href={reportUrl(id, true)}>Download PDF report</a>}
        </div>}
      </Card>

      <div className="cols">
        <div style={{ width: 344, flexShrink: 0 }}><Card>
          <div className="spread" style={{ marginBottom: 6 }}><div className="h2">Agent workflow</div><span className="muted sm">8 steps</span></div>
          {s.steps.map((st, i) => (
            <div key={st.step} className={"step " + (st.state === "running" ? "run" : st.state === "pending" ? "pending" : "")}>
              <div className={"dot " + (st.state === "done" ? "done" : st.state === "running" ? "run" : st.state === "error" ? "error" : "")}>
                {st.state === "done" ? "✓" : st.state === "error" ? "!" : st.step}</div>
              <div style={{ flex: 1, minWidth: 0 }}><div className="t">{st.label}</div><div className="d">{sub(i)}</div></div>
              <span className="xs" style={{ color: st.state === "running" ? "var(--primary)" : st.state === "error" ? "var(--bad)" : "var(--muted)" }}>{right(st)}</span>
            </div>))}
        </Card></div>

        <div className="grow stack">
          <Card>
            <div className="spread" style={{ marginBottom: 12 }}><div className="h2">Model training</div>
              <Badge>{done} of {s.models.length} trained</Badge></div>
            <div className="muted sm" style={{ marginBottom: 12 }}>{reg ? "5-fold" : "Stratified 5-fold"} cross-validation · 80 / 20 train-test split</div>
            <div className="stack" style={{ gap: 12 }}>
              {s.models.length === 0 && <span className="muted sm">Models appear once the plan is ready.</span>}
              {s.models.map((m) => (
                <div className="mrow" key={m.name}>
                  <div className="n">{m.name}</div>
                  <div className="track"><div className={"fill " + (m.state === "done" ? "ok" : m.state === "error" ? "bad" : "")}
                    style={{ width: `${(m.state === "done" ? 1 : m.progress) * 100}%` }} /></div>
                  <div className="s" style={{ color: m.state === "done" ? "var(--bar-ok)" : m.state === "running" ? "var(--primary)" : "var(--muted)" }}>
                    {m.state === "done" ? "Completed" : m.state === "running" ? (m.detail ?? "Training") : m.state === "error" ? "Failed" : "Queued"}</div>
                </div>))}
            </div>
          </Card>
          <Card tint>
            <div className="spread" style={{ marginBottom: 14 }}><div className="h2">Live AI activity</div>
              <Badge kind={active ? "ok" : s.status === "failed" ? "bad" : "gray"}>{active ? "●  Live" : s.status === "failed" ? "Failed" : "Finished"}</Badge></div>
            <div className="logbox" ref={box}>
              {logs.length === 0 && <span className="muted sm">Waiting for the agent…</span>}
              {logs.map((l, i) => (
                <div className="log" key={i}><span className="time">{l.ts}</span>
                  <div><div className={"tag " + l.tag}>{l.tag}</div><div style={{ fontSize: 11 }}>{l.message}</div></div></div>))}
            </div>
            {active && <div style={{ color: "var(--primary)", fontSize: 10, fontWeight: 500, marginTop: 14 }}>●  Agent is working. New events appear automatically.</div>}
          </Card>
        </div>
      </div>
    </div>
  );
}
