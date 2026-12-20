import { api, useFetch } from "../api";
import { Card, Err, Loading, PageHead, StatusBadge, ago, go } from "../ui";

function Running({ id }: { id: string }) {
  const { data: s } = useFetch(() => api.status(id), [id], 2000);
  if (!s) return null;
  const cur = s.steps.find((x) => x.state === "running");
  return (
    <Card tint>
      <div className="spread"><div><div className="h2">{s.project_name}</div>
        <div className="muted sm">{cur ? `Step ${cur.step} of 8 · ${cur.label}` : "Queued"}</div></div>
        <a className="btn" onClick={() => go(`/analysis/${id}`)}>View live</a></div>
      <div className="prog" style={{ marginTop: 14 }}><i style={{ width: `${(s.steps_done / 8) * 100}%` }} /></div>
    </Card>
  );
}

export default function Dashboard() {
  const stats = useFetch(api.stats, [], 5000);
  const projects = useFetch(api.projects, [], 5000);
  const live = projects.data?.find((p) => p.status === "running" || p.status === "queued");
  const st = stats.data;
  const max = Math.max(1, ...(st?.activity.map((a) => a.count) ?? [1]));
  return (
    <div className="stack">
      <div className="spread"><PageHead title="Overview" sub="Your analyses, models and reports at a glance." />
        <a className="btn" onClick={() => go("/new")}>New analysis</a></div>
      {stats.err && <Err msg={stats.err} />}
      {live && <Running id={live.job_id} />}
      <div className="stats">
        {st ? ([["Total analyses", st.total_analyses], ["Datasets", st.datasets], ["Models trained", st.models_trained], ["Reports generated", st.reports_generated]] as const)
          .map(([t, v]) => <Card key={t}><div className="muted sm">{t}</div><div className="stat"><div className="v">{v.value}</div>
            <div className="d">+{v.month_delta} this month</div></div></Card>) : <Loading />}
      </div>
      <div className="cols">
        <div className="grow"><Card>
          <div className="h2" style={{ marginBottom: 12 }}>Recent projects</div>
          {projects.data && projects.data.length === 0 && <span className="muted">No analyses yet.</span>}
          {projects.data && projects.data.length > 0 && <table className="tbl big"><thead><tr><th>Project</th><th>Dataset</th><th>Status</th><th>Updated</th></tr></thead>
            <tbody>{projects.data.slice(0, 6).map((p) => <tr key={p.job_id}>
              <td><a onClick={() => go(`/analysis/${p.job_id}${p.status === "succeeded" ? "/models" : ""}`)}>{p.name}</a></td>
              <td>{p.dataset}</td><td><StatusBadge status={p.status} /></td><td className="muted">{ago(p.updated_at)}</td></tr>)}</tbody></table>}
        </Card></div>
        <div style={{ width: 360 }} className="stack">
          <Card><div className="spread"><div className="h2 sm">Analysis activity</div><span className="muted sm">Last 7 days · {st?.activity_total ?? 0} completed</span></div>
            <div className="bars" style={{ marginTop: 14 }}>{st?.activity.map((a) => <div key={a.date}><i style={{ height: `${(a.count / max) * 80}px` }} /><span>{a.day}</span></div>)}</div></Card>
          <Card><div className="h2 sm" style={{ marginBottom: 10 }}>Latest activity</div>
            {st && st.latest.length === 0 && <span className="muted">Nothing yet.</span>}
            {st?.latest.map((l, i) => <div key={i} style={{ marginBottom: 10 }}><div style={{ fontWeight: 600 }}>{l.title}</div>
              <div className="muted xs">{l.subtitle} · {ago(l.ts)}</div></div>)}</Card>
        </div>
      </div>
    </div>
  );
}
