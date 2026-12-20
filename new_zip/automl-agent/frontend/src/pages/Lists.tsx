import { api, useFetch } from "../api";
import { Card, Err, Loading, PageHead, StatusBadge, ago, fmtBytes, go, n0 } from "../ui";

export function Projects() {
  const { data, err } = useFetch(api.projects, [], 5000);
  if (err) return <Err msg={err} />;
  if (!data) return <Loading />;
  return (
    <div className="stack"><PageHead title="My projects" />
      <Card>{data.length === 0 ? <span className="muted">No analyses yet. <a onClick={() => go("/new")}>Start one</a>.</span> :
        <table className="tbl big"><thead><tr><th>Project</th><th>Dataset</th><th>Status</th><th>Updated</th><th /></tr></thead>
          <tbody>{data.map((p) => <tr key={p.job_id}><td><a onClick={() => go(`/analysis/${p.job_id}`)}>{p.name}</a></td><td>{p.dataset}</td>
            <td><StatusBadge status={p.status} /></td><td className="muted">{ago(p.updated_at)}</td>
            <td>{p.status === "succeeded" && <a onClick={() => go(`/analysis/${p.job_id}/models`)}>Results</a>}</td></tr>)}</tbody></table>}</Card></div>
  );
}

export function Datasets() {
  const { data, err } = useFetch(api.datasets, []);
  if (err) return <Err msg={err} />;
  if (!data) return <Loading />;
  return (
    <div className="stack"><PageHead title="Datasets" />
      <Card>{data.length === 0 ? <span className="muted">No datasets uploaded yet.</span> :
        <table className="tbl big"><thead><tr><th>File</th><th>Rows</th><th>Columns</th><th>Size</th><th>Uploaded</th></tr></thead>
          <tbody>{data.map((d) => <tr key={d.dataset_id}><td>{d.filename}</td><td>{n0(d.rows)}</td><td>{n0(d.cols)}</td>
            <td>{fmtBytes(d.size_bytes)}</td><td className="muted">{ago(d.created_at)}</td></tr>)}</tbody></table>}</Card></div>
  );
}
