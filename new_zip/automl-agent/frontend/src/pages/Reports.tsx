import { useState } from "react";
import { api, reportUrl, useFetch } from "../api";
import { Badge, Card, Err, Loading, PageHead, ago, fmtBytes } from "../ui";

export default function Reports() {
  const { data, err } = useFetch(api.reports, []);
  const [sel, setSel] = useState<string | null>(null);
  if (err) return <Err msg={err} />;
  if (!data) return <Loading />;
  const cur = sel ?? data[0]?.job_id;
  return (
    <div className="stack">
      <PageHead title="Reports" sub="Every analysis produces a PDF report." />
      {data.length === 0 ? <Card><span className="muted">No reports yet.</span></Card> :
        <div className="cols">
          <div style={{ width: 360 }} className="stack">
            {data.map((r) => <Card key={r.job_id} style={{ outline: r.job_id === cur ? "2px solid var(--primary)" : "none", cursor: "pointer" }}>
              <div onClick={() => setSel(r.job_id)}>
                <div className="spread"><div className="h2 sm">{r.name}</div>{r.status === "failed" && <Badge kind="bad">Failed run</Badge>}</div>
                <div className="muted xs" style={{ margin: "4px 0 10px" }}>{fmtBytes(r.size_bytes)} · {ago(r.created_at)}</div>
                <a className="sm" href={reportUrl(r.job_id, true)} onClick={(e) => e.stopPropagation()}>Download</a></div></Card>)}
          </div>
          <div className="grow"><Card>{cur && <iframe title="Report preview" src={reportUrl(cur)} />}</Card></div>
        </div>}
    </div>
  );
}
