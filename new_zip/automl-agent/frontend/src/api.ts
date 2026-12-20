import { useEffect, useState } from "react";

export const BASE = "/api";
export type Task = "binary_classification" | "multiclass_classification" | "regression";
export const TASK_LABEL: Record<Task, string> = {
  binary_classification: "Binary classification",
  multiclass_classification: "Multiclass classification",
  regression: "Regression",
};

export interface UploadResp {
  dataset_id: string; filename: string; size_bytes: number; rows: number; cols: number;
  numeric_features: number; categorical_features: number; kinds: Record<string, "numeric" | "categorical">; numeric_columns: string[]; categorical_columns: string[];
  missing_total: number; duplicates: number; suggested_target: string;
  targets: { name: string; task_type: Task | null }[]; preview: Record<string, string>[];
}
export interface Step { step: number; label: string; state: "pending" | "running" | "done" | "error"; detail: string | null; duration_s: number | null }
export interface ModelState { name: string; state: "queued" | "running" | "done" | "error"; progress: number; detail: string | null }
export interface Status {
  job_id: string; status: "queued" | "running" | "succeeded" | "failed"; project_name: string; objective: string;
  target: string; task_type: Task; current_step: number | null; steps_done: number; steps: Step[]; models: ModelState[];
  retries: number; max_retries: number; error: string | null; has_report: boolean; created_at: string; updated_at: string;
}
export interface LogLine { ts: string; tag: string; message: string }
export interface MetricRow { key: string; name: string; cv: Record<string, { mean: number | null; std: number | null }>; test: Record<string, number | null>; fit_seconds: number }
export interface ModelsResult {
  task_type: Task; selection_metric: string; best_model: string; best_key: string; n_rows: number; n_train: number;
  n_test: number; cv_folds: number; threshold: number; n_features: number | null; models: MetricRow[];
  confusion_matrix: { labels: string[]; matrix: number[][] } | null; plots: string[];
  feature_importance: { feature: string; importance: number }[];
}
export interface Eda {
  stats: Record<string, number>; numeric_summary: Record<string, number | string | null>[];
  missing_by_column: { column: string; count: number; pct: number }[]; charts: Record<string, string>; imbalance: boolean;
}
export interface Results {
  task_type: Task; target: string; objective: string; eda: Eda | null; limitations?: string[];
  cleaning: { action: string; column: string | null; reason: string }[]; drop_columns?: string[]; models?: ModelsResult;
}
export interface Project { job_id: string; name: string; dataset: string; status: Status["status"]; status_label: string; updated_at: string; has_report: boolean }
export interface Stats {
  total_analyses: { value: number; month_delta: number }; datasets: { value: number; month_delta: number };
  models_trained: { value: number; month_delta: number }; reports_generated: { value: number; month_delta: number };
  activity: { day: string; date: string; count: number }[]; activity_total: number;
  latest: { ts: string; title: string; subtitle: string }[];
}
export interface ReportItem { job_id: string; name: string; status: string; size_bytes: number; created_at: string; url: string }
export interface DatasetItem { dataset_id: string; filename: string; size_bytes: number; rows: number | null; cols: number | null; created_at: string }

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch(BASE + path, init);
  if (!r.ok) {
    let d: unknown = r.statusText;
    try { d = (await r.json()).detail ?? d; } catch { /* keep statusText */ }
    throw new Error(typeof d === "string" ? d : JSON.stringify(d));
  }
  return r.json() as Promise<T>;
}

export const api = {
  upload: (f: File) => { const fd = new FormData(); fd.append("file", f); return req<UploadResp>("/upload", { method: "POST", body: fd }); },
  run: (b: { dataset_id: string; objective: string; target: string; task_type: string }) =>
    req<{ job_id: string }>("/run", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(b) }),
  status: (id: string) => req<Status>(`/status/${id}`),
  results: (id: string) => req<Results>(`/results/${id}`),
  models: (id: string) => req<ModelsResult>(`/results/${id}/models`),
  projects: () => req<Project[]>("/projects"),
  stats: () => req<Stats>("/stats"),
  reports: () => req<ReportItem[]>("/reports"),
  datasets: () => req<DatasetItem[]>("/datasets"),
};
export const artifact = (id: string, name: string) => `${BASE}/artifacts/${id}/${name}`;
export const reportUrl = (id: string, download = false) => `${BASE}/report/${id}${download ? "?download=true" : ""}`;

export function useFetch<T>(fn: () => Promise<T>, deps: unknown[], pollMs = 0) {
  const [data, setData] = useState<T | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    let live = true;
    setData(null); setErr(null);
    const load = () => fn().then((d) => live && setData(d)).catch((e: Error) => live && setErr(e.message));
    load();
    const t = pollMs ? window.setInterval(load, pollMs) : 0;
    return () => { live = false; if (t) clearInterval(t); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
  return { data, err };
}

export function useJob(id: string) {
  const [s, setS] = useState<Status | null>(null);
  const [logs, setLogs] = useState<LogLine[]>([]);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    let closed = false;
    setS(null); setLogs([]); setErr(null);
    const refresh = () => api.status(id).then((x) => !closed && setS(x)).catch((e: Error) => !closed && setErr(e.message));
    refresh();
    const es = new EventSource(`${BASE}/events/${id}`);
    const on = (name: string, f: (d: any) => void) =>
      es.addEventListener(name, (e) => { if (e instanceof MessageEvent) f(JSON.parse(e.data)); }); // 'error' also fires natively without data
    on("step", (d: Step) => setS((p) => p && { ...p, steps: p.steps.map((x) => (x.step === d.step ? d : x)) }));
    on("models", (d: { models: ModelState[] }) => setS((p) => p && { ...p, models: d.models }));
    on("model", (d: ModelState) => setS((p) => p && { ...p, models: p.models.some((m) => m.name === d.name) ? p.models.map((m) => (m.name === d.name ? d : m)) : [...p.models, d] }));
    on("log", (d: LogLine) => setLogs((l) => [...l, d]));
    on("retry", (d: { attempt: number }) => setS((p) => p && { ...p, retries: d.attempt }));
    on("done", () => { es.close(); refresh(); });
    return () => { closed = true; es.close(); };
  }, [id]);
  return { s, logs, err };
}
