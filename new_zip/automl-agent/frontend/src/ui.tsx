import { ReactNode, useState } from "react";
import type { Status } from "./api";

export const go = (p: string) => { window.location.hash = p; };
export const Card = ({ children, tint, style }: { children: ReactNode; tint?: boolean; style?: React.CSSProperties }) =>
  <div className={"card" + (tint ? " tint" : "")} style={style}>{children}</div>;
export const Badge = ({ kind = "", children }: { kind?: "ok" | "warn" | "bad" | "gray" | ""; children: ReactNode }) =>
  <span className={"badge " + kind}>{children}</span>;
export const PageHead = ({ title, sub }: { title: string; sub?: string }) =>
  <div><h1>{title}</h1>{sub && <div className="sub">{sub}</div>}</div>;
export const Err = ({ msg }: { msg: string }) => <div className="err">{msg}</div>;
export const Loading = () => <div className="muted">Loading…</div>;

export function fmtBytes(n: number) {
  if (n < 1024) return `${n} B`;
  if (n < 1048576) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1048576).toFixed(1)} MB`;
}
export function ago(iso: string) {
  const s = Math.max(0, (Date.now() - new Date(iso).getTime()) / 1000);
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  return `${Math.floor(s / 86400)} d ago`;
}
export const n0 = (x: number | null | undefined) => (x == null ? "–" : x.toLocaleString());
export const f3 = (x: number | null | undefined) => (x == null ? "–" : x.toFixed(3));

export function StatusBadge({ status }: { status: Status["status"] }) {
  const map = { queued: ["gray", "Queued"], running: ["", "Running"], succeeded: ["ok", "Completed"], failed: ["bad", "Failed"] } as const;
  const [k, t] = map[status];
  return <Badge kind={k as "ok" | "bad" | "gray" | ""}>{t}</Badge>;
}

export function Img({ src, alt }: { src: string; alt: string }) {
  const [bad, setBad] = useState(false);
  return bad ? null : <img src={src} alt={alt} onError={() => setBad(true)} />;
}
