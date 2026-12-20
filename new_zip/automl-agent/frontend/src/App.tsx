import { useEffect, useState } from "react";
import { api, useFetch } from "./api";
import { Card, Loading, PageHead, go } from "./ui";
import Dashboard from "./pages/Dashboard";
import NewAnalysis from "./pages/NewAnalysis";
import Workspace from "./pages/Workspace";
import Eda from "./pages/Eda";
import Models from "./pages/Models";
import Reports from "./pages/Reports";
import { Datasets, Projects } from "./pages/Lists";

const NAV: [string, string][] = [
  ["Overview", "/"], ["New Analysis", "/new"], ["My Projects", "/projects"], ["Datasets", "/datasets"],
  ["Model Comparison", "/models"], ["Reports", "/reports"], ["Settings", "/settings"],
];

function useRoute() {
  const [h, setH] = useState(window.location.hash.slice(1) || "/");
  useEffect(() => {
    const f = () => setH(window.location.hash.slice(1) || "/");
    window.addEventListener("hashchange", f);
    return () => window.removeEventListener("hashchange", f);
  }, []);
  return h;
}

function LatestModels() {
  const { data } = useFetch(api.projects, []);
  if (!data) return <Loading />;
  const p = data.find((x) => x.status === "succeeded");
  return p ? <Models id={p.job_id} /> :
    <><PageHead title="Model comparison" /><Card><span className="muted">No completed analysis yet. <a onClick={() => go("/new")}>Start one</a>.</span></Card></>;
}

function Settings() {
  return <><PageHead title="Settings" /><Card><span className="muted">
    Model, sandbox limits and upload size are configured in the backend <code>.env</code> file (see the README).</span></Card></>;
}

export default function App() {
  const route = useRoute();
  const a = route.match(/^\/analysis\/([0-9a-f]{12})(?:\/(eda|models))?$/);
  let page;
  if (a) page = a[2] === "eda" ? <Eda id={a[1]} /> : a[2] === "models" ? <Models id={a[1]} /> : <Workspace id={a[1]} />;
  else if (route === "/new") page = <NewAnalysis />;
  else if (route === "/projects") page = <Projects />;
  else if (route === "/datasets") page = <Datasets />;
  else if (route === "/models") page = <LatestModels />;
  else if (route === "/reports") page = <Reports />;
  else if (route === "/settings") page = <Settings />;
  else page = <Dashboard />;
  const active = (p: string) => (p === "/" ? route === "/" : route.startsWith(p) || (p === "/projects" && !!a));
  return (
    <div className="shell">
      <aside className="side">
        <div className="brand">AutoML Agent</div>
        <nav className="nav">
          {NAV.map(([t, p]) => <a key={p} className={active(p) ? "on" : ""} onClick={() => go(p)}>{t}</a>)}
        </nav>
      </aside>
      <main className="main">{page}</main>
    </div>
  );
}
