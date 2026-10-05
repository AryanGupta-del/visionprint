import { useState } from "react";
import Compare from "./components/Compare.jsx";
import Search from "./components/Search.jsx";
import History from "./components/History.jsx";

const TABS = [
  { id: "compare", label: "Compare two images", el: <Compare /> },
  { id: "search", label: "Visual search", el: <Search /> },
  { id: "history", label: "History", el: <History /> },
];

export default function App() {
  const [tab, setTab] = useState("compare");
  return (
    <>
      <header className="hero">
        <div className="wrap">
          <h1>VisionPrint <span>AI</span></h1>
          <p>Rapid image matching using compact visual fingerprints — pHash · ORB · CNN · Agentic AI</p>
          <nav>
            {TABS.map((t) => (
              <button key={t.id} className={tab === t.id ? "active" : ""} onClick={() => setTab(t.id)}>
                {t.label}
              </button>
            ))}
          </nav>
        </div>
      </header>
      <main className="wrap">
        {/* key forces a fresh mount, so History reloads every time it is opened */}
        <div key={tab}>{TABS.find((t) => t.id === tab).el}</div>
      </main>
    </>
  );
}