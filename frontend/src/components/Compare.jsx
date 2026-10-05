import { useState } from "react";
import Dropzone from "./Dropzone.jsx";
import ScoreRing from "./ScoreRing.jsx";
import { compareImages } from "../api.js";

const METHODS = [
  { id: "agent", label: "🤖 Agent (auto)" },
  { id: "phash", label: "pHash" },
  { id: "orb", label: "ORB" },
  { id: "cnn", label: "CNN" },
];

export default function Compare() {
  const [a, setA] = useState(null);
  const [b, setB] = useState(null);
  const [method, setMethod] = useState("agent");
  const [loading, setLoading] = useState(false);
  const [res, setRes] = useState(null);
  const [err, setErr] = useState("");

  const run = async () => {
    if (!a || !b) return setErr("Please choose both images.");
    setErr(""); setLoading(true); setRes(null);
    try { setRes(await compareImages(a, b, method)); }
    catch (e) { setErr(e.message); }
    finally { setLoading(false); }
  };

  const rows = res ? (res.results || [res]) : [];
  const maxMs = Math.max(...rows.map((r) => r.time_ms), 1);
  const score = res ? (res.final_score ?? res.score) : 0;

  return (
    <section>
      <div className="grid2">
        <Dropzone label="Image 1" file={a} onFile={setA} />
        <Dropzone label="Image 2" file={b} onFile={setB} />
      </div>

      <div className="toolbar">
        <div className="pills">
          {METHODS.map((m) => (
            <button key={m.id} className={`pill ${method === m.id ? "active" : ""}`}
                    onClick={() => setMethod(m.id)}>{m.label}</button>
          ))}
        </div>
        <button className="btn" onClick={run} disabled={loading}>
          {loading ? "Comparing…" : "Compare images"}
        </button>
      </div>

      {err && <div className="alert">{err}</div>}

      {res && (
        <div className="card result">
          <div className="result-top">
            <ScoreRing score={score} match={res.verdict === "MATCH"} />
            <div>
              <span className={`badge ${res.verdict === "MATCH" ? "ok" : "bad"}`}>{res.verdict}</span>
              <h3>{res.verdict === "MATCH" ? "These images look the same" : "These images are different"}</h3>
              {res.threshold && <p className="muted">Decision threshold: {res.threshold}</p>}
              {res.explanation && <p>{res.explanation}</p>}
            </div>
          </div>

          {res.reasons && (
            <>
              <h4>Why the agent chose these methods</h4>
              <ul className="reasons">{res.reasons.map((r, i) => <li key={i}>{r}</li>)}</ul>
            </>
          )}

          <h4>Method breakdown</h4>
          <table>
            <thead><tr><th>Method</th><th>Score</th><th>Details</th><th>Fingerprint</th><th>Time</th></tr></thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.method}>
                  <td><strong>{r.method.toUpperCase()}</strong></td>
                  <td>{r.score.toFixed(3)}</td>
                  <td className="muted">{r.detail}</td>
                  <td>{r.fingerprint_bytes} B</td>
                  <td>
                    <div className="bar"><span style={{ width: `${(r.time_ms / maxMs) * 100}%` }} /></div>
                    {r.time_ms.toFixed(1)} ms
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}