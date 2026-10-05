import { useEffect, useState } from "react";
import { getHistory } from "../api.js";

export default function History() {
  const [rows, setRows] = useState([]);
  const [err, setErr] = useState("");
  useEffect(() => { getHistory().then(setRows).catch((e) => setErr(e.message)); }, []);

  return (
    <section className="card">
      <h3>Comparison history <small className="muted">(saved in PostgreSQL)</small></h3>
      {err && <div className="alert">{err}</div>}
      {rows.length === 0 && !err ? <p className="muted">No comparisons yet. Run one from the Compare tab.</p> : (
        <table>
          <thead><tr><th>#</th><th>Images</th><th>Mode</th><th>Methods used</th><th>Score</th><th>Verdict</th><th>When</th></tr></thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.id}>
                <td>{r.id}</td>
                <td>{r.image1Name} ↔ {r.image2Name}</td>
                <td>{r.methodRequested}</td>
                <td>{r.methodsUsed}</td>
                <td>{r.score.toFixed(3)}</td>
                <td><span className={`badge ${r.verdict === "MATCH" ? "ok" : "bad"}`}>{r.verdict}</span></td>
                <td className="muted">{new Date(r.createdAt).toLocaleString()}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}