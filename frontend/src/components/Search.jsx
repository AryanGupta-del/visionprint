import { useEffect, useState } from "react";
import Dropzone from "./Dropzone.jsx";
import { addToLibrary, clearLibrary, getLibrary, searchLibrary, thumbUrl } from "../api.js";

const fmt = (n) => (n > 1048576 ? `${(n / 1048576).toFixed(2)} MB` : `${(n / 1024).toFixed(1)} KB`);

export default function Search() {
  const [lib, setLib] = useState({ count: 0, original_total_bytes: 0, fingerprint_total_bytes: 0 });
  const [files, setFiles] = useState(null);
  const [query, setQuery] = useState(null);
  const [out, setOut] = useState(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");

  const refresh = () => getLibrary().then(setLib).catch((e) => setErr(e.message));
  useEffect(() => { refresh(); }, []);

  const add = async () => {
    if (!files) return setErr("Choose images to add first.");
    setErr(""); setBusy(true);
    try { await addToLibrary(files); setFiles(null); await refresh(); }
    catch (e) { setErr(e.message); } finally { setBusy(false); }
  };

  const search = async () => {
    if (!query) return setErr("Choose a query image.");
    setErr(""); setBusy(true);
    try { setOut(await searchLibrary(query)); } catch (e) { setErr(e.message); } finally { setBusy(false); }
  };

  const clear = async () => { await clearLibrary(); setOut(null); refresh(); };
  const saved = lib.original_total_bytes
    ? (100 * (1 - lib.fingerprint_total_bytes / lib.original_total_bytes)).toFixed(1) : 0;

  return (
    <section>
      <div className="stats">
        <div className="stat"><b>{lib.count}</b><span>images indexed</span></div>
        <div className="stat"><b>{fmt(lib.original_total_bytes)}</b><span>if stored as full images</span></div>
        <div className="stat"><b>{fmt(lib.fingerprint_total_bytes)}</b><span>stored as fingerprints</span></div>
        <div className="stat good"><b>{saved}%</b><span>storage saved</span></div>
      </div>

      {err && <div className="alert">{err}</div>}

      <div className="grid2">
        <div className="card">
          <h3>1 · Build the library</h3>
          <Dropzone label="Add many images" file={files} onFile={setFiles} multiple />
          <div className="toolbar">
            <button className="btn" onClick={add} disabled={busy}>Add to library</button>
            <button className="btn danger" onClick={clear}>Clear</button>
          </div>
        </div>
        <div className="card">
          <h3>2 · Search with an image</h3>
          <Dropzone label="Query image" file={query} onFile={setQuery} />
          <div className="toolbar">
            <button className="btn" onClick={search} disabled={busy}>Find similar</button>
          </div>
        </div>
      </div>

      {out && (
        <div className="card">
          <h3>Top matches</h3>
          {out.results.length === 0 ? <p className="muted">Library is empty.</p> : (
            <>
              <div className="chips">
                <span className="chip">Scanned {out.total_images} fingerprints in {out.stage1_ms} ms</span>
                <span className="chip">Re-ranked {out.candidates_reranked} with ORB in {out.stage2_ms} ms</span>
              </div>
              <div className="results">
                {out.results.map((r, i) => (
                  <div key={r.id} className="match">
                    {i === 0 && <span className="best">BEST</span>}
                    <img src={thumbUrl(r.id)} alt={r.name} />
                    <div className="bar"><span style={{ width: `${r.score * 100}%` }} /></div>
                    <b>{(r.score * 100).toFixed(0)}%</b>
                    <small>{r.name}</small>
                    <small className="muted">pHash {r.phash_similarity} · ORB {r.orb_score}</small>
                  </div>
                ))}
              </div>
            </>
          )}
        </div>
      )}
    </section>
  );
}   