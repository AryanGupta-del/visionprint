export default function ScoreRing({ score, match }) {
  const r = 54, c = 2 * Math.PI * r;
  const pct = Math.max(0, Math.min(1, score));
  return (
    <svg className="ring" viewBox="0 0 140 140">
      <circle cx="70" cy="70" r={r} className="ring-bg" />
      <circle cx="70" cy="70" r={r} className={`ring-fg ${match ? "ok" : "bad"}`}
              strokeDasharray={c} strokeDashoffset={c * (1 - pct)} transform="rotate(-90 70 70)" />
      <text x="70" y="66" textAnchor="middle" className="ring-num">{(pct * 100).toFixed(0)}%</text>
      <text x="70" y="88" textAnchor="middle" className="ring-sub">similarity</text>
    </svg>
  );
}