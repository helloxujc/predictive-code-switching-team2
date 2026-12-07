export default function ProbBar({ p, threshold = 0.5 }) {
  return (
    <div className="probbar">
      <div className="probbar-empty" style={{ left: `${p * 100}%` }} />
      <div className="probbar-threshold" style={{ left: `${threshold * 100}%` }} />
    </div>
  );
}