import { useEffect, useState } from "react";
import { compare } from "../api";
import "./Compare.css";
import { THRESHOLDS } from "../config";

const MODELS = [
  { key: "baseline", label: "Token lookup" },
  { key: "xlmr", label: "XLM-R" },
  { key: "mbert", label: "mBERT" },
];

// Starting sentence for pairs we have an example for; others start empty
const EXAMPLES = {
  "en-es": "I was going to the store pero no tenía dinero, so I went home.",
  "en-fr": "Je pense que c'est une bonne idée, but we need more time pour finir.",
  "en-ko": "요즘 iPhone 카메라가 정말 좋아졌어요. But the battery still dies too fast.",
};

// Every cell gets some orange; above the threshold it jumps to bright orange
function cellStyle(p, threshold) {
  const pct =
    p >= threshold
      ? 80 + (20 * (p - threshold)) / (1 - threshold)
      : 12 + 40 * (p / threshold);
  return {
    background: `color-mix(in srgb, var(--orange) ${Math.round(pct)}%, var(--bg))`,
    color: p >= threshold ? "var(--bg)" : "var(--text)",
  };
}

export default function Compare({ pair }) {
  const initial = EXAMPLES[pair] ?? "";
  const [input, setInput] = useState(initial); // what is in the text box
  const [query, setQuery] = useState(initial); // what was last submitted
  const [response, setResponse] = useState(null); // {query, data} or {query, error}

  useEffect(() => {
    if (query === "") return;
    let cancelled = false;
    compare(pair, query)
      .then((data) => {
        if (!cancelled) setResponse({ query, data });
      })
      .catch((err) => {
        if (!cancelled) setResponse({ query, error: err.message });
      });
    return () => {
      cancelled = true;
    };
  }, [pair, query]);

  function handleSubmit(e) {
    e.preventDefault(); // stop the browser from reloading the page
    const text = input.trim();
    if (text !== "") setQuery(text);
  }

  // Derived values
  const loading = query !== "" && (!response || response.query !== query);
  const error = response && response.query === query ? response.error : null;
  const data = response ? response.data : null;

  // An actual switch after word i: word i and word i+1 have different languages
  const switchIdx = [];
  if (data) {
    for (let i = 0; i < data.langs.length - 1; i++) {
      if (data.langs[i] !== data.langs[i + 1]) switchIdx.push(i);
    }
  }
  const switchSet = new Set(switchIdx);

  return (
    <div className="card">
      <h2 className="card-title">P(switch) per word · same input, three models</h2>

      <form className="compare-form" onSubmit={handleSubmit}>
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Type a mixed-language sentence"
          spellCheck={false}
        />
        <button className="btn primary" type="submit">
          Compare
        </button>
      </form>

      {query === "" && <p className="compare-hint">Enter a sentence and press Compare.</p>}
      {error && <p className="error-text">Couldn’t reach the models: {error}</p>}
      {loading && !data && <p className="compare-hint">Scoring with three models…</p>}

      {data && (
        <div className={loading ? "heatmap-wrap updating" : "heatmap-wrap"}>
          <table className="heatmap">
            <thead>
              <tr>
                <th />
                {data.words.map((w, i) => (
                  <th key={i}>{w}</th>
                ))}
                <th className="summary-col">Caught</th>
                <th className="summary-col">False alarms</th>
              </tr>
            </thead>
            <tbody>
              {MODELS.map((m) => {
                const t = data.thresholds?.[m.key] ?? THRESHOLDS[m.key]; // this model's threshold, from the backend
                const probs = data.models[m.key];
                if (!probs) return null; // this model is not loaded on the backend
                const caught = switchIdx.filter((i) => probs[i] > t).length;
                const falseAlarms = probs.filter((p, i) => p > t && !switchSet.has(i) && i < probs.length - 1).length;
                return (
                  <tr key={m.key}>
                    <th className="row-label">
                        {m.label} <small>τ={t.toFixed(2)}</small>
                    </th>
                    {probs.map((p, i) => (
                      <td key={i}>
                        <span className="cell" style={cellStyle(p, t)}>
                          {p.toFixed(2)}
                        </span>
                      </td>
                    ))}
                    <td className="summary-col">
                      {caught}/{switchIdx.length}
                    </td>
                    <td className="summary-col">{falseAlarms}</td>
                  </tr>
                );
              })}
              <tr className="actual-row">
                <th className="row-label">actual switch</th>
                {data.words.map((_, i) => (
                  <td key={i}>{switchSet.has(i) ? "⚡" : ""}</td>
                ))}
                <td />
                <td />
              </tr>
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}