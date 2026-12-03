import { useState } from "react";
import { PAIRS } from "./pairs";
import LiveTyping from "./tabs/LiveTyping";
import Replay from "./tabs/Replay";
import Compare from "./tabs/Compare";
import "./App.css";

const TABS = [
  { id: "live", label: "Live typing" },
  { id: "replay", label: "Replay" },
  { id: "compare", label: "Compare" },
];

export default function App() {
  const [tab, setTab] = useState("live");
  const [pair, setPair] = useState("en-ko"); // the official demo is en-ko only

  return (
    <div className="app">
      <header className="topbar">
        <h1 className="title">Code-Switch Predictor</h1>
        <span className="badge">XLM-R multitask · prefix-only</span>

        <label className="pair-select">
          Pair
          <select value={pair} onChange={(e) => setPair(e.target.value)}>
            {PAIRS.map((p) => (
              <option key={p.code} value={p.code}>
                {p.code}
              </option>
            ))}
          </select>
        </label>

        <nav className="tabs">
          {TABS.map((t) => (
            <button
              key={t.id}
              className={tab === t.id ? "tab active" : "tab"}
              onClick={() => setTab(t.id)}
            >
              {t.label}
            </button>
          ))}
        </nav>
      </header>

      <main className="content">
        {tab === "live" && <LiveTyping key={pair} pair={pair} />}
        {tab === "replay" && <Replay key={pair} pair={pair} />}
        {tab === "compare" && <Compare key={pair} pair={pair} />}
      </main>
    </div>
  );
}