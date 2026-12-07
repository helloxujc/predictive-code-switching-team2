import { useEffect, useState } from "react";
import { replay } from "../api";
import "./Replay.css";
import { THRESHOLDS, DEMO_MODEL } from "../config";

const THRESHOLD = THRESHOLDS[DEMO_MODEL];
const STEP_MS = 1200; // time between words when playing

// Switch type labels from the dataset (cs_type, one per sentence)
const CS_TYPE_LABELS = {
  intra: "intra-sentential",
  inter: "inter-sentential",
  extra: "extra-sentential (tag)",
};

// Compare the prediction made after word i with what actually happened
function outcome(sentence, i) {
  const predicted = sentence.p_switch[i] > (sentence.threshold ?? THRESHOLD); // the checkpoint's own threshold
  const actual = sentence.gold_switch[i] === 1;
  if (predicted && actual) return "caught";
  if (predicted && !actual) return "falseAlarm";
  if (!predicted && actual) return "missed";
  return "correct";
}

export default function Replay({ pair }) {
  const [sentences, setSentences] = useState(null);
  const [error, setError] = useState(null);
  const [index, setIndex] = useState(0); // which sentence
  const [step, setStep] = useState(1); // how many words are revealed
  const [playing, setPlaying] = useState(false);

  // Load the test sentences once per pair
  useEffect(() => {
    let cancelled = false;
    replay(pair)
      .then((data) => {
        if (!cancelled) setSentences(data);
      })
      .catch((err) => {
        if (!cancelled) setError(err.message);
      });
    return () => {
      cancelled = true;
    };
  }, [pair]);

  const sentence = sentences && sentences.length > 0 ? sentences[index] : null;
  const n = sentence ? sentence.words.length : 0;
  const done = step >= n;

  // Auto-play: reveal one more word every STEP_MS
  useEffect(() => {
    if (!playing || done) return;
    const id = setInterval(() => {
      setStep((s) => Math.min(s + 1, n));
    }, STEP_MS);
    return () => clearInterval(id);
  }, [playing, done, n]);

  if (error) return <div className="card status error">Couldn’t load test sentences: {error}</div>;
  if (!sentences) return <div className="card status">Loading test sentences…</div>;
  if (!sentence) return <div className="card status">No test sentences for this pair yet.</div>;

  // Derived scoreboard: every prediction whose next word is already revealed
  const evaluated = [];
  for (let i = 0; i < step - 1; i++) evaluated.push(outcome(sentence, i));
  const count = (kind) => evaluated.filter((o) => o === kind).length;

  const latestIdx = step - 2;
  const latest = latestIdx >= 0 ? evaluated[latestIdx] : null;
  const nextP = done ? null : sentence.p_switch[step - 1];

  let feedback = { text: "\u00a0", cls: "" }; // non-breaking space keeps the line height
  if (latest === "caught") feedback = { text: "Last prediction: correct, it switched", cls: "good" };
  if (latest === "correct") feedback = { text: "Last prediction: correct, no switch", cls: "neutral" };
  if (latest === "falseAlarm") feedback = { text: "Last prediction: false alarm, no switch happened", cls: "bad" };
  if (latest === "missed") feedback = { text: "Last prediction: missed a switch", cls: "bad" };

  function nextWord() {
    if (!done) setStep(step + 1);
  }

  function reset() {
    setStep(1);
    setPlaying(false);
  }

  function togglePlay() {
    if (done) {
      setStep(1);
      setPlaying(true);
    } else {
      setPlaying(!playing);
    }
  }

  function chooseSentence(i) {
    setIndex(i);
    setStep(1);
    setPlaying(false);
  }

  return (
    <div className="card">
      <div className="replay-header">
        <h2 className="card-title">
          Test-set replay · the model predicts <em>before</em> each word is revealed
        </h2>
        {sentences.length > 1 && (
          <select value={index} onChange={(e) => chooseSentence(Number(e.target.value))}>
            {sentences.map((_, i) => (
              <option key={i} value={i}>
                Sentence {i + 1}
              </option>
            ))}
          </select>
        )}
      </div>

      {sentence.cs_type && (
        <p className="cs-type">
         Dataset label for this sentence: {CS_TYPE_LABELS[sentence.cs_type] ?? sentence.cs_type}
        </p>
      )}

      <div className="replay-words">
        {sentence.words.map((w, j) => {
          if (j >= step) {
            return <span key={j} className={j === step ? "slot next" : "slot"} />;
          }
          const o = j > 0 ? evaluated[j - 1] : null;
          return (
            <span key={j} className={sentence.langs[j] === "en" ? "rword en" : "rword other"}>
              {o === "caught" && <span className="mark good">✓</span>}
              {o === "missed" && <span className="mark bad">missed</span>}
              {o === "falseAlarm" && <span className="mark bad">false alarm</span>}
              {w}
            </span>
          );
        })}
      </div>

      <div className="prediction-row">
        <span>Model says next word:</span>
        {done ? (
          <span className="badge-pred">end of sentence</span>
        ) : nextP > (sentence.threshold ?? THRESHOLD) ? (
          <span className="badge-pred switch">
            ⚡ SWITCH <small>p={nextP.toFixed(2)}</small>
          </span>
        ) : (
          <span className="badge-pred same">
            same language <small>p={nextP.toFixed(2)}</small>
          </span>
        )}
      </div>

      <p className={`feedback ${feedback.cls}`}>{feedback.text}</p>

      <div className="scoreboard">
        <div>
          <span className="score-label">Words seen</span>
          <span className="score-value">{evaluated.length}</span>
        </div>
        <div>
          <span className="score-label">Switches caught</span>
          <span className="score-value">{count("caught")}</span>
        </div>
        <div>
          <span className="score-label">False alarms</span>
          <span className="score-value">{count("falseAlarm")}</span>
        </div>
        <div>
          <span className="score-label">Missed</span>
          <span className="score-value">{count("missed")}</span>
        </div>
      </div>

      <div className="controls">
        <button className="btn primary" onClick={togglePlay}>
          {done ? "Restart" : playing ? "Pause" : "Play"}
        </button>
        <button className="btn" onClick={nextWord} disabled={done || playing}>
          Next word
        </button>
        <button className="btn" onClick={reset}>
          Reset
        </button>
      </div>
    </div>
  );
}