import { useRef, useState } from "react";
import { predict } from "../api";
import { THRESHOLDS, DEMO_MODEL } from "../config";
import ProbBar from "../components/ProbBar";
import DurationChips from "../components/DurationChips";
import { langName } from "../pairs";
import "./LiveTyping.css";

const THRESHOLD = THRESHOLDS[DEMO_MODEL];
const DUR_LABELS = ["1–2", "3–6", "7+"];

function argmax(arr) {
  return arr.indexOf(Math.max(...arr));
}

// The part of the text whose words are finished:
// all of it if it ends with a space or punctuation, otherwise all but the word being typed
function finishedText(text) {
  if (/[\s.,!?;:]$/.test(text)) return text.trim();
  return text.replace(/\S+$/, "").trim();
}

// Split the typed text into pieces using the words the backend returned.
// Each returned word is found in order in the text, so the frontend never
// has to guess how the backend tokenized it.
function alignWords(text, words) {
  const pieces = [];
  let pos = 0;
  for (const word of words) {
    const idx = text.indexOf(word.w, pos);
    if (idx === -1) break; // the text changed since this prediction; stop here
    if (idx > pos) pieces.push({ text: text.slice(pos, idx) }); // spaces in between
    pieces.push({ text: word.w, pred: word });
    pos = idx + word.w.length;
  }
  if (pos < text.length) pieces.push({ text: text.slice(pos) }); // not predicted yet
  return pieces;
}

export default function LiveTyping({ pair }) {
  const [text, setText] = useState("");
  const [result, setResult] = useState(null); // {text, data}: the prediction and the text it is for
  const [pending, setPending] = useState(false);
  const [error, setError] = useState(null);

  const lastSent = useRef(""); // finished text of the last request
  const latestId = useRef(0); // id of the newest request

  function handleChange(e) {
    const newText = e.target.value;
    setText(newText);

    const finished = finishedText(newText);
    if (finished === lastSent.current) return; // no new finished word
    lastSent.current = finished;

    const id = ++latestId.current;

    if (finished === "") {
      // Everything was deleted: clear the prediction
      setResult(null);
      setPending(false);
      setError(null);
      return;
    }

    setPending(true);
    predict(pair, finished)
      .then((data) => {
        if (id !== latestId.current) return; // an older request, ignore it
        setResult({ text: finished, data });
        setError(null);
      })
      .catch((err) => {
        if (id !== latestId.current) return;
        setError(err.message);
      })
      .finally(() => {
        if (id === latestId.current) setPending(false);
      });
  }

  // Derived from `text`, `result` and `pair` on every render, so no extra state is needed
  const data = result ? result.data : null;
  const predWords = data ? data.words : [];
  const last = predWords.length > 0 ? predWords[predWords.length - 1] : null;
  const otherLang = pair.split("-")[1];
  const switchLikely = last !== null && last.p_switch >= THRESHOLD;
  const nextName = data ? langName(data.next_lang) : "";
  const durIdx = last ? argmax(last.dur_probs) : -1;
  const atWordEnd = /[\s.,!?;:]$/.test(text);
  const upToDate = result !== null && result.text === finishedText(text);

  // Draw the typed text ourselves: color each piece the backend predicted
  const pieces = alignWords(text, predWords).map((piece, i) => {
    let cls = "word pending";
    if (piece.pred) {
      cls = piece.pred.lang === "en" ? "word en" : "word other";
      if (piece.pred.p_switch >= THRESHOLD) cls += " switch";
    }
    return (
      <span key={i} className={cls}>
        {piece.text}
      </span>
    );
  });

  return (
    <div className="live">
      <div className="card">
        <h2 className="card-title">Type a mixed-language sentence</h2>

        <div className="sentence">
          {pieces}
          <span className="cursor" />
          {text === "" && (
            <span className="placeholder">
              Start typing an English–{langName(otherLang)} sentence…
            </span>
          )}
          {switchLikely && atWordEnd && upToDate && (
            <span className="hint">
              → {nextName}, ~{DUR_LABELS[durIdx]} words
            </span>
          )}
          <textarea
            className="type-input"
            value={text}
            onChange={handleChange}
            autoFocus
            spellCheck={false}
            aria-label="Type a mixed-language sentence"
          />
        </div>

        {error && <p className="error-text">Couldn’t reach the model: {error}</p>}

        <div className="legend">
          <span><span className="dot en" />English</span>
          <span><span className="dot other" />{langName(otherLang)}</span>
          <span>underline = predicted switch after this word</span>
        </div>
      </div>

      <div className="side">
        <div className={pending ? "card updating" : "card"}>
          <h2 className="card-title">P(switch at next word)</h2>
          {last ? (
            <>
              <ProbBar p={last.p_switch} threshold={THRESHOLD} />
              <p className="pvalue">
                {last.p_switch.toFixed(2)}
                <span className="threshold-label">threshold {THRESHOLD.toFixed(2)}</span>
              </p>
              <p className={switchLikely ? "verdict switch" : "verdict"}>
                {switchLikely ? `⚡ Switch likely → ${nextName}` : `Stays in ${nextName}`}
              </p>
            </>
          ) : (
            <p className="empty">Finish a word to see a prediction.</p>
          )}
        </div>

        <div className={pending ? "card updating" : "card"}>
          <h2 className="card-title">Predicted next run length</h2>
          {last && switchLikely ? (
            <>
              <DurationChips probs={last.dur_probs} isEnglish={data.next_lang === "en"} />
              <p className="dur-text">
                Next {nextName} run ≈ {DUR_LABELS[durIdx]} tokens
              </p>
            </>
          ) : (
            <p className="empty">Shown when a switch is predicted.</p>
          )}
        </div>
      </div>
    </div>
  );
}