const BINS = ["1–2 tok", "3–6 tok", "7+ tok"];

export default function DurationChips({ probs, isEnglish }) {
  const best = probs.indexOf(Math.max(...probs));

  return (
    <div className="chips">
      {BINS.map((label, i) => {
        let cls = "chip";
        if (i === best) cls += isEnglish ? " active en" : " active other";
        return (
          <span key={label} className={cls}>
            {label}
          </span>
        );
      })}
    </div>
  );
}