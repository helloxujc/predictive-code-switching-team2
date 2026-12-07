# Demo frontend

React + Vite frontend for the code-switching demo. It has three tabs:

- **Live typing**: after each finished word, shows the probability that the next word switches language, the predicted length of the next segment (1–2, 3–6 or 7+ words) and next-word suggestions.
- **Replay**: steps through held-out test sentences. The model's prediction is shown before each word is revealed, and a scoreboard counts caught switches, false alarms and misses.
- **Compare**: scores one sentence with the token-lookup baseline, XLM-R and mBERT, shown as a heatmap.

## Run

Requires Node.js 20 or later.

```bash
cd demo/frontend
npm install      # first time only
npm run dev
```

Open the address printed in the terminal (usually http://localhost:5173).

The frontend calls the backend at `localhost:8000` by default; see [`../backend/README.md`](../backend/README.md) for how to start it and for the full API.

- `VITE_USE_MOCK=true npm run dev` runs the frontend on fake data in `src/mock`, with no backend. The mock values are only for UI work and do not reflect the model.
- `VITE_API_URL` points the dev proxy at a backend that is not on `localhost:8000`.

## Structure

```
src/
  api.js            the only place that fetches data: predict, replay, compare, suggest
  mock/mockApi.js   fake responses in the same format as the backend
  config.js         fallback thresholds, used only if the backend does not send one
  pairs.js          the 13 language pairs and their display names
  tabs/             LiveTyping, Replay, Compare
  components/       ProbBar, DurationChips
```

Every tab gets its data through `api.js`, so switching between the mock and the real backend needs no change in the pages.

## Notes

- **Thresholds** come from the backend: each checkpoint's validation-tuned threshold is sent with every response.
- **Word alignment**: the backend returns each word as an exact substring of the input, and the frontend locates the words in the typed text in order. The frontend never tokenizes text itself.
- **Next-word suggestions** come from a separate pretrained language model (`xlm-roberta-base`), not from the project's models. Our switch model only decides the language of the suggested word.
- **Language pairs**: the menu lists all 13 pairs, but the current backend serves only `en-ko`; other pairs return an error message from the API.

## Lint

```bash
npm run lint
```