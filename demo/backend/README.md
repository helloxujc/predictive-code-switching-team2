# Demo backend: model + API

Serves the **en-ko** models from notebook Section 9 (XLM-R and mBERT trained on en-ko only, `ko_train`) and the en-ko
token-lookup baseline (Section 9.2) to the frontend in `demo/frontend`. It also includes the word-by-word streaming
script required by R-DELIV-2. The frontend keeps every pair in its menu, but the API serves only the pairs its
checkpoints were trained on (en-ko) and answers the others with a 400 explaining why.

The preprocessing in `cs_demo/pipeline.py` is copied from `streaming_dataloader.ipynb`. `scripts/build_assets.py`
checks that it reproduces the notebook's test positions and baseline F1 exactly (`PARITY OK`), so the served models
see exactly the input they were trained on.

```
demo/backend/
  cs_demo/
    pipeline.py   notebook preprocessing: normalization, word LID, labels, sub-word alignment, windows
    models.py     MultiTaskModel, checkpoint loading + fingerprint, window scoring (cached per window)
    baseline.py   token-lookup baseline
    predictor.py  text -> per-word predictions (used by the API and the scripts)
    replay.py     /replay: builds the Replay sentences from row numbers + local test rows
    suggest.py    /suggest: next-word suggestions (switch model picks the language, masked LM picks the word)
    splits.py     reproduces the notebook's train/val/test split (offline scripts only)
    app.py        FastAPI app
  scripts/        build_assets, build_replay, check_parity, stream
  tests/          preprocessing parity with the notebook + API contract
  assets/         generated: baseline + test rows (git-ignored: contains dataset text)
demo/demo_data/   replay_selection.json: the Replay rows (row numbers only)
```

## Run the demo

Use two terminals, both starting in `project/`. Do the [one-time setup](#one-time-setup) first.

**Terminal 1: the backend.** It loads the models in about 40 seconds; wait for `Application startup complete`.

```bash
uv sync --extra demo        # first time only
uv run --extra demo uvicorn cs_demo.app:app --app-dir demo/backend --port 8000
```

The API docs are at http://localhost:8000/docs. To check that Replay works (it builds the sentences from
`replay_selection.json` and the local test rows), run this from any terminal:

```bash
curl -s localhost:8000/replay/en-ko | python3 -m json.tool
```

**Terminal 2: the frontend.** Open the address it prints, usually http://localhost:5173.

```bash
cd demo/frontend
npm install                 # first time only
npm run dev
```

Stop either server with Ctrl+C. Restart the backend after changing its code; it does not reload by itself.

The frontend calls the real backend by default. `VITE_USE_MOCK=true npm run dev` switches it to the fake data in
`src/mock`, and `VITE_API_URL` points the dev proxy at a backend that isn't on `localhost:8000`.

## One-time setup

1. **Checkpoints.** Section 9 saved them to the Google Drive of whoever ran it (`MyDrive/cs6140_en_ko/`); they are not
   in git. Copy that folder's contents to `project/checkpoints/en_ko/` (the notebook's own non-Colab `KO_OUT`):
   - `xlmr_best.pt` (step 17,000, val-tuned threshold 0.93): the model the demo serves
   - `mbert_best.pt` and `mbert_tokenizer/`: the mBERT row in Compare (optional)
   - `xlmr_step6000.pt`: the compute-matched checkpoint; serve it with `CS_DEMO_CKPT_NAME=step6000`
   
   The server reads each checkpoint's threshold, pairs and window from the file.
2. **Assets.** These are already built here; rebuild them with
   `uv run --extra demo python demo/backend/scripts/build_assets.py` (en-ko baseline, about 1 minute; it needs access to
   the gated dataset).
3. **Parity check.** `uv run --extra demo python demo/backend/scripts/check_parity.py` scores the full en-ko test split
   and prints it next to notebook 9.7 (XLM-R best: F1 0.872, P 0.915, R 0.832, duration accuracy 0.719). Run it after
   every new checkpoint.
4. **Replay sentences.** See [Replay data](#replay-data).

Without a checkpoint, the server serves whatever is available (the baseline always is). `CS_DEMO_ALLOW_UNTRAINED=1`
serves random heads, for UI work only: `/health` and every response then report `untrained`. The other settings
are environment variables documented at the top of `cs_demo/app.py`. `HF_HUB_OFFLINE=1` starts the server without
network access.

## API (the frontend's format)

`pair` is one of the 13 codes `en-ar`, `en-hi`, `en-yue`, `en-zh`, `en-ja`, `en-ko`, `en-ru`, `en-es`, `en-fr`, `en-de`,
`en-vi`, `en-ms`, `en-fil`. Language codes are `"en"` and the second half of the pair code (`"es"`, `"yue"`, …).

| endpoint | request | response |
|---|---|---|
| `POST /predict` | `{pair, text, model="xlmr"}` | `{words:[{w, lang, p_switch, dur_probs, switch, dur_bin, start, end}], next_lang, next, threshold, untrained}` |
| `POST /compare` | `{pair, text, models?}` | `{words:[str], langs:[str], models:{baseline:[p], xlmr:[p], mbert:[p]}, thresholds, untrained}` |
| `GET /replay/{pair}` | | `[{words:[str], langs:[str], gold_switch:[0/1], p_switch:[p], threshold, cs_type, row}]` |
| `GET /health` | | served `pairs`; per model `loaded`, `untrained`, `threshold`, `pairs`, `step`, `val`, `fingerprint`; `replay: {pairs, rows, test_rows}` |
| `POST /suggest` | `{pair, text, k=5}` | `{plain:[{w, lang, score}], aware:[...], p_next_other, next}`: next-word suggestions (Live typing) |
| `GET /pairs` | | all 13 pairs with `available` |

- **Words.** Each `w` is the exact substring of the input text, returned in order. Quotes, dashes and full-width
  letters are normalized only for the model and keep their original form in `w`. A word is a whitespace-separated
  token, or one character for Chinese and Japanese. Characters that the tokenizer merges into one sub-word
  (XLM-R: `今日`, `因為`) are returned as one word. The model only predicts after the merged sub-word, so every word
  has a prediction and there are no `null`s. `/compare` merges where any of its models does, so all rows align.
- **Prefix-only.** `p_switch` of word *i* is P(word *i+1* is in the other language), computed from words *0..i* only.
  Appending text never changes an earlier word's value (`test_predictions_are_prefix_only`).
- **Thresholds.** `switch` means `p_switch > threshold`, as in the notebook's `ko_score`. Each checkpoint's threshold
  is val-tuned and stored in the file (XLM-R best: 0.93); the baseline's is 0.56. Responses carry them (`/predict`
  `threshold`, `/compare` `thresholds`, each `/replay` sentence's `threshold`), and the frontend uses them.
  `THRESHOLDS` in `config.js` is only a fallback.
- **`lang`** is the word-level LID that produced the labels (script-based, wordfreq for Latin-script pairs, LinCE for
  romanized Hindi), not a model output.
- **`/compare` without a model.** A model that isn't loaded is left out of `models`, and the Compare tab skips its row.
- **`cs_type`.** SwitchLingua's values map to the frontend's codes: `Intrasentential` → `intra`,
  `Intersentential` → `inter`, `Extra-sentential / Tag switching` → `extra`.

## Replay data

The repository stores only test-row numbers, never dataset text: SwitchLingua's terms forbid redistributing any part
of it, and the repository is public.

- **Selection.** `demo/demo_data/replay_selection.json` (committed) lists the rows per pair, e.g.
  `{"en-ko": [4734, 6144, 6081]}`.
- **Text.** It comes from `demo/backend/assets/test_rows.jsonl`. Each person builds that file on their own machine
  with `build_assets.py`, using their own dataset access; it is git-ignored.
- **Scores.** On `GET /replay/{pair}`, the server builds the sentences and scores them with the XLM-R it serves, so
  Replay always matches `/predict`. Nothing has to be regenerated after retraining. The results are cached until the
  selection or the checkpoint changes.

Choosing sentences (stop the server first on a 16 GB Mac; the script loads XLM-R too):

```bash
uv run --extra demo python demo/backend/scripts/build_replay.py --list --n 30   # candidates: hits, misses, false alarms
# edit demo/demo_data/replay_selection.json
uv run --extra demo python demo/backend/scripts/build_replay.py --show          # check the selection
```

Selection edits take effect on the next request, with no server restart. `.gitignore` blocks
`demo/demo_data/replay_*.json` (except the selection file), so exported sentence text can't be committed by accident.

## Streaming script (R-DELIV-2)

```bash
uv run --extra demo python demo/backend/scripts/stream.py --pair en-es "I was going to the store pero no tenía dinero, so I went home."
```

## Tests

```bash
uv run --extra demo pytest demo/backend/tests -q     # no checkpoints needed (API tests use untrained heads)
```

## Next-word suggestions

The switch model chooses the language of the next word, and a masked LM (xlm-roberta-base's pretrained head, not a
project model) chooses the word: `P(word) = P(language) × P(word | language)`.

- `plain` is the LM alone.
- `aware` is the combination. `P(language)` is `p_switch` mapped through the checkpoint's threshold, so the threshold
  becomes 0.5 (`p_next_other` in the response).

When the model predicts a switch, `aware` offers words in the other language even though the LM ranks them low. The LM
loads in the background at startup, fp16 on the Mac's GPU, using about 0.6 GB more memory. `CS_DEMO_SUGGEST=0` turns it
off. Suggestions are single LM tokens, so a long word can come back as only its first piece.
