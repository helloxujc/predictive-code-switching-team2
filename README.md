# Predictive Multitask Learning for Streaming Code-Switching

CS6140 Machine Learning

**Team 2**: Hsien-Yu Yang, Jiachen Xu, Xinyi Zhang, Zihan Xiong

**Final project submission**

The goal is to predict, from the historical prefix `x_1, ..., x_t` only, (i) whether the next token `x_{t+1}` belongs to a different language than `x_t` (binary **switch** label `y_sw`) and (ii) the length bin of the upcoming same-language burst (3-class **duration** label `y_dur` ∈ {0: 1–2 tok, 1: 3–6 tok, 2: 7+ tok}). We evaluate universality across 13 typologically diverse English–X pairs on the SwitchLingua corpus.

## Repository contents

| File | Purpose |
|---|---|
| `streaming_dataloader.ipynb` | End-to-end pipeline: dataset loading, LID, label generation, sub-word alignment, full-sequence streaming DataLoader, the naive baseline, and the causal multitask models (XLM-R and mBERT; 13-pair multilingual and the en-ko per-pair study in Section 9). |
| `pyproject.toml` / `uv.lock` | Python 3.12 environment (datasets, transformers, torch, lingua-language-detector, wordfreq, pandas, matplotlib). |

## Language pairs

13 English–X pairs spanning different scripts and language families:

- **en–ar** (Arabic, Semitic, RTL, script-based LID)
- **en–hi** (Indo-Aryan, SOV, Devanagari and romanized Hinglish; romanized rows retained with improved LID)
- **en–yue** (Cantonese, Sinitic, low-resource, Han characters)
- **en–ko** (Koreanic, agglutinative, SOV, Hangul)
- **en–es** (Romance, Latin script, frequency-based LID)
- **en–de** (Germanic, Latin script, frequency-based LID)
- **en–zh** (Mandarin Chinese, Han characters)
- **en–ja** (Japanese, mixed scripts)
- **en–ru** (Russian, Cyrillic)
- **en–fr** (French, Latin script)
- **en–vi** (Vietnamese, Latin script)
- **en–ms** (Malay, Latin script)
- **en–fil** (Filipino, Latin script)

## Pipeline

```
SwitchLingua text (single- + multi-turn)
  → pair / script filtering + balanced train/val/test split
  → word-level LID (Unicode script OR Zipf-frequency margin for Latin pairs)
  → predictive labels y_sw, y_dur (last word of each turn is masked with -100)
  → sub-word alignment (labels on the last sub-word of each word)
  → full-sequence streaming DataLoader (one causal pass per row; prediction at every position)
```

**Causal / prefix-only constraint.** Each row is encoded as one full sequence, and the encoder runs with a model-level **look-ahead (causal) attention mask** (`is_decoder=True` + eager attention), so position `t` attends only to `x_1, ..., x_t` and never to `x_{t+1}` (**R-MODEL-2**). The two heads then predict `x_{t+1}` at every labeled position in a single pass; no per-position windowing is used.

**Multi-turn dialogues.** Each speaker turn is labeled independently and the turns are joined with `</s>`, so prior turns act as prefix context. The last word of every turn is masked (`-100`) because the next token belongs to the other speaker and a change there reflects a speaker switch, not a code-switch.

## Naive baseline

Token-lookup baseline: on the train split, estimate `P(switch | x_t)` for each sub-word id (add-one smoothed toward the global switch rate); predict switch when the probability exceeds a threshold tuned for F1 on val; unseen tokens get the global rate.

Historical Update 1 anticipatory F1 of the switch class on the **test** split (six pairs):

| pair | switch % | F1 always-switch | **F1 token-lookup** |
|---|---:|---:|---:|
| en-ar  | 10.10 | 0.184 | **0.689** |
| en-hi  | 17.02 | 0.291 | **0.520** |
| en-yue |  7.13 | 0.133 | **0.404** |
| en-es  |  8.17 | 0.151 | **0.647** |
| en-ko  | 11.47 | 0.206 | **0.752** |
| en-de  |  8.30 | 0.153 | **0.650** |

Update 1 mean F1 = **0.610**, σ_universality (sample, ddof=1) = **0.126** (six pairs).

**Baseline across all 13 pairs:** mean F1 = **0.579**, σ_universality (sample, ddof=1) = **0.104**. The historical table above is retained for comparison with Update 1.

Across all pairs a switch is 6–20× more likely right after punctuation than after non-punctuation tokens, so the baseline mostly fires at clause / sentence boundaries. See notebook Section 8 for per-pair precision/recall and top switch-triggering tokens.

## Multitask model (XLM-R)

Shared XLM-R (`xlm-roberta-base`) encoder with two linear heads (switch → 2, duration → 3), trained with the
multitask loss `L = λ_sw · CE(switch) + λ_dur · CE(duration, ignore_index=-1)`. The prefix-only (causal)
constraint is enforced by the encoder's look-ahead attention mask, so `t` never sees `x_{t+1}`. Loss weights were
selected by a val-F1 sweep (`switch_pos_weight = 3`, `λ_dur = 0.5`); the final model is trained for **1 epoch** of
full-sequence causal batches (effective batch 32 ≈ 2,100 optimizer steps), best-val checkpoint, on a Colab T4 GPU.

Anticipatory switch F1 (**R-EVAL-1**) and duration accuracy (**R-EVAL-2**) on the full **test** split, across 13
English–X pairs (**R-EVAL-4**):

| pair | switch F1 | dur acc |
|---|---:|---:|
| en-ar  | **0.761** | 0.658 |
| en-hi  | **0.719** | 0.720 |
| en-yue | **0.605** | 0.697 |
| en-zh  | **0.667** | 0.780 |
| en-ja  | **0.711** | 0.821 |
| en-ko  | **0.855** | 0.720 |
| en-ru  | **0.726** | 0.678 |
| en-es  | **0.739** | 0.701 |
| en-fr  | **0.823** | 0.718 |
| en-de  | **0.781** | 0.715 |
| en-vi  | **0.714** | 0.716 |
| en-ms  | **0.650** | 0.652 |
| en-fil | **0.525** | 0.583 |

Mean switch F1 = **0.714**, σ_universality (sample, ddof=1) = **0.088** (**R-EVAL-5**). The model beats the
13-pair token-lookup baseline (0.579) on switch F1 and is more consistent across pairs (σ 0.088 vs. 0.104). The
lowest-F1 pairs are en-fil, en-yue, and en-zh; LID and tokenization differences may contribute, but require further analysis.

Macro-average across switch types, all pairs pooled (**R-EVAL-3**):

| switch type | switch F1 | dur acc | dur macro-F1 |
|---|---:|---:|---:|
| inter-sentential | 0.747 | 0.795 | 0.629 |
| intra-sentential | 0.616 | 0.622 | 0.567 |
| extra-sentential / tag | 0.758 | 0.723 | 0.605 |
| **macro-average** | **0.707** | **0.713** | **0.600** |

Intra-sentential switches (a switch inside one sentence) are the hardest for both metrics, as expected.

## mBERT multitask model

Same dual-head architecture, loss and training settings as the XLM-R model above (`switch_pos_weight = 3`,
`λ_dur = 0.5`, `lr = 2e-5`, 1 epoch of full-sequence causal batches, effective batch 32), with
`bert-base-multilingual-cased` as the shared encoder. The mBERT tokenizer is extended with 241 train-split Han
characters it cannot encode (`MBERT_ADDED`, mostly Cantonese), and the embedding matrix is resized to match
(119,788 entries). The code is in the notebook's "mBERT multitask model" section; the model was trained on a Colab T4 GPU.

Anticipatory switch F1 and duration accuracy on the full **test** split:

| pair | switch F1 | dur acc |
|---|---:|---:|
| en-ar  | **0.761** | 0.656 |
| en-hi  | **0.708** | 0.715 |
| en-yue | **0.603** | 0.695 |
| en-zh  | **0.674** | 0.779 |
| en-ja  | **0.678** | 0.818 |
| en-ko  | **0.854** | 0.729 |
| en-ru  | **0.725** | 0.673 |
| en-es  | **0.745** | 0.704 |
| en-fr  | **0.825** | 0.720 |
| en-de  | **0.773** | 0.715 |
| en-vi  | **0.719** | 0.717 |
| en-ms  | **0.649** | 0.651 |
| en-fil | **0.531** | 0.592 |

Mean switch F1 = **0.711**, σ_universality (sample, ddof=1) = **0.087**. Macro-average across switch types
(**R-EVAL-3**), all pairs pooled:

| switch type | switch F1 | dur acc | dur macro-F1 |
|---|---:|---:|---:|
| inter-sentential | 0.740 | 0.798 | 0.629 |
| intra-sentential | 0.611 | 0.622 | 0.569 |
| extra-sentential / tag | 0.756 | 0.719 | 0.595 |
| **macro-average** | **0.703** | **0.713** | **0.598** |

Both models are scored on the full test split, so the two tables are directly comparable. They are essentially
tied on mean switch F1 (XLM-R 0.714, mBERT 0.711); mBERT has the slightly **lower** σ_universality (0.087 vs.
0.088 on the full test, 0.086 vs. 0.088 on the shared `row`/`word_id` positions), i.e. the marginally more
"universal" predictor (**R-EVAL-5**). mBERT emits one token per Han character, so its position counts (`n`,
printed in the notebook) are higher for yue / zh / ja, but the underlying test rows are the same.

The checkpoints and the extended tokenizer are written to a shared Google Drive folder during training and are not
in the repository (`checkpoints/` is git-ignored).

## en-ko per-pair study (Section 9)

To test whether a dedicated specialist beats the multilingual predictor on a single pair, XLM-R and mBERT are also
trained on **en-ko only** (`pairs=["en-ko"]`, same causal architecture, up to 10 epochs with best-val early
stopping and a val-tuned switch threshold). Anticipatory switch F1 on the en-ko **test** split:

| model | en-ko switch F1 | dur acc |
|---|---:|---:|
| token-lookup baseline (xlmr / mbert) | 0.759 / 0.760 | ≈0.64 |
| 13-pair multilingual (on en-ko) | 0.855 / 0.854 | 0.720 / 0.729 |
| **en-ko specialist (best)** | **0.865 / 0.868** | 0.736 / 0.718 |

The en-ko specialists only marginally outperform the 13-pair multilingual models on en-ko (0.865 vs. 0.855 for
XLM-R, 0.868 vs. 0.854 for mBERT), i.e. joint multilingual training gives up almost nothing on this pair — evidence
for the universality claim.

## Running the notebook

The SwitchLingua dataset is gated on Hugging Face — accept its terms on the dataset page and authenticate before launching the notebook.

```bash
# install (uv recommended)
uv sync
# or: pip install -e .

# Hugging Face auth (one-time)
huggingface-cli login

# launch
uv run jupyter lab streaming_dataloader.ipynb
```

Then run the cells top-to-bottom. The notebook loads SwitchLingua, builds the splits, generates labels, aligns sub-words, and includes the baseline and the multitask experiments. On Colab, preprocessing is cached to Google Drive so the four training runs (XLM-R / mBERT multilingual, en-ko XLM-R / mBERT) can each run in their own short session. Training the models requires GPU time; the checkpoints and tokenizer are not included in the repository.

## Summary

The pipeline covers 13 language pairs with improved romanized-Hindi labeling, a model-level causal multitask
architecture (full-sequence passes rather than per-position windows), and XLM-R / mBERT models trained for one full
epoch and evaluated on the full test split, plus an en-ko per-pair study. Both backbones beat the token-lookup
baseline and are close to each other in mean F1 and cross-pair variance, with mBERT marginally more uniform.

Remaining work and known limitations:
- Intra-sentential switches and the weakest pairs (en-fil, en-yue, en-zh) stay below the others; error analysis of LID and tokenization on these is ongoing.
- Romanized Hindi, one-word-per-Han-character durations, CJK punctuation attaching to the following Latin word, and the heuristic Latin-pair LID (lowest agreement on en-fil / en-ms) are documented label-level limitations.
- The loaders also support punctuation `strip`, the `sequential` regime, and `multilingual` vs. `per_pair` setups beyond the runs reported here.
