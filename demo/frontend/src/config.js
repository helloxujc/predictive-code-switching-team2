// Decision thresholds used in evaluation. Confirm with the team after final training.
export const THRESHOLDS = {
  baseline: 0.3, // tuned on validation (Update 2, Section 3.7)
  xlmr: 0.5, // assumed argmax of the two switch logits
  mbert: 0.5,
};

// The model shown in Live typing and Replay
export const DEMO_MODEL = "xlmr";