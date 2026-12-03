// Fake model used until the real backend is ready.
// It only needs to look plausible, not be accurate.

// A few non-English words with plain ASCII spelling, so the fake LID can catch them
const FOREIGN_WORDS = new Set([
  // Spanish
  "pero", "no", "y", "porque", "que", "el", "la", "es", "muy",
  "entonces", "tengo", "quiero", "dinero", "tiempo", "ganas",
  // French
  "je", "pense", "c'est", "une", "bonne", "pour", "finir", "mais", "et", "nous",
]);

// Words after which the fake model expects a switch (mimics "store" in the demo)
const TRIGGERS = new Set(["store"]);

function clean(word) {
  return word.toLowerCase().replace(/[.,!?;:"]/g, "");
}

// Fake language ID: non-ASCII characters (é, ñ, 漢字, Кириллица...) or a known foreign word
function fakeLang(word, otherLang) {
  const c = clean(word);
  if (/\P{ASCII}/u.test(c) || FOREIGN_WORDS.has(c)) return otherLang;
  return "en";
}

// Small deterministic noise, so the same word always gets the same value
function jitter(word) {
  let h = 0;
  for (const ch of word) h = (h * 31 + ch.charCodeAt(0)) % 1000;
  return (h % 7) / 100; // 0.00–0.06
}

function fakePSwitch(word) {
  if (/[.,!?;:]$/.test(word)) return 0.6 + jitter(word);
  if (TRIGGERS.has(clean(word))) return 0.71;
  return 0.02 + jitter(word);
}

function fakeDurProbs(p) {
  return p >= 0.5 ? [0.2, 0.55, 0.25] : [0.1, 0.25, 0.65];
}

function delay(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function splitWords(text) {
  return text.trim().split(/\s+/).filter(Boolean);
}

// POST /predict → {words:[{w, lang, p_switch, dur_probs}], next_lang}
export async function mockPredict(pair, text) {
  await delay(200 + Math.random() * 300);
  if (text.includes("#error")) throw new Error("Mock server error");

  const otherLang = pair.split("-")[1];
  const words = splitWords(text).map((w) => {
    const p = fakePSwitch(w);
    return { w, lang: fakeLang(w, otherLang), p_switch: p, dur_probs: fakeDurProbs(p) };
  });

  const last = words[words.length - 1];
  let next_lang = "en";
  if (last) {
    const switching = last.p_switch >= 0.5;
    next_lang = switching ? (last.lang === "en" ? otherLang : "en") : last.lang;
  }

  return { words, next_lang };
}

// GET /replay/{pair} → [{words, langs, gold_switch, p_switch}]
// gold_switch[i] = 1 means word i+1 is in a different language from word i
const REPLAY_SENTENCES = [
  {
    words: ["Je", "pense", "que", "c'est", "une", "bonne", "idée,", "but", "we", "need", "more", "time", "pour", "finir."],
    langs: ["fr", "fr", "fr", "fr", "fr", "fr", "fr", "en", "en", "en", "en", "en", "fr", "fr"],
    gold_switch: [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0],
    p_switch: [0.04, 0.03, 0.05, 0.04, 0.03, 0.06, 0.68, 0.05, 0.04, 0.06, 0.34, 0.41, 0.12, 0.05],
    cs_type: "intra",
  },
  {
    words: ["I", "was", "going", "to", "the", "store", "pero", "no", "tenía", "dinero,", "so", "I", "went", "home."],
    langs: ["en", "en", "en", "en", "en", "en", "es", "es", "es", "es", "en", "en", "en", "en"],
    gold_switch: [0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0],
    p_switch: [0.03, 0.02, 0.04, 0.05, 0.03, 0.71, 0.12, 0.08, 0.1, 0.64, 0.06, 0.05, 0.04, 0.03],
    cs_type: "intra",
  },
  {
    words: ["My", "mom", "said", "que", "no", "puedo", "salir", "tonight."],
    langs: ["en", "en", "en", "es", "es", "es", "es", "en"],
    gold_switch: [0, 0, 1, 0, 0, 0, 1, 0],
    p_switch: [0.03, 0.04, 0.38, 0.06, 0.05, 0.07, 0.55, 0.02],
    cs_type: "intra",
  },
];

export async function mockReplay(pair) {
  await delay(300);
  const otherLang = pair.split("-")[1];
  return REPLAY_SENTENCES.filter((s) => s.langs.includes(otherLang));
}

// POST /compare → {words, langs, models:{baseline, xlmr, mbert}}
export async function mockCompare(pair, text) {
  await delay(300);
  if (text.includes("#error")) throw new Error("Mock server error");

  const otherLang = pair.split("-")[1];
  const words = splitWords(text);
  const langs = words.map((w) => fakeLang(w, otherLang));
  const xlmr = words.map(fakePSwitch);
  // The baseline only reacts to punctuation, like the real token-lookup model
  const baseline = words.map((w) => (/[.,!?;:]$/.test(w) ? 0.71 : 0.03 + jitter(w)));
  const mbert = xlmr.map((p) => (p >= 0.5 ? p - 0.05 : p + 0.01));
  return { words, langs, models: { baseline, xlmr, mbert } };
}

// POST /suggest → {next, p_next_other, plain, aware}: a fixed word list per language, switch-aware order from mockPredict
const MOCK_WORDS = {
  en: ["the", "and", "really", "because", "so"],
  other: ["그리고", "그래서", "정말", "하지만", "우리"],
};

export async function mockSuggest(pair, text, k = 5) {
  const { words, next_lang } = await mockPredict(pair, text);
  const last = words[words.length - 1];
  const cur = last ? last.lang : "en";
  const tag = (lang) => (lang === "en" ? MOCK_WORDS.en : MOCK_WORDS.other).map((w, i) => ({ w, lang, score: 0.3 / (i + 1) }));
  const plain = tag(cur);
  const aware = next_lang === cur ? plain : tag(next_lang);
  return { next: null, p_next_other: next_lang === cur ? 0.1 : 0.9, plain: plain.slice(0, k), aware: aware.slice(0, k) };
}
