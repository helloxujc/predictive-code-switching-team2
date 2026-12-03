import { mockPredict, mockReplay, mockCompare, mockSuggest } from "./mock/mockApi";

// Real backend by default; `VITE_USE_MOCK=true npm run dev` uses the fake data in src/mock instead
const USE_MOCK = import.meta.env.VITE_USE_MOCK === "true";

async function request(path, options) {
  const res = await fetch(path, options);
  if (!res.ok) {
    // FastAPI puts the reason in `detail`, e.g. "en-es is not available in this demo: ... trained on en-ko only"
    const body = await res.json().catch(() => null);
    const detail = typeof body?.detail === "string" ? body.detail : `${path} failed (${res.status})`;
    throw new Error(detail);
  }
  return res.json();
}

function postJson(path, body) {
  return request(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

export function predict(pair, text) {
  if (USE_MOCK) return mockPredict(pair, text);
  return postJson("/predict", { pair, text });
}

export function replay(pair) {
  if (USE_MOCK) return mockReplay(pair);
  return request(`/replay/${pair}`);
}

export function compare(pair, text) {
  if (USE_MOCK) return mockCompare(pair, text);
  return postJson("/compare", { pair, text });
}

// POST /suggest → {next, p_next_other, plain:[{w, lang, score}], aware:[{w, lang, score}]}
export function suggest(pair, text, k = 5) {
  if (USE_MOCK) return mockSuggest(pair, text, k);
  return postJson("/suggest", { pair, text, k });
}
