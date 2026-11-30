import { mockPredict, mockReplay, mockCompare } from "./mock/mockApi";

// true: fake data from src/mock; false: call the real backend
const USE_MOCK = true;

async function request(path, options) {
  const res = await fetch(path, options);
  if (!res.ok) throw new Error(`${path} failed (${res.status})`);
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