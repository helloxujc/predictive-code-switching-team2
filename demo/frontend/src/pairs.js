export const PAIRS = [
  { code: "en-ar", name: "Arabic" },
  { code: "en-de", name: "German" },
  { code: "en-es", name: "Spanish" },
  { code: "en-fil", name: "Filipino" },
  { code: "en-fr", name: "French" },
  { code: "en-hi", name: "Hindi" },
  { code: "en-ja", name: "Japanese" },
  { code: "en-ko", name: "Korean" },
  { code: "en-ms", name: "Malay" },
  { code: "en-ru", name: "Russian" },
  { code: "en-vi", name: "Vietnamese" },
  { code: "en-yue", name: "Cantonese" },
  { code: "en-zh", name: "Mandarin" },
];

// Convert language codes to names, e.g. "es" → "Spanish"，"en" → "English"
export function langName(code) {
  if (code === "en") return "English";
  const pair = PAIRS.find((p) => p.code === `en-${code}`);
  return pair ? pair.name : code;
}