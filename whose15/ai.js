// The language part of the page: "describe yourself" becomes a walking profile.
//
// Two layers work together, and the page shows which one found what:
//  1. Word rules (understand.js), in English, Spanish and German. Fast and easy to check.
//  2. A small sentence-embedding model that runs in the browser (transformers.js). It compares the
//     meaning of each part of your sentence with short example sentences for every need.
//     English text: all-MiniLM-L6-v2 (about 25 MB). Spanish or German text: a multilingual model
//     (paraphrase-multilingual-MiniLM-L12-v2, about 118 MB, loaded only when needed).
// Optional: a generative LLM (Qwen 2.5 in the browser with WebLLM, or Ollama on your computer).

const EMBED_MODELS = { en: "Xenova/all-MiniLM-L6-v2", multi: "Xenova/paraphrase-multilingual-MiniLM-L12-v2" };
const MODEL_SIZE = { en: "25 MB", multi: "118 MB" };
const WEBLLM_MODELS = ["Qwen2.5-1.5B-Instruct-q4f16_1-MLC", "Qwen2.5-0.5B-Instruct-q4f16_1-MLC"];
const OLLAMA_URL = "http://localhost:11434/api/chat";
const OLLAMA_MODEL = "llama3.1:8b";

const T = (k, v) => (window.App && window.App.t ? window.App.t(k, v) : k);
const status = (t) => { const el = document.getElementById("aiStatus"); if (el) el.textContent = t; };
const engineChoice = () => document.getElementById("engine").value;

// ---------------------------------------------------------------- sentence embeddings
// short example sentences for each need; the model measures how close your words are to them.
// The multilingual model maps Spanish and German sentences close to these English ones.
const NEED_EXAMPLES = {
  pharm: ["I need medicine from the pharmacy", "I take pills every day", "I have a chronic illness"],
  gp: ["I see my doctor regularly", "I need a family doctor nearby", "I have health problems"],
  paed: ["I have a baby", "my children need a paediatrician", "I have small kids"],
  school: ["I have children at school", "my kid goes to kindergarten", "we are a family with children"],
  park: ["I like walking in the park", "my children play outside", "I have a dog", "I need green space"],
  sport: ["I go to the gym", "I do sport", "I like swimming and running", "I play football"],
  culture: ["I read books in the library", "I like theatre and cinema", "I want to meet people", "I feel lonely"],
  uni: ["I am a student", "I study at the university", "I go to lectures"],
  bus: ["I don't have a car", "I take the bus", "I can't drive", "I use public transport"],
  bakery: ["I buy fresh bread every morning", "I need a bakery nearby"],
  post: ["I send parcels and letters", "I often go to the post office"]
};
// calibrated on the sentences of our 10 testers: below these values the models added wrong needs
// ("I go out a lot" -> sport, "bus driver" -> bus stop)
const THRESHOLD = { en: 0.62, multi: 0.65 };

const models = {}; const loading = {};
const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
async function getModel(which, say = status) {
  if (models[which]) return models[which];
  if (!loading[which]) {
    say(T("loadingModel", { size: MODEL_SIZE[which] }));
    loading[which] = (async () => {
      const { pipeline } = await import("https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.5.1");
      const pipe = await pipeline("feature-extraction", EMBED_MODELS[which], { dtype: "q8" });
      const embed = async (arr) => (await pipe(arr, { pooling: "mean", normalize: true })).tolist();
      const anchors = {};
      for (const [k, ex] of Object.entries(NEED_EXAMPLES)) anchors[k] = { ex, vecs: await embed(ex) };
      models[which] = { embed, anchors };
      return models[which];
    })().catch((e) => { loading[which] = null; throw e; });
  }
  return loading[which];
}

// which needs does the model find in the text? returns [{key, score, example, part}]
async function modelNeeds(text, which, say) {
  const m = await getModel(which, say);
  const parts = text.split(/[.,;!?]|\band\b|\bbut\b|\by\b|\bpero\b|\bund\b|\baber\b/i).map((s) => s.trim()).filter((s) => s.length > 2);
  const vecs = await m.embed(parts.length ? parts : [text]);
  const out = [];
  for (const [key, a] of Object.entries(m.anchors)) {
    let best = { score: -1 };
    a.vecs.forEach((av, i) => vecs.forEach((v, j) => { const s = dot(av, v); if (s > best.score) best = { score: s, example: a.ex[i], part: parts[j] || text }; }));
    out.push({ key, ...best });
  }
  return out.filter((n) => n.score > THRESHOLD[which]).sort((a, b) => b.score - a.score);
}

// ---------------------------------------------------------------- one reading of the text
const GENERAL = ["pharm", "park", "bus"];
function build(text, rules, found, which) {
  const needs = [{ key: "super", why: { kind: "everyone" } }];
  const has = (k) => needs.some((n) => n.key === k);
  for (const n of rules.needs) if (!has(n.key)) needs.push({ key: n.key, why: { kind: "words", words: n.why } });
  // the model may add up to two needs the rules did not catch
  let added = 0;
  for (const n of found || []) if (!has(n.key) && !(rules.blocked || []).includes(n.key) && added < 2) { needs.push({ key: n.key, why: { kind: "model", part: n.part, example: n.example, score: n.score, model: which } }); added++; }
  if (has("school") && !has("park")) needs.push({ key: "park", why: { kind: "family" } });
  const understood = rules.needs.length + added + rules.prefs.like.length + rules.prefs.dislike.length > 0;
  for (const k of GENERAL) if (needs.length < 4 && !has(k)) needs.push({ key: k, why: { kind: "default" } });
  if (/\b(restaurants?|eat out|comer fuera|essen gehen)\b/i.test(text) && !has("food")) needs.push({ key: "food", why: { kind: "words", words: "eat out" } });
  return { needs: needs.slice(0, 8), pace: rules.pace, paceWhy: rules.paceWhy, caring: rules.caring, prefs: rules.prefs, unknown: rules.unknown, lang: rules.lang, understood, source: found ? which : "rules" };
}

let lastRequest = 0;
async function profileFast(text, say, apply) {
  const rules = window.Understand.parse(text);
  const which = rules.lang === "en" ? "en" : "multi";
  // English: the small model is quick, wait for it. Other languages: show the word rules at once,
  // then add what the bigger multilingual model finds when it has loaded.
  if (which === "en" || models.multi) {
    let found = null;
    try { say(T("reading")); found = await modelNeeds(text, which, say); } catch (e) { console.warn("model", e); }
    return build(text, rules, found, which);
  }
  const first = build(text, rules, null, which);
  modelNeeds(text, which, () => {}).then((found) => {
    if (!found.length) return;
    apply(build(text, rules, found, which), true);
  }).catch((e) => console.warn("multilingual model", e));
  first.refining = true;
  return first;
}

// ---------------------------------------------------------------- optional: generative LLM
let llm = null;
async function getWebLLM() {
  if (llm) return llm;
  if (!navigator.gpu) throw new Error("This browser has no WebGPU. Use Chrome or Edge on a laptop.");
  const webllm = await import("https://esm.run/@mlc-ai/web-llm@0.2.89");
  try { await navigator.storage.persist(); } catch (e) {}
  let free = null;
  try { const est = await navigator.storage.estimate(); free = (est.quota - est.usage) / 1e9; } catch (e) {}
  const appConfig = { ...webllm.prebuiltAppConfig, cacheBackend: "indexeddb" };
  const list = free !== null && free < 1.5 ? WEBLLM_MODELS.slice(1) : WEBLLM_MODELS;
  let lastErr = null;
  for (const model of list) {
    try {
      llm = await webllm.CreateMLCEngine(model, { appConfig, initProgressCallback: (p) => status(`${model.split("-q4")[0]}: ${Math.round((p.progress || 0) * 100)} %`) });
      return llm;
    } catch (e) { lastErr = e; llm = null; }
  }
  throw new Error((lastErr && lastErr.message) || "could not load the model");
}
async function chat(messages, json) {
  if (engineChoice() === "ollama") {
    const r = await fetch(OLLAMA_URL, { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: OLLAMA_MODEL, messages, stream: false, format: json ? "json" : undefined, options: { temperature: 0.2 } })
    }).catch(() => { throw new Error("Ollama is not running on this computer (see README)."); });
    return (await r.json()).message.content;
  }
  const e = await getWebLLM();
  const r = await e.chat.completions.create({ messages, temperature: 0.2, max_tokens: 300, ...(json ? { response_format: { type: "json_object" } } : {}) });
  return r.choices[0].message.content;
}
const PROFILE_PROMPT = `You turn a short description of a person (any language) into a walking profile for a 15-minute-city map.
Answer ONLY with JSON like {"speed_kmh":4.5,"needs":["super","gp"],"like":[],"dislike":[]}.
speed_kmh: adult 4.5, young 5, over 70 or with a pram 3, walking difficulties or wheelchair 2.5. Do not guess a slow pace without a reason.
needs: 3 to 7 keys from: super, pharm, gp, paed, school, park, sport, culture, uni, bus, food, bakery, post (food = eating out).
like/dislike: only from tennis, swimming, football, fitness, yoga, climbing, dance, martial arts, running, basketball, volleyball, horse riding, skate, cycling, italian, turkish, asian, greek, indian, german, burger, mexican, arab, cafe, ice cream, vegan.`;
async function profileLLM(text, say) {
  const rules = window.Understand.parse(text);
  say(T("thinking"));
  const out = await chat([{ role: "system", content: PROFILE_PROMPT }, { role: "user", content: text }], true);
  const j = JSON.parse(out.slice(out.indexOf("{"), out.lastIndexOf("}") + 1));
  const needs = [...new Set(["super", ...(j.needs || [])])].map((key) => ({ key, why: { kind: "llm" } }));
  return { needs, pace: Number(j.speed_kmh) || rules.pace, paceWhy: "llm", caring: rules.caring,
    prefs: { like: j.like || [], dislike: j.dislike || [] }, unknown: rules.unknown, lang: rules.lang, understood: true, source: "llm" };
}

// ---------------------------------------------------------------- shared
const VALID = new Set(["super", "pharm", "gp", "paed", "school", "park", "sport", "culture", "uni", "bus", "food", "bakery", "post"]);
function clean(p) {
  const S = window.App.SPORT_KINDS, F = window.App.FOOD_KINDS, known = (k) => S.includes(k) || F.includes(k);
  let needs = p.needs.filter((n) => VALID.has(n.key));
  const prefs = { like: [...new Set((p.prefs.like || []).filter(known))], dislike: [...new Set((p.prefs.dislike || []).filter(known))] };
  prefs.like = prefs.like.filter((k) => !prefs.dislike.includes(k));
  // a taste in sport or food also adds that need
  if (prefs.like.some((k) => S.includes(k)) && !needs.some((n) => n.key === "sport")) needs.push({ key: "sport", why: { kind: "taste" } });
  if ([...prefs.like, ...prefs.dislike].some((k) => F.includes(k)) && !needs.some((n) => n.key === "food")) needs.push({ key: "food", why: { kind: "taste" } });
  return { custom: true, speed: Math.min(6, Math.max(2.5, p.pace || 4.5)), paceWhy: p.paceWhy, caring: p.caring,
    needs: needs.map((n) => n.key), why: Object.fromEntries(needs.map((n) => [n.key, n.why])),
    prefs, unknown: p.unknown || [], lang: p.lang, understood: p.understood, source: p.source, refining: p.refining };
}

// used by the intro search bar and by the box in the left panel
async function makeProfile(text, say = status) {
  if (!text) { say(T("writeFirst")); return false; }
  const id = ++lastRequest;
  try {
    // a late refinement of an older sentence must not overwrite a newer one
    const apply = (raw, refined) => { if (id !== lastRequest) return; const p = clean(raw); p.text = text; p.refined = !!refined; window.App.addProfile(p); };
    const raw = engineChoice() === "fast" ? await profileFast(text, say, apply) : await profileLLM(text, say);
    apply(raw, false);
    say("");
    return true;
  } catch (e) {
    say(T("failed") + " " + e.message);
    return false;
  }
}
document.getElementById("makeProfile").onclick = () => makeProfile(document.getElementById("desc").value.trim());
document.getElementById("desc").addEventListener("keydown", (e) => { if (e.key === "Enter") document.getElementById("makeProfile").click(); });

const EXPLAIN_PROMPT = `You explain a result of a 15-minute-city map of Aachen to a normal person.
Use ONLY the facts given. Do not invent places, numbers or reasons.
Write 2 or 3 short, plain sentences in the language given as "lang": what is close, what is missing, and what that means in daily life.`;

window.AI = {
  makeProfile,
  hasLLM: () => engineChoice() !== "fast",
  async explain(out, facts) {
    try {
      out.textContent = T("thinking");
      out.textContent = (await chat([{ role: "system", content: EXPLAIN_PROMPT }, { role: "user", content: JSON.stringify(facts) }], false)).trim();
    } catch (e) { out.textContent = T("failed") + " " + e.message; }
  }
};

// load the small English model quietly, so it is ready when someone types
setTimeout(() => { getModel("en", () => {}).catch(() => {}); }, 1200);
