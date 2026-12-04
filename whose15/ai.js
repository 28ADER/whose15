// The language-model part of the page.
//
// "Describe yourself" turns a free-text description into a walking profile.
//  - Default ("Fast"): a small sentence-embedding model (all-MiniLM-L6-v2, about 25 MB) runs in the
//    browser with transformers.js. It compares the meaning of your sentence with short descriptions
//    of each need and of different walking speeds, and picks the closest ones.
//  - Optional: a generative LLM, either Qwen 2.5 in the browser (WebLLM, 300 MB - 1 GB the first time)
//    or Ollama on your own computer. Only these can also "Explain this place" in plain words.

const EMBED_MODEL = "Xenova/all-MiniLM-L6-v2";
const WEBLLM_MODELS = ["Qwen2.5-1.5B-Instruct-q4f16_1-MLC", "Qwen2.5-0.5B-Instruct-q4f16_1-MLC"];
const OLLAMA_URL = "http://localhost:11434/api/chat";
const OLLAMA_MODEL = "llama3.1:8b";

const status = (t) => { document.getElementById("aiStatus").textContent = t; };
const engineChoice = () => document.getElementById("engine").value;

// ---------------------------------------------------------------- fast: sentence embeddings
// short example sentences for each need; the model measures how close your words are to them
const NEED_EXAMPLES = {
  pharm: ["I need medicine from the pharmacy", "I take pills every day", "I have a chronic illness"],
  gp: ["I see my doctor regularly", "I need a family doctor nearby", "I have health problems", "I am old"],
  paed: ["I have a baby", "my children need a paediatrician", "I have small kids"],
  school: ["I have children at school", "my kid goes to kindergarten", "I have small kids", "we are a family"],
  park: ["I like walking in the park", "my children play outside", "I have a dog", "I need green space"],
  sport: ["I go to the gym", "I do sport", "I like swimming and running", "I play football"],
  culture: ["I read books in the library", "I like theatre and cinema", "I want to meet people", "I feel lonely"],
  uni: ["I am a student", "I study at RWTH university", "I go to lectures"],
  bus: ["I don't have a car", "I take the bus", "I can't drive", "I use public transport"]
};
const SPEED_EXAMPLES = [
  [5, ["I am a young student", "I walk fast", "I am fit and young"]],
  [3, ["I am old", "I am over seventy", "I walk slowly", "I push a pram", "I am pregnant"]],
  [2.5, ["I use a wheelchair", "I walk with a cane", "I have difficulty walking", "I use a walker"]]
];
const NEED_LABEL = { pharm: "pharmacy", gp: "doctor", paed: "paediatrician", school: "school", park: "park", sport: "sport", culture: "culture", uni: "university", bus: "bus" };

let embedder = null, anchors = null;
const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);

let embedderPromise = null;
async function getEmbedder(say = status) {
  if (embedder && anchors) return embedder;
  if (embedderPromise) { say("Loading the small language model (only the first time)…"); return embedderPromise; }
  say("Loading the small language model (25 MB, only the first time)…");
  embedderPromise = loadEmbedder().catch((e) => { embedderPromise = null; throw e; });
  return embedderPromise;
}
async function loadEmbedder() {
  const { pipeline } = await import("https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.5.1");
  embedder = await pipeline("feature-extraction", EMBED_MODEL, { dtype: "q8" });
  const embed = async (arr) => (await embedder(arr, { pooling: "mean", normalize: true })).tolist();
  anchors = { needs: {}, speeds: [] };
  for (const [k, ex] of Object.entries(NEED_EXAMPLES)) anchors.needs[k] = await embed(ex);
  for (const [v, ex] of SPEED_EXAMPLES) anchors.speeds.push([v, await embed(ex)]);
  embedder.embed = embed;
  return embedder;
}

async function profileFast(text, say = status) {
  const e = await getEmbedder(say);
  say("Reading your description…");
  // split into short pieces, so "I'm 72 and I have a dog" is read as two ideas
  const parts = text.split(/[.,;!?]|\band\b|\bbut\b|\by\b|\bund\b/i).map((s) => s.trim()).filter((s) => s.length > 2);
  const vecs = await e.embed(parts.length ? parts : [text]);
  const best = (list) => Math.max(...list.flatMap((a) => vecs.map((v) => dot(a, v))));
  const scores = Object.fromEntries(Object.entries(anchors.needs).map(([k, list]) => [k, best(list)]));
  let needs = Object.entries(scores).filter(([, s]) => s > 0.45).sort((a, b) => b[1] - a[1]).map(([k]) => k);
  // nothing clear: use a general set
  if (needs.length < 2) needs = ["gp", "pharm", "park", "bus"];
  needs = ["super", ...needs].slice(0, 7);
  let speed = 4.5, sBest = 0.5;
  for (const [v, list] of anchors.speeds) { const s = best(list); if (s > sBest) { sBest = s; speed = v; } }
  // a number like 72 in the text is a strong hint
  const age = (text.match(/\b([1-9]\d)\b/) || [])[1];
  if (age && +age >= 70) speed = Math.min(speed, 3);
  const top = needs.slice(1, 4).map((k) => NEED_LABEL[k]).join(", ");
  return { label: speed <= 3 ? "slow walker" : "custom", speed_kmh: speed, needs, reason: `Closest needs to your words: ${top}.` };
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
  const models = free !== null && free < 1.5 ? WEBLLM_MODELS.slice(1) : WEBLLM_MODELS;
  let lastErr = null;
  for (const model of models) {
    try {
      llm = await webllm.CreateMLCEngine(model, {
        appConfig,
        initProgressCallback: (p) => status(`Loading ${model.split("-q4")[0]} (only the first time): ${Math.round((p.progress || 0) * 100)} %`)
      });
      return llm;
    } catch (e) { lastErr = e; llm = null; }
  }
  const room = free !== null ? ` The browser only has ${free.toFixed(1)} GB for this page.` : "";
  throw new Error((lastErr && lastErr.message ? lastErr.message : "could not load the model") + "." + room + " Choose the fast option instead.");
}

async function chat(messages, json) {
  if (engineChoice() === "ollama") {
    const r = await fetch(OLLAMA_URL, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: OLLAMA_MODEL, messages, stream: false, format: json ? "json" : undefined, options: { temperature: 0.2 } })
    }).catch(() => { throw new Error("Ollama is not running on this computer (see README)."); });
    return (await r.json()).message.content;
  }
  const e = await getWebLLM();
  const r = await e.chat.completions.create({ messages, temperature: 0.2, max_tokens: 300, ...(json ? { response_format: { type: "json_object" } } : {}) });
  return r.choices[0].message.content;
}

const PROFILE_PROMPT = `You turn a short description of a person into a walking profile for a 15-minute-city map.
Answer ONLY with JSON like {"label":"max 4 words","speed_kmh":4,"needs":["super","gp"],"reason":"one sentence"}.
speed_kmh: adult 4.5, student 5, older person or with a pram 3, walking difficulties 2.5.
needs: 4 to 7 keys from: super, pharm, gp, paed, school, park, sport, culture, uni, bus. Always include super. Include bus if no car.`;

async function profileLLM(text, say = status) {
  say("Thinking…");
  const out = await chat([{ role: "system", content: PROFILE_PROMPT }, { role: "user", content: text }], true);
  return JSON.parse(out.slice(out.indexOf("{"), out.lastIndexOf("}") + 1));
}

// ---------------------------------------------------------------- shared
const VALID = new Set(["super", "pharm", "gp", "paed", "school", "park", "sport", "culture", "uni", "bus"]);
function cleanProfile(p) {
  const needs = [...new Set((p.needs || []).filter((n) => VALID.has(n)))];
  if (!needs.includes("super")) needs.unshift("super");
  const merged = needs.includes("gp") && needs.includes("paed") ? needs.filter((n) => n !== "paed").map((n) => (n === "gp" ? "gp_paed" : n)) : needs;
  const speed = Math.min(6, Math.max(2.5, Number(p.speed_kmh) || 4.5));
  return { name: "You: " + String(p.label || "custom").slice(0, 30), speed, needs: merged.slice(0, 7), reason: String(p.reason || "") };
}

// used by the intro search bar and by the small box in the left panel
async function makeProfile(text, say = status) {
  if (!text) { say("Write a sentence about yourself first."); return false; }
  try {
    const raw = engineChoice() === "fast" ? await profileFast(text, say) : await profileLLM(text, say);
    const p = cleanProfile(raw);
    window.App.addProfile(p);
    status(`${p.reason} Walking speed ${p.speed} km/h.`);
    return true;
  } catch (e) {
    say("It didn't work: " + e.message);
    return false;
  }
}
document.getElementById("makeProfile").onclick = () => makeProfile(document.getElementById("desc").value.trim());
document.getElementById("desc").addEventListener("keydown", (e) => { if (e.key === "Enter") document.getElementById("makeProfile").click(); });

const EXPLAIN_PROMPT = `You explain a result of a 15-minute-city map of Aachen to a normal person.
Use ONLY the facts given. Do not invent places, numbers or reasons.
Write 2 or 3 short, plain sentences in English: what is close, what is missing, and what that means in daily life.`;

window.AI = {
  makeProfile,
  async explain() {
    const out = document.getElementById("explainOut");
    if (!window.LAST) return;
    if (engineChoice() === "fast") {
      out.textContent = "This needs the bigger AI: choose \"Bigger AI\" or \"Ollama\" in the box on the left, then press again.";
      return;
    }
    try {
      out.textContent = "Thinking…";
      out.textContent = (await chat([{ role: "system", content: EXPLAIN_PROMPT }, { role: "user", content: JSON.stringify(window.LAST) }], false)).trim();
    } catch (e) {
      out.textContent = "It didn't work: " + e.message;
    }
  }
};

// start loading the small model quietly, so it is ready when someone types
setTimeout(() => { getEmbedder(() => {}).catch(() => {}); }, 1200);
