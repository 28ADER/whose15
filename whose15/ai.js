// The language-model part of the page.
// Two jobs: (1) turn a free-text description of a person into a profile,
// (2) explain the result of a clicked point in plain words, using only the numbers the map computed.
// It runs either in the browser (WebLLM, model downloaded once from Hugging Face)
// or on a local Ollama server.

const WEBLLM_MODEL = "Qwen2.5-1.5B-Instruct-q4f16_1-MLC";
const OLLAMA_URL = "http://localhost:11434/api/chat";
const OLLAMA_MODEL = "llama3.1:8b";

const NEEDS = {
  super: "supermarket", pharm: "pharmacy", gp: "GP (family doctor)", paed: "paediatrician",
  school: "nursery or school", park: "park or playground", sport: "sport", culture: "library, theatre or community centre",
  uni: "university", bus: "bus stop"
};

const status = (t) => { document.getElementById("aiStatus").textContent = t; };
let engine = null;

async function getWebLLM() {
  if (engine) return engine;
  if (!navigator.gpu) throw new Error("This browser has no WebGPU. Use Chrome or Edge on a laptop, or choose Ollama.");
  const webllm = await import("https://esm.run/@mlc-ai/web-llm@0.2.89");
  engine = await webllm.CreateMLCEngine(WEBLLM_MODEL, {
    initProgressCallback: (p) => status(`Loading the model (only the first time): ${Math.round((p.progress || 0) * 100)} %`)
  });
  return engine;
}

async function chat(messages, json) {
  const which = document.getElementById("engine").value;
  if (which === "ollama") {
    const r = await fetch(OLLAMA_URL, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: OLLAMA_MODEL, messages, stream: false, format: json ? "json" : undefined, options: { temperature: 0.2 } })
    }).catch(() => { throw new Error("Ollama is not reachable. Start it with OLLAMA_ORIGINS=* ollama serve"); });
    return (await r.json()).message.content;
  }
  const e = await getWebLLM();
  const r = await e.chat.completions.create({
    messages, temperature: 0.2, max_tokens: 300,
    ...(json ? { response_format: { type: "json_object" } } : {})
  });
  return r.choices[0].message.content;
}

// ---------- 1. description -> profile ----------
const PROFILE_PROMPT = `You turn a short description of a person into a walking profile for a 15-minute-city map of Aachen.
Answer ONLY with JSON like:
{"label":"short name, max 4 words","speed_kmh":4,"needs":["super","gp"],"reason":"one sentence"}
speed_kmh: normal adult 4.5, student 5, older person or with a pram 3, with walking difficulties 2.5.
needs: choose 4 to 7 keys from this list, only the ones that matter for this person:
${Object.entries(NEEDS).map(([k, v]) => `${k} = ${v}`).join("\n")}
Always include "super". Include "bus" if the person has no car.`;

function cleanProfile(p) {
  const needs = [...new Set((p.needs || []).filter((n) => n in NEEDS))];
  if (!needs.includes("super")) needs.unshift("super");
  // the map treats "GP or paediatrician" as one need
  const merged = needs.includes("gp") && needs.includes("paed") ? needs.filter((n) => n !== "paed").map((n) => (n === "gp" ? "gp_paed" : n)) : needs;
  const speed = Math.min(6, Math.max(2.5, Number(p.speed_kmh) || 4.5));
  return { name: "You: " + String(p.label || "custom").slice(0, 30), speed, needs: merged.slice(0, 7), reason: String(p.reason || "") };
}

document.getElementById("makeProfile").onclick = async () => {
  const text = document.getElementById("desc").value.trim();
  if (!text) { status("Write a sentence about yourself first."); return; }
  try {
    status("Thinking…");
    const out = await chat([{ role: "system", content: PROFILE_PROMPT }, { role: "user", content: text }], true);
    const p = cleanProfile(JSON.parse(out.slice(out.indexOf("{"), out.lastIndexOf("}") + 1)));
    window.App.addProfile(p);
    status(`${p.reason} Speed ${p.speed} km/h. Now click on the map.`);
  } catch (e) {
    status("It didn't work: " + e.message);
  }
};

// ---------- 2. explain the clicked place ----------
const EXPLAIN_PROMPT = `You explain a result of a 15-minute-city map of Aachen to a normal person.
Use ONLY the facts given. Do not invent places, numbers or reasons.
Write 2 or 3 short, plain sentences in English: what is close, what is missing, and what that means for this person in daily life.`;

window.AI = {
  async explain() {
    const out = document.getElementById("explainOut");
    if (!window.LAST) return;
    try {
      out.textContent = "Thinking…";
      const text = await chat([
        { role: "system", content: EXPLAIN_PROMPT },
        { role: "user", content: JSON.stringify(window.LAST) }
      ], false);
      out.textContent = text.trim();
    } catch (e) {
      out.textContent = "It didn't work: " + e.message;
    }
  }
};
