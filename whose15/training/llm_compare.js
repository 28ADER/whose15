// Compare a general language model with our classifier on the same 83 test places.
// Paste into the browser console on the live page (or any page). Uses transformers.js on the CPU,
// because on our laptop the WebGPU version gave broken answers. Results end up in window.RESULT.
const SYS = `You sort places in Aachen (Germany) into categories for a 15-minute-city map. Answer with exactly one category name from this list and nothing else:
supermarket, family doctor, paediatrician, other health, pharmacy, school or nursery, park or playground, sport, culture and leisure, university, not useful.
family doctor = Hausarzt / Allgemeinmedizin / general practitioner (also internists working as GPs).
other health = specialists, dentists, psychotherapists, physiotherapists, clinics, medical centres (MVZ), Heilpraktiker.
culture and leisure = cafés, pubs, theatres, community centres, libraries.
not useful = anything that does not cover one of the daily needs above (shops that are not supermarkets, petrol stations, offices, butchers, drugstores, care homes, karting...).`;
const places = await fetch("https://raw.githubusercontent.com/28ADER/whose15/main/whose15/training/test_places83.json").then(r => r.json());
const T = await import("https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.5.1");
const gen = await T.pipeline("text-generation", "onnx-community/Qwen2.5-0.5B-Instruct", { device: "wasm", dtype: "q4" });
window.RESULT = [];
const t0 = performance.now();
for (const p of places) {
  const o = await gen([{ role: "system", content: SYS }, { role: "user",
    content: `Which category is this place?\nName: ${p.name}\nOpenStreetMap tag: ${p.tag}\nSpeciality: ${p.spec || "none"}\nReply with the category name only.` }],
    { max_new_tokens: 8, do_sample: false });
  RESULT.push([p.name, p.label, o[0].generated_text.at(-1).content]);
}
console.log("seconds per place:", (performance.now() - t0) / 1000 / places.length);
