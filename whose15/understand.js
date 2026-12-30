// Reads a self-description with plain word rules, in English, Spanish and German.
// It finds: age, walking pace, everyday needs, likes and dislikes, and the words it could not use.
// ai.js adds the small language model on top of this; these rules also work when the model is not loaded.
// Every result carries "why": the words in the text that led to it, so the page can show them.
(function () {
  const lower = (t) => " " + t.toLowerCase().normalize("NFC") + " ";

  // which language is the text in? (simple word count, good enough for one or two sentences)
  const LANG_WORDS = {
    es: /\b(tengo|soy|vivo|años|mis?|hijos?|niños?|me gusta|no me|trabajo|voy|estoy|con|para|una?|el|la|los|las|que|y|pero|mucho|coche|perro|médico)\b/g,
    de: /\b(ich|bin|habe|wohne|jahre|meine?|kinder|kein\w*|nicht|und|aber|gerne|mag|arbeite|mit|der|die|das|ein\w*|auto|hund|arzt)\b/g,
    en: /\b(i|i'm|im|my|have|live|years|old|kids|children|don't|not|and|but|like|love|work|with|the|a|an|car|dog|doctor)\b/g
  };
  function detectLang(text) {
    const t = lower(text);
    const n = Object.fromEntries(Object.entries(LANG_WORDS).map(([k, re]) => [k, (t.match(re) || []).length]));
    if (/[ñ¿¡]|ción\b/.test(t)) n.es += 2;
    if (/[äöüß]/.test(t)) n.de += 2;
    return Object.entries(n).sort((a, b) => b[1] - a[1])[0][0];
  }

  // ---------------------------------------------------------------- needs
  // each rule: [need, regex]. The first word that matches becomes the "why".
  const NEED_RULES = [
    ["school", /\b(kids?|children|child|son|daughter|school(?!\s*friend)|kindergarten|nursery|hijos?|hijas?|niños?|niñas?|crios|colegio|cole|guarder[ií]a|escuela|instituto|kinder|sohn|tochter|schule|kita|grundschule|gymnasium)\b/],
    ["paed", /\b(baby|babies|toddler|newborn|bebés?|bebe|recién nacid[oa]|pediatra|paediatrician|pediatrician|kinderarzt|säugling|kleinkind)\b/],
    ["park", /\b(dog|dogs|park|parks|playground|green|nature|garden|perr[oa]s?|parques?|jard[ií]n|naturaleza|pasear|paseo|hund|hunde|spazier\w*|spielplatz|natur|garten|grün\w*)\b/],
    ["gp", /\b(doctor|gp|physician|chronic|diabet\w*|ill|sick|health problems?|médic[oa]s?|medico|ambulatorio|centro de salud|enferm[oa]|enfermedad|crónic[oa]|arzt|ärztin|hausarzt|krank|chronisch)\b/],
    ["pharm", /\b(pharmacy|chemist|medicine|medication|pills|tablets|farmacia|medicinas?|medicamentos?|pastillas|apotheke|medikament\w*|tabletten)\b/],
    ["uni", /\b(student|students|study|studying|uni|university|college|rwth|faculty|campus|lectures?|erasmus|estudiante|estudio|estudiar|universidad|facultad|carrera|studentin|studiere|studium|hochschule|fakultät)\b/],
    ["sport", /\b(gym|sports?|training|fitness|deportes?|gimnasio|entreno|entrenar|sportlich|trainiere|verein)\b/],
    ["culture", /\b(library|libraries|books|reading|theatre|theater|cinema|museum|concerts?|culture|lonely|live alone|on my own|meet people|biblioteca|libros|leer|teatro|cine|museo|conciertos?|cultura|vivo sol[oa]|estoy sol[oa]|bibliothek|bücher|lesen|kino|konzert\w*|kultur|allein|einsam)\b/],
    ["bus", /\b(no car|don'?t have a car|don'?t drive|can'?t drive|without a car|public transport|take the bus|by bus|bus|buses|sin coche|no tengo coche|no conduzco|no conduce|no tengo carnet|transporte p[uú]blico|autob[uú]s|kein auto|keinen führerschein|fahre kein auto|ohne auto|öpnv|bus)\b/],
    ["bakery", /\b(bakery|bread|rolls|panader[ií]a|pan|bäcker\w*|brötchen|brot)\b/],
    ["post", /\b(post office|parcels?|packages?|letters|correos|paquetes|cartas|post|postamt|pakete?|briefe)\b/],
    ["food", /\b(restaurants?|eat out|eating out|go out to eat|dinner out|takeaway|restaurantes?|comer fuera|cenar fuera|salir a comer|essen gehen|auswärts essen)\b/]
  ];
  // "bus driver" is a job, not a need
  const NOT_A_NEED = { bus: /\b(bus driver|conductor de autob[uú]s|busfahrer\w*)\b/ };

  // ---------------------------------------------------------------- walking pace
  const PACE_RULES = [
    [2.5, /\b(wheelchair|walker|rollator|walking stick|a stick|cane|crutch\w*|silla de ruedas|andador|bast[oó]n|muletas?|rollstuhl|gehstock|krücken?|gehhilfe)\b/],
    [3, /\b(bad knees|knees|slowly|slow|mis rodillas|rodillas|despacio|lento|lenta|knie|langsam)\b/],
    [3.5, /\b(pram|stroller|buggy|pregnant|carrito|cochecito|embarazada|kinderwagen|schwanger)\b/],
    [5, /\b(walk a lot|walk fast|fast walker|fit|run|ando mucho|camino mucho|r[aá]pido|deprisa|en forma|laufe viel|schnell|sportlich)\b/]
  ];
  // the person walks with someone else: then their pace counts
  const CARING = /\b(my (mother|father|mum|mom|dad|grandmother|grandfather|grandma|grandpa)|i look after|i care for|mi (madre|padre|abuel[oa])|cuido (a|de)|meine? (mutter|vater|oma|opa)|pflege)\b/;

  // the person's own age: "I'm 72", "tengo 74 años", "ich bin 52". A bare "3 y 6 años" next to
  // "kids" is the children's age, not the writer's.
  function findAge(t) {
    const own = t.match(/\b(?:i'?m|i am|age|aged|soy|tengo|ich bin|bin)\s+(\d{1,2})\b/);
    if (own) return +own[1];
    const kids = /\b(kids?|children|child|son|daughter|hijos?|hijas?|niños?|niñas?|kinder|sohn|tochter|baby|bebé)\b/.test(t);
    for (const m of t.matchAll(/\b(\d{1,2})\s*(years?|yrs|y\.?o\.?|años|jahre|jährig\w*)\b/g)) if (!kids || +m[1] >= 18) return +m[1];
    if (!kids) { const m = t.match(/\b([2-9]\d)\b/); if (m) return +m[1]; }
    return null;
  }

  // ---------------------------------------------------------------- likes and dislikes
  // kinds the map knows (they come from OpenStreetMap tags); words in three languages
  const KIND_WORDS = {
    tennis: ["tennis", "tenis", "squash"], swimming: ["swim", "pool", "schwimm", "natación", "nadar", "piscina"],
    football: ["football", "soccer", "fußball", "fussball", "fútbol", "futbol"],
    fitness: ["gym", "fitness", "workout", "weights", "crossfit", "gimnasio", "pesas"],
    yoga: ["yoga", "pilates"], climbing: ["climb", "boulder", "kletter", "escalada", "escalar"],
    dance: ["danc", "tanz", "baile", "bailar"], "martial arts": ["boxing", "boxeo", "karate", "judo", "martial", "kickbox", "taekwondo"],
    running: ["running", "jogging", "athletics", "correr", "atletismo", "laufen", "joggen"],
    basketball: ["basketball", "baloncesto", "basket"], volleyball: ["volleyball", "voleibol", "volley"],
    "horse riding": ["horse", "riding", "reiten", "equitación", "caballo"], skate: ["skate"],
    cycling: ["cycling", "biking", "ciclismo", "radfahren"],
    italian: ["italian", "pizza", "pasta", "italian", "italiana", "italiano", "italienisch"],
    turkish: ["turkish", "kebab", "döner", "doner", "turca", "turco", "türkisch"],
    asian: ["asian", "chinese", "sushi", "japanese", "thai", "vietnamese", "korean", "ramen", "china", "chino", "japonesa", "asiática", "asiatisch", "chinesisch"],
    greek: ["greek", "gyros", "griega", "griego", "griechisch"], indian: ["indian", "curry", "india", "indio", "indisch"],
    german: ["german food", "schnitzel", "comida alemana", "deutsche küche"], burger: ["burger", "hamburguesa"],
    mexican: ["mexican", "taco", "burrito", "mexicana", "mexicano", "mexikanisch"],
    arab: ["arab", "lebanese", "falafel", "árabe", "libanesa", "arabisch"], cafe: ["coffee", "café", "cafe", "cake", "kaffee", "kuchen"],
    "ice cream": ["ice cream", "gelato", "helado", "eis "], vegan: ["vegan", "vegetarian", "veggie", "vegana", "vegano", "vegetarian"]
  };
  // words that turn the next taste into a dislike
  const NEG = /\b(don'?t|do not|doesn'?t|not|no|never|hate|dislike|avoid|can'?t stand|can'?t eat|allergic|nada de|nunca|odio|ni|tampoco|sin|nicht|kein\w*|nie|niemals|hasse|allergisch)\b/;
  // things people ask for that the map has no data on: it should say so instead of ignoring them
  const NO_DATA = [
    [/\b(gluten|coeliac|celiac|celíac[oa]|cel[ií]aca|zöliakie|glutenfrei)\b/, "gluten-free food"],
    [/\b(halal)\b/, "halal food"], [/\b(kosher)\b/, "kosher food"],
    [/\b(lactose|lactosa|laktose)\b/, "lactose-free food"],
    [/\b(padel|pádel)\b/, "padel"], [/\b(petanca|petanque|pétanque|boule|boccia)\b/, "petanque"],
    [/\b(bars?|pubs?|nightlife|go out a lot|salir de fiesta|fiesta|kneipe\w*)\b/, "bars and nightlife"],
    [/\b(bike|bicycle|cycle to|bici|bicicleta|fahrrad|rad)\b/, "cycling (try the bike mode)"],
    [/\b(stairs|slopes?|hills?|escaleras|cuestas?|treppen|steigung)\b/, "slopes and stairs"],
    [/\b(shift|shifts|night shift|turnos|schicht\w*)\b/, "opening hours at night"],
    [/\b(wheelchair access|accesible|barrierefrei)\b/, "step-free access"]
  ];
  // taste words after "I like / me gusta / ich mag": if none of the kinds matches, it was not understood
  const TASTE = /\b(?:i (?:really )?(?:like|love|enjoy|play|do|practise|practice)|i'?m into|me (?:gusta|gustan|encanta|encantan)|juego al?|practico|hago|ich (?:mag|liebe|spiele|mache)|gerne)\s+([a-záéíóúñüöäß ]{3,30})/g;

  function prefs(text) {
    const t = lower(text);
    const like = new Set(), dislike = new Set();
    // read idea by idea: sentences, "but", "y/and/und" and commas.
    // A piece without its own subject ("…, pasta or kebab") keeps the yes/no of the piece before it.
    for (const sentence of t.split(/[.;!?]|\bbut\b|\bpero\b|\baber\b|\bsondern\b/)) {
      let carryNeg = false;
      for (const piece of sentence.split(/,|\band\b|\by\b|\bund\b|\be\b/)) {
        const ownSubject = /\b(i|i'm|im|we|my|me|ich|yo|mi|mir|wir)\b/.test(piece);
        const negAt = piece.search(NEG);
        const postNeg = /\bno\s*$|\bnicht\s*$|\bnein\s*$/.test(piece.trim()); // "sushi no", "Sushi nicht"
        let found = false;
        for (const [kind, words] of Object.entries(KIND_WORDS)) {
          const pos = Math.min(...words.map((w) => { const i = piece.indexOf(w); return i < 0 ? Infinity : i; }));
          if (!isFinite(pos)) continue;
          found = true;
          let neg = postNeg || (negAt >= 0 && negAt < pos) || (negAt < 0 && !ownSubject && carryNeg);
          if (kind === "vegan" && neg && /\bsin\b|\bwithout\b|\bohne\b/.test(piece)) neg = false; // "sin carne" style
          if (neg) dislike.add(kind); else like.add(kind);
        }
        carryNeg = negAt >= 0 || postNeg ? true : (ownSubject ? false : carryNeg);
        if (!found && /\bno\s*$/.test(piece.trim())) carryNeg = true;
      }
    }
    for (const k of dislike) like.delete(k);
    return { like: [...like], dislike: [...dislike] };
  }

  function notUnderstood(text, used) {
    const t = lower(text), out = [];
    for (const [re, label] of NO_DATA) if (re.test(t)) out.push(label);
    // "I like X" where X is no kind we know
    for (const m of t.matchAll(TASTE)) {
      const phrase = m[1].split(/\b(and|y|und|but|pero|aber|because|porque|weil)\b/)[0].trim();
      const hit = Object.values(KIND_WORDS).some((ws) => ws.some((w) => phrase.includes(w)));
      const words = phrase.split(/\s+/).filter((w) => !/^(the|a|an|el|la|los|las|un|una|der|die|das|ein|eine|al|a|to|mucho|muy|very|much|sehr|gern|gerne|playing|jugar|spielen|ir|go|going)$/.test(w));
      const covered = NO_DATA.some(([re]) => re.test(" " + phrase + " "));
      if (!hit && !covered && words.length && !used.some((u) => phrase.includes(u))) out.push(words.slice(0, 3).join(" "));
    }
    return [...new Set(out)];
  }

  // ---------------------------------------------------------------- the whole reading
  function parse(text) {
    const t = lower(text);
    const lang = detectLang(text);
    const age = findAge(t);
    const needs = []; // [{key, why}]
    const blocked = []; // needs the language model must not add either
    const add = (key, why) => { if (!needs.some((n) => n.key === key)) needs.push({ key, why }); };
    for (const [key, re] of NEED_RULES) {
      const m = t.match(re);
      if (NOT_A_NEED[key] && NOT_A_NEED[key].test(t)) blocked.push(key);
      if (m && !(NOT_A_NEED[key] && NOT_A_NEED[key].test(t) && !t.replace(NOT_A_NEED[key], "").match(re))) add(key, m[1] || m[0]);
    }
    // small children: a paediatrician too
    const young = t.match(/\b[0-6]\s*(?:(?:and|y|und|,)\s*\d{1,2}\s*)?(?:years?|años|jahre)\b/);
    if (needs.some((n) => n.key === "school") && young) add("paed", young[0].trim());
    if (age !== null && age < 18) { const i = needs.findIndex((n) => n.key === "uni"); if (i >= 0 && !/\b(rwth|university|universidad|uni)\b/.test(t)) needs.splice(i, 1); if (!/\b(rwth|university|universidad|uni)\b/.test(t)) blocked.push("uni"); add("school", String(age)); }
    if (age !== null && age >= 70) { add("gp", String(age)); add("pharm", String(age)); }

    // pace: rules first, then age, otherwise a normal adult pace
    let pace = 4.5, paceWhy = "";
    for (const [v, re] of PACE_RULES) { const m = t.match(re); if (m) { pace = v; paceWhy = m[1] || m[0]; break; } }
    if (!paceWhy && age !== null) {
      if (age >= 70) { pace = 3; paceWhy = String(age); }
      else if (age >= 60) { pace = 4; paceWhy = String(age); }
      else if (age <= 25) { pace = 5; paceWhy = String(age); }
    }
    if (!paceWhy && needs.some((n) => n.key === "uni")) { pace = 5; paceWhy = needs.find((n) => n.key === "uni").why; }
    // older but active: "ando mucho"
    const active = t.match(/\b(walk a lot|ando mucho|camino mucho|laufe viel|an hour a day|una hora al d[ií]a)\b/);
    if (age !== null && age >= 65 && active) { pace = 4.5; paceWhy = active[1]; }
    const caring = CARING.test(t);

    const p = prefs(text);
    const used = needs.map((n) => n.why);
    return { lang, age, needs, blocked, pace, paceWhy, caring, prefs: p, unknown: notUnderstood(text, used) };
  }

  const api = { parse, detectLang, prefs, KIND_WORDS };
  if (typeof window !== "undefined") window.Understand = api;
  if (typeof module !== "undefined") module.exports = api;
})();
