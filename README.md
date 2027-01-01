# Whose 15 minutes?

A web map of Aachen that shows what you can reach in 15 minutes on foot, depending on who you are.

Live site: https://28ader.github.io/whose15/whose15/
Student project for *Intelligence From the Field* (WS 2026/27), RWTH Aachen.
Mercedes Palomino García-Ortega, Adrián Arribas Rueda.

## 1. What the project is about

The 15-minute city says that everything you need in daily life (shops, a doctor, school, green space) should be a short walk from home. But "15 minutes" is not the same distance for everyone. A student walks about 1 km in 15 minutes, an older person about 600 m. They also need different places. So our question is: whose 15 minutes?

The map covers supermarkets, bakeries, pharmacies, family doctors and paediatricians, schools and nurseries, parks and playgrounds, sport, culture, the university, bus stops, post offices and parcel points, and places to eat out.

You describe yourself in one sentence ("I'm 74, I have a dog and I don't drive"). The page turns that into a profile: walking pace, needs, likes and dislikes. Then you tap a point on the map and see which of your needs are within 15 minutes, which are missing, and how the same point works for other people.

The page is in English, Spanish and German.

## 2. How to run it

Online: open the link above.

Locally: the page is plain HTML and JavaScript, there is nothing to install. Because browsers do not load model files from a local folder, start a small web server in the `whose15` folder:

```
cd whose15
python -m http.server
```

Then open http://localhost:8000. The map background (OpenFreeMap), the address search (Nominatim) and the language models (Hugging Face) are loaded from the internet.

Optional, to use a large language model on your own computer: install [Ollama](https://ollama.com), run `ollama pull llama3.1:8b`, then start it with `OLLAMA_ORIGINS="*" ollama serve` (Windows PowerShell: `$env:OLLAMA_ORIGINS="*"; ollama serve`) and choose "Ollama on this computer" under "How the AI works".

## 3. Existing AI models we use

| Model | What it does here | Size | Where it runs |
|---|---|---|---|
| [all-MiniLM-L6-v2](https://huggingface.co/Xenova/all-MiniLM-L6-v2) | reads English self-descriptions | about 25 MB | in the browser (transformers.js) |
| [paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/Xenova/paraphrase-multilingual-MiniLM-L12-v2) | reads Spanish and German self-descriptions | about 118 MB, loaded only when needed | in the browser |
| Qwen 2.5 (0.5B / 1.5B), optional | reads the description and writes an explanation of a place | 0.3 to 1 GB | in the browser (WebLLM, needs WebGPU) |
| Llama 3.1 8B, optional | the same, on the user's own computer | about 5 GB | Ollama |

All of them are open models. Nothing is sent to a company server.

## 4. The model we trained ourselves

OpenStreetMap often tags a place only as `amenity=doctors`, without saying if it is a family doctor or a specialist, and some places are tagged wrongly (in our tests a petrol station and a gift shop showed up as "supermarkets"). Our model reads the *name* of a place and decides what it is.

We downloaded all named places in Aachen from OpenStreetMap with overpass-turbo (about 4,800). We wrote our own rules for what counts as each category and labelled places by hand in a spreadsheet: first 50 carefully, then 250 more (the model is trained on all 300), checking each one (for example: "Hausarztpraxis" means family doctor; a physiotherapist is not a doctor; a butcher is not a full daily shop). Doctors without a specialty were the hardest part.

The model turns a place into numbers: all groups of 2 to 4 letters of its name, its OpenStreetMap tag, its speciality and, since version 3, its website and e-mail domain, description and operator, hashed into 32,768 slots. A doctor called "Dr. Weber" says nothing, but a website like "hausarzt-weber" does. `training/train3.py` (with `--more training/labels_round3_100.xlsx` for the third round) trains a logistic regression (scikit-learn) and exports it to ONNX. Our own labels count three times as much as the category OpenStreetMap gives. The model also learns from the name alone, so the box on the page works with just a name. The same features are computed in the browser by `model/features.js`, and the model runs with onnxruntime-web. (`train2.py` is the earlier version.)

We labelled in three rounds: 83 places first, then 250, then the 100 places where the model was least sure (82 of them doctors; Claude proposed each label with a source, such as the OSM speciality, the practice's website or a doctors' directory, and we checked them). We measure the model in two ways.

| | Version 2 | Version 3 | Version 3 + round 3 |
|---|---|---|---|
| The 83 places we labelled first (kept apart for testing) | 76 % | 78 % | 76 % |
| Doctors without a speciality among them (41) | 51 % | 61 % | 56 % |
| Cross-validation over our 333 labels of rounds 1 and 2 | – | 88.7 % | 90.4 % |
| Doctors in that cross-validation (76) | – | 71 % | 78.5 % |

Simple keyword rules get 46 % on the 83 places. The 83 are small and hard (half of them doctors), so one or two places move the number by 2–3 points; the cross-validation, with the same 15 train/test splits for both models, is the fairer comparison, and there round 3 helps, above all with doctors. In round 3 the model was wrong about only 3 of the 82 doctors; the other mistakes were street names with no tag. All 71 family doctors and paediatricians on the map are now checked by hand.

We also compared our model with a general language model, as we had planned. We gave Qwen 2.5 (0.5B, the small model the page can use) the same 83 places with the same information our model gets from OpenStreetMap: name, tag and speciality, plus a short description of each category. It ran in the browser on a laptop CPU. The bigger 1.5B version did not fit in the browser's memory on our laptop.

| | Our model (name, tag, speciality) | Qwen 2.5 0.5B |
|---|---|---|
| The 83 test places | 72 % | 29 % (41 % if we also accept clear synonyms like "theater" or "dentist") |
| Doctors without a speciality (41) | 49 % | 2 % (7 % with synonyms) |
| Time per place | under 1 ms | about 12 s |
| Download | 1.8 MB | about 400 MB |

(With the website and e-mail domain, which the language model did not get, our model reaches the 76 % in the table above.) For almost every doctor the language model just answered "medicine": it does not know which names in Aachen belong to family doctors, and it has no way to learn it from our labels. It did well where the OpenStreetMap tag already says everything (pharmacies, schools, parks, the university). A bigger model such as Llama 3.1 8B would probably do better, but it needs about 5 GB and a computer with Ollama (`training/ollama_clasificar.py`). The test is in `training/llm_compare.js`, the answers in `training/results_llm_qwen05.csv`.

On the page, every place in the results shows what our model thinks of it, for example "our model: pharmacy 99 %", or "checked by hand". The box "Try our classifier" lets you type any name and see the model's guess. `training/predict_places3.py` stores the model's guess for every place in `data/places.js`, using everything we know about the place from OpenStreetMap.

## 5. How it works

1. You describe yourself. Two layers read your sentence (`understand.js`, `ai.js`):
   - word rules in English, Spanish and German find clear things: your age, "wheelchair", "no car", "kids", "dog", and likes and dislikes ("I play tennis", "mag keine Pizza");
   - the language model compares each part of your sentence with short example sentences for every need ("I take pills every day", "I have a dog"…) and adds needs whose meaning is close.

   The card "What I understood" shows every result and why: "you wrote «dog»", or "the language model read «voy mucho al médico» as close to 'I see my doctor regularly'". You can remove anything that is wrong. Things the map has no data for (gluten-free food, padel, slopes…) are listed instead of being ignored.
2. Walking time. Straight-line distance × 1.25 (streets are not straight), divided by your pace. A need is covered if the nearest matching place is 15 minutes or less. Pace and needs can be changed by hand; there is also a bike mode (15 km/h).
3. On foot + bus. From the AVV timetable (GTFS, CC0) we built `data/transit.js` with `training/build_transit.py`: for a normal Tuesday between 9:00 and 12:00, every stop in Aachen and the stops you can reach from it on one bus or train without changing. For each pair we keep the average wait (half the time between departures) and the usual ride time. A need is covered by bus if walk to the stop + wait + ride + walk from the stop is 15 minutes or less. The result shows the line and each part of the trip, for example "Bus 51 / 11: 3 min walk to Waldfriedhof, ~3 min wait, 7 min to Burtscheid, 1 min walk".
4. The map. A grid of points over Aachen; for each point we count how many of your needs are covered. The blue "clouds" (a heatmap drawn with MapLibre) are stronger where more is covered.
5. A point. Tap the map or search an address. You get the score (for example 3/6), the nearest place for each need, what is missing, and the same point for the other profiles. "Explain in words" writes a short summary; with the optional large model, the summary is written by the model using only these numbers.

6. Where would I live best? The button under your needs gives every point of the grid a score for you and adds the scores up by neighbourhood. Every need counts once; what you said yourself (or added by hand) counts double, and closer is a bit better than just inside 15 minutes. If your sentence says what kind of place you like, that counts too: "nature" adds how much green is within 400 m (forest, meadows, big parks, from OpenStreetMap, `data/green.js`), "quiet" or "lively" adds how many cafés, restaurants and cultural places are around. The map outlines the best 12 % of Aachen for you and lists the five best neighbourhoods (names from OpenStreetMap, `data/barrios.js`).
7. Lines along the streets. For a bus trip, the walk to the stop, the ride and the walk at the end are drawn along real streets with the OSRM servers of openstreetmap.de. The bus ride is the lime line. It follows the road network, which is close to the real bus route but not the same. The minutes are still calculated as described above.

Profiles, speeds and needs are in `whose15/data/rules.js`.

## 6. Limitations and roadmap

What we learned from testing with 10 people (ages 16 to 74):

- Fixed after the tests: the page only understood English (now Spanish and German too); on phones the result was hidden far below the map (now a sheet over the map); the pace was guessed as "slow" without any reason (now normal unless you say otherwise); "mag keine Pizza" was read as "likes pizza"; some places were wrongly called supermarkets; "15 min" could show in red; red and green alone were hard to read for a colour-blind tester (now also ✓ and ✕).
- Still missing:
  - Distances are straight lines. Slopes, stairs, kerbs and step-free access are not included, which matters a lot for wheelchair users.
  - Opening hours are not included (a pharmacy closed at night does not help a nurse on night shift).
  - The bus mode uses one time of day (Tuesday morning) and no changes between lines. Evenings, Sundays and trips with a change are not included. What it showed: in Aachen the bus adds little inside 15 minutes, because walking to the stop and waiting already take half of the time. Across the map, the share of covered needs grows only by about 2 to 3 points (for example 55 % to 57 % for a person without a car), but at some edges, like the south of Burtscheid, it turns 1 of 6 into 6 of 6.
  - Only one person at a time. Several testers asked for two people (for example a carer and her mother) or for two or three daily places.
  - The bus stops shown on the map come from OpenStreetMap and stop a little before the southern edge of the map, so some outer points show no stop even if there is one.
  - The neighbourhood names are points, so borders between neighbourhoods are approximate. We do not explain *why* a neighbourhood lacks something (for example a 1960s estate planned around the car); that is discussed in our essay, not on the page.

## Files

```
whose15/index.html             the page (map, panels, results)
whose15/strings.js             all texts in English, Spanish and German
whose15/understand.js          word rules that read a self-description
whose15/ai.js                  language models (embeddings, optional LLM)
whose15/data/places.js         places from OpenStreetMap + our labels + our model's guess
whose15/data/busstops.js       bus stops from OpenStreetMap
whose15/data/barrios.js        neighbourhood names (OpenStreetMap)
whose15/data/green.js          share of green around each grid point (OpenStreetMap)
whose15/data/transit.js        bus and train trips from the AVV timetable (built by training/build_transit.py)
whose15/data/rules.js          profiles, speeds and needs
whose15/model/                 our trained classifier (ONNX) and its features
whose15/training/              scripts: dataset, features, training, predictions, comparison with a language model
whose15/lib/                   Leaflet, MapLibre GL and onnxruntime-web (local copies)
```

## Credits and licence

Map data © OpenStreetMap contributors, licensed under the ODbL. Basemap: OpenFreeMap. Address search: Nominatim. Timetables: Aachener Verkehrsverbund (AVV), open data, CC0. Street routes: OSRM at routing.openstreetmap.de (FOSSGIS).
Libraries: Leaflet (BSD-2), MapLibre GL JS (BSD-3), onnxruntime-web (MIT), transformers.js (Apache-2.0), WebLLM (Apache-2.0).
Code assistance: most of the code was written with an AI coding assistant (Claude); the idea, the rules, the hand labels, the tests and the design decisions are ours.
