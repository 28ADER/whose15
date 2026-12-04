# Whose 15 minutes?

A web map of Aachen that shows what you can reach on foot in 15 minutes, depending on who you are.

Student project for *Intelligence From the Field*, RWTH Aachen.
Mercedes Palomino García-Ortega, Adrián Arribas Rueda.

## The idea

The 15-minute city says that everything you need in daily life should be within a short walk from home. But a student, an older person and a family with small children walk at different speeds and need different things. So the question is: 15 minutes for whom?

You choose a profile, click on the map, and the page shows which needs are covered within a 15-minute walk, which ones are missing, and how the same point works for the other profiles.

## Our rules

| Profile | Speed | Needs |
|---|---|---|
| Student | 5 km/h | supermarket, pharmacy, university, sport, culture, bus stop |
| Family with children | 4 km/h | supermarket, nursery or school, park or playground, GP or paediatrician, pharmacy, bus stop |
| Older person | 3 km/h | supermarket, GP, pharmacy, park or playground, bus stop, culture |
| No car | 4.5 km/h | supermarket, bus stop, GP, pharmacy, sport, culture |

Walking time = straight-line distance × 1.25 (streets are not straight) ÷ speed. A need is covered if at least one place of that type is within 15 minutes. The rules are in `data/rules.js`, so they are easy to change.

## Where the AI is

1. **Hand labels.** We downloaded every named place in Aachen from OpenStreetMap with overpass-turbo and labelled a sample by hand in a spreadsheet (what each place really is, and how we know it).
2. **Our own model.** A small classifier (character n-grams + logistic regression) trained on those labels. It reads the name of a place, and the OSM tag if there is one, and predicts one of our categories. It is exported to ONNX and runs in the browser with onnxruntime-web ("Try our model" box).
3. **What the model can't do.** For doctors, the name often does not say whether it is a GP or a specialist ("Dr. med. N. Rohn"). There the model is not much better than guessing, so we checked those doctors by hand.

4. **A language model for "Describe yourself".** You write who you are ("I'm 72 and I don't drive") and the page builds a profile (walking speed and needs). By default a small sentence-embedding model (all-MiniLM-L6-v2, about 25 MB, transformers.js) compares the meaning of your words with short example sentences for each need. As an option, a generative LLM (Qwen 2.5 in the browser with WebLLM, or Ollama on your own computer) can do the same and also explain the result of a point in plain words, using only the numbers the map computed. Code in `ai.js`.

Walking distances are simple maths, no AI needed.

## Files

(`training/` has the Python scripts we used to build the dataset and train the model.)

```
index.html            the whole page
ai.js                 the language model part (profile from text, explanations)
data/places.js        the places used on the map (OSM + our labels)
data/rules.js         profiles, speeds and needs
data/busstops.js      bus stops from OpenStreetMap
model/classifier.onnx our trained model
model/model.json      class names and settings of the model
model/features.js     turns a place name into the numbers the model reads
lib/                  Leaflet, MapLibre and onnxruntime-web (local copies)
```

## Run it

The map works by opening `index.html`. The model needs a small web server, because browsers don't load model files from a local folder:

```
python -m http.server
```

then open http://localhost:8000.

## Use Ollama instead of the in-browser model

1. Install Ollama (ollama.com) and run `ollama pull llama3.1:8b`.
2. Close the Ollama app if it is running (tray / menu bar).
3. Start it so that websites may talk to it:
   - Windows (PowerShell): `$env:OLLAMA_ORIGINS="*"; ollama serve`
   - Mac / Linux: `OLLAMA_ORIGINS="*" ollama serve`
4. Keep that window open and choose "Ollama on this computer" on the page.

## Publish on GitHub Pages

1. Create a new public repository on GitHub and upload all the files of this folder.
2. In the repository go to Settings → Pages, choose "Deploy from a branch", branch `main`, folder `/ (root)`.
3. After a minute the page is online at `https://<your-user>.github.io/<repository>/`.

## Still to do

- Bus stops: we only have them for central Aachen (`data/busstops.js`). Outside that area the map says "no data here".
- Finish reviewing the 250 extra labels and train the model again.
- Explain *why* something is missing, using the type of neighbourhood.

## Credits

Map data © OpenStreetMap contributors (ODbL). Basemap: OpenFreeMap.
