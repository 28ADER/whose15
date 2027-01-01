"""Adds our classifier's opinion (version 3) to every place in data/places.js.

The page shows it as "our model: pharmacy 92 %". When we find the place in the OpenStreetMap export,
the model reads everything it was trained on (name, tag, speciality, website, description...);
otherwise only the name.

Run from the whose15 folder:  python training/predict_places3.py export1.json [export2.json ...]
"""
import json, sys
import numpy as np, onnxruntime as ort
sys.path.insert(0, 'training')
from train3 import text_of, extra_of, mat

CLASS_KEY = {'Cultura y ocio': 'culture', 'Deporte': 'sport', 'Farmacia': 'pharm', 'Guardería o colegio': 'school',
             'Médico de cabecera': 'gp', 'No sirve': 'none', 'Otro médico o salud': 'health', 'Parque o zona de juegos': 'park',
             'Pediatra': 'paed', 'Supermercado': 'super', 'Universidad': 'uni'}
TAG_KEYS = ('amenity', 'shop', 'healthcare', 'leisure', 'office', 'tourism', 'club', 'sport')

def main_tag(t):
    for k in TAG_KEYS:
        if k in t: return f'{k}={t[k]}'
    return ''

# OSM elements by name, to find each place of the map again
by_name = {}
for f in sys.argv[1:]:
    for e in json.load(open(f))['elements']:
        t = e.get('tags', {}); la = e.get('lat') or (e.get('center') or {}).get('lat'); lo = e.get('lon') or (e.get('center') or {}).get('lon')
        if t.get('name') and la: by_name.setdefault(t['name'], []).append((la, lo, t))

meta = json.load(open('model/model.json')); sess = ort.InferenceSession('model/classifier.onnx')
src = open('data/places.js').read()
places = json.loads(src[src.index('window.PLACES=') + 14:].rstrip().rstrip(';'))
texts, found = [], 0
for p in places:
    hit = None
    for la, lo, t in by_name.get(p[2], []):
        if abs(la - p[0]) < 4e-4 and abs(lo - p[1]) < 6e-4: hit = t; break
    if hit:
        found += 1; tag = main_tag(hit)
        texts.append(text_of(p[2], tag, hit.get('healthcare:speciality', ''), extra_of(hit, tag)))
    else:
        texts.append(text_of(p[2], '', '', ''))
probs = sess.run(None, {'x': mat(texts).toarray().astype(np.float32)})[1]
out = []
for p, pr in zip(places, probs):
    i = int(pr.argmax()); q = p[:6] + [f"{CLASS_KEY[meta['classes'][i]]}:{int(round(float(pr[i]) * 100))}"]
    out.append(q)
open('data/places.js', 'w').write("// [lat, lon, name, category, checked_by_hand, kinds, our_model 'category:percent' (model v3)]\nwindow.PLACES="
                                  + json.dumps(out, ensure_ascii=False, separators=(',', ':')) + ";\n")
print(len(out), 'places,', found, 'found in the OSM export')
