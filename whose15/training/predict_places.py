"""Adds our classifier's opinion to every place in data/places.js, and removes places that are not supermarkets.

The page shows this as "our model: pharmacy 92 %" next to each place, so you can see what the model thinks.
It reads only the name of the place (no OpenStreetMap tag), with the same features as the browser (feats.py).

Run from the project folder:  python training/predict_places.py
Needs: pip install onnxruntime numpy
"""
import json, math
import numpy as np
import onnxruntime as ort

def feats(name, tag, spec, dim):
    t = (" " + name + " | " + (tag or "") + " | " + (spec or "") + " ").lower()
    counts = {}
    for n in (2, 3, 4):
        for i in range(len(t) - n + 1):
            h = 0x811c9dc5
            for ch in t[i:i + n]:
                h ^= ord(ch); h = (h * 0x01000193) & 0xffffffff
            counts[h % dim] = counts.get(h % dim, 0) + 1
    x = np.zeros(dim, np.float32)
    for k, c in counts.items(): x[k] = 1 + math.log(c)
    s = np.linalg.norm(x)
    return x / s if s > 0 else x

CLASS_KEY = {'Cultura y ocio': 'culture', 'Deporte': 'sport', 'Farmacia': 'pharm', 'Guardería o colegio': 'school',
             'Médico de cabecera': 'gp', 'No sirve': 'none', 'Otro médico o salud': 'health', 'Parque o zona de juegos': 'park',
             'Pediatra': 'paed', 'Supermercado': 'super', 'Universidad': 'uni'}
# found in our user tests: petrol stations, kiosks, drinks shops and gift shops were tagged as supermarkets in OSM
NOT_SUPER = {'Aral', 'Esso', 'Esso Snack & Shop', 'SB Tank', 'Shell Select', 'TotalEnergies', 'Die Getränke Tanke',
             'Ay Getränkeshop', 'Getränkeshop & Snacks', 'Kiosk am Kreishaus', 'Campus Kiosk', 'CONTIGO',
             'Eine-Welt-Laden & Café', 'Weltladen Aachen', 'SONNENTOR', 'Tracia Home of Fashion', 'Zentis Werksverkauf', 'Reformhaus Heift'}

meta = json.load(open('model/model.json'))
sess = ort.InferenceSession('model/classifier.onnx')
src = open('data/places.js').read()
places = json.loads(src[src.index('window.PLACES=') + 14:].rstrip().rstrip(';'))
places = [p[:6] for p in places if not (p[3] == 'super' and p[2] in NOT_SUPER)]
probs = sess.run(None, {'x': np.stack([feats(p[2], '', '', meta['dim']) for p in places])})[1]
out = []
for p, pr in zip(places, probs):
    i = int(pr.argmax())
    out.append(p + [f"{CLASS_KEY[meta['classes'][i]]}:{int(round(float(pr[i]) * 100))}"])
open('data/places.js', 'w').write("// [lat, lon, name, category, checked_by_hand, kinds, our_model 'category:percent' from the name only]\nwindow.PLACES="
                                  + json.dumps(out, ensure_ascii=False, separators=(',', ':')) + ";\n")
print(len(out), 'places')
