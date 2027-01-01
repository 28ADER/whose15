"""Train our place classifier (version 3).

What is new compared with train2.py:
  * Besides the name, the OpenStreetMap tag and the speciality, the model now also reads a few extra
    things that OSM often has: the website and e-mail domain, the description and the operator.
    A doctor called "Dr. Weber" says nothing, but "hausarzt-weber" or "orthopaedie-aachen" does.
  * Our own labels (the 50 + 33 first ones and the 250 we checked) count 3 times as much as the
    category that OSM gives.
  * We measure it in two ways: on the same 83 hand-labelled places as before (so the numbers can be
    compared) and with 5-fold cross-validation over all 333 places labelled by us.

Run:  python training/train3.py dataset.csv Aachen_lugares_v2.xlsx export1.json [export2.json ...] [--more Aachen_revisar_100_dudosos.xlsx]
  --more adds a later round of labels: the 100 places where the model was least sure (82 doctors),
  proposed by Claude with a source for each one and checked by us.
Writes model/classifier.onnx, model/model.json and training/labels_v3.json (all labels, for predict_places.py).
"""
import csv, json, math, re, sys
import numpy as np, openpyxl, scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

DIM = 1 << 15
C, OWN_WEIGHT = 4, 3


def fnv(s):
    h = 0x811c9dc5
    for ch in s:
        h ^= ord(ch); h = (h * 0x01000193) & 0xffffffff
    return h


def text_of(name, tag, spec, extra):
    # must be exactly the same as placeFeatures() in model/features.js
    return f" {name} | {tag} | {spec} | {extra} ".lower()


def vec(t):
    v = {}
    for n in (2, 3, 4):
        for i in range(len(t) - n + 1):
            k = fnv(t[i:i + n]) % DIM; v[k] = v.get(k, 0) + 1
    ks = list(v); vals = np.array([1 + math.log(v[k]) for k in ks]); nr = np.linalg.norm(vals) or 1
    return ks, vals / nr


def mat(texts):
    ind, dat, ptr = [], [], [0]
    for t in texts:
        k, v = vec(t); ind += k; dat += list(v); ptr.append(len(ind))
    return sp.csr_matrix((np.array(dat, dtype=np.float32), ind, ptr), shape=(len(texts), DIM))


def extra_of(tags, tag):
    """Website / e-mail domain, description, operator and a few type tags, as plain words."""
    parts = []
    for k in ('website', 'contact:website', 'url', 'email', 'contact:email'):
        v = tags.get(k)
        if v:
            dom = re.sub(r'^https?://(www\.)?', '', v.lower()).split('/')[0]
            dom = dom.split('@')[-1] if '@' in dom else dom
            parts.append(dom.replace('.de', '').replace('.com', ''))
    for k in ('description', 'operator', 'healthcare', 'shop', 'amenity', 'office', 'leisure', 'cuisine', 'sport', 'school', 'religion'):
        if tags.get(k) and k not in tag:
            parts.append(tags[k])
    return ' '.join(parts)


def load(dataset, xlsx, exports, more=None):
    rows = list(csv.DictReader(open(dataset, encoding='utf-8')))
    wb = openpyxl.load_workbook(xlsx, data_only=True)
    lab = {r[0]: (r[8] or r[5]) for r in wb['Etiquetar 250'].iter_rows(min_row=4, values_only=True) if r[0]}
    for r in rows:
        if r['id'] in lab: r['label'] = lab[r['id']]; r['source'] = 'manual250'
    tags = {}
    for f in exports:
        for e in json.load(open(f))['elements']:
            tags[f"{e['type']}/{e['id']}"] = e.get('tags', {})
    if more:   # later round of labels (sheet «Revisar»: A = OSM id, B = name, C = tag, D = speciality, J = label)
        by_id = {r['id']: r for r in rows}
        for v in openpyxl.load_workbook(more, data_only=True)['Revisar'].iter_rows(min_row=2, values_only=True):
            if not v[0] or not v[9]: continue
            r = by_id.get(v[0])
            if r is None:
                r = {'id': v[0], 'name': v[1], 'tag': v[2] or '', 'spec': v[3] or ''}; rows.append(r); by_id[v[0]] = r
            r['label'] = v[9]; r['source'] = 'manual100'
    for r in rows: r['extra'] = extra_of(tags.get(r['id'], {}), r['tag'])
    return rows


def blank(r): return dict(r, tag='', spec='', extra='')   # also learn from the name alone (the box on the page)
def X(rs): return mat([text_of(r['name'], r['tag'], r['spec'], r['extra']) for r in rs])
def is_doc(r): return r['tag'] in ('amenity=doctors', 'healthcare=doctor') and not r['spec']


def fit(osm, own):
    Xs = sp.vstack([X(osm), X([blank(r) for r in osm]), X(own), X([blank(r) for r in own])]).tocsr()
    y = [r['label'] for r in osm] * 2 + [r['label'] for r in own] * 2
    w = np.array([1.0] * (2 * len(osm)) + [OWN_WEIGHT] * (2 * len(own)))
    return LogisticRegression(max_iter=3000, C=C, class_weight='balanced').fit(Xs, y, sample_weight=w)


if __name__ == '__main__':
    args = sys.argv[1:]; more = None
    if '--more' in args: i = args.index('--more'); more = args[i + 1]; del args[i:i + 2]
    rows = load(args[0], args[1], args[2:], more)
    osm = [r for r in rows if r['source'] == 'osm']
    own = [r for r in rows if r['source'] != 'osm']
    first = [r for r in own if r['source'] == 'manual']        # the 83 we labelled first: the old test
    rest = [r for r in own if r['source'] != 'manual']

    # 1. same test as before
    m = fit(osm, rest)
    p = m.predict(X(first)); y = np.array([r['label'] for r in first])
    docs = [i for i, r in enumerate(first) if is_doc(r)]
    hold = dict(size=len(first), accuracy=float(np.mean(p == y)), doctors=float(np.mean([p[i] == y[i] for i in docs])), doctors_n=len(docs),
                name_only=float(np.mean(m.predict(X([blank(r) for r in first])) == y)))

    # 2. cross-validation over all our labels
    yo = np.array([r['label'] for r in own]); acc, dacc = [], []
    for rep in range(2):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=rep).split(np.zeros(len(own)), yo):
            mm = fit(osm, [own[i] for i in tr]); te_rows = [own[i] for i in te]
            pp = mm.predict(X(te_rows)); yy = yo[te]
            acc.append(np.mean(pp == yy)); dacc += [pp[i] == yy[i] for i, r in enumerate(te_rows) if is_doc(r)]
    cv = dict(size=len(own), accuracy=float(np.mean(acc)), doctors=float(np.mean(dacc)), doctors_n=len(dacc) // 2)
    print('same 83 as before:', hold); print('cross-validation:', cv)

    # 3. final model on everything
    final = fit(osm, own)
    from skl2onnx import to_onnx
    from skl2onnx.common.data_types import FloatTensorType
    onx = to_onnx(final, initial_types=[('x', FloatTensorType([None, DIM]))], options={id(final): {'zipmap': False}}, target_opset=15)
    open('model/classifier.onnx', 'wb').write(onx.SerializeToString())
    json.dump({'classes': list(final.classes_), 'dim': DIM, 'ngrams': [2, 3, 4], 'hash': 'fnv1a32',
               'text': '" {name} | {tag} | {spec} | {extra} ".lower()', 'version': 3,
               'test_accuracy': round(hold['accuracy'], 3), 'test_size': hold['size'], 'test_doctors': round(hold['doctors'], 3),
               'cv_accuracy': round(cv['accuracy'], 3), 'cv_size': cv['size'], 'cv_doctors': round(cv['doctors'], 3)},
              open('model/model.json', 'w'), ensure_ascii=False, indent=1)
    json.dump({r['id']: r['label'] for r in own}, open('training/labels_v3.json', 'w'), ensure_ascii=False)
