"""Turn the AVV timetable (GTFS) into a small file for the map.

For a normal school-term Tuesday between 9:00 and 12:00 we keep, for every stop in Aachen,
the stops you can reach on ONE bus or train without changing, with:
  wait = half the time between departures (what you wait on average if you just show up)
  ride = typical time on board
Only trips where wait + ride is at most 14 minutes are kept, because the whole trip
(walk + wait + ride + walk) has to fit in 15 minutes.
"""
import csv, json, math, sys, os
from collections import defaultdict
from statistics import median

G = sys.argv[1]          # folder with the unzipped GTFS
OUT = sys.argv[2]        # output .js file
DATE = '20270119'        # Tuesday, normal term week
WEEKDAY = 'tuesday'
T0, T1 = 9*3600, 12*3600
WINDOW_MIN = (T1-T0)/60
CENTER = (50.7753, 6.0839)
RADIUS = 7500            # m: map radius 5.5 km plus a walk at the edge
MAX_TRIP = 14            # min for wait + ride

lat0 = math.radians(CENTER[0]); MX = 111320*math.cos(lat0); MY = 110540
def xy(la, lo): return ((lo-CENTER[1])*MX, (la-CENTER[0])*MY)
def rd(path): return csv.DictReader(open(os.path.join(G, path), encoding='utf-8-sig'))
def secs(t): h, m, s = map(int, t.split(':')); return h*3600+m*60+s

# services running that day
active = set()
for r in rd('calendar.txt'):
    if r[WEEKDAY] == '1' and r['start_date'] <= DATE <= r['end_date']:
        active.add(r['service_id'])
for r in rd('calendar_dates.txt'):
    if r['date'] == DATE:
        (active.add if r['exception_type'] == '1' else active.discard)(r['service_id'])

routes = {}
for r in rd('routes.txt'):
    rt = int(r['route_type'])
    if rt == 715:          # on-demand minibus (Netliner): no timetable to rely on
        continue
    routes[r['route_id']] = r['route_short_name'] or r['route_long_name']

trips = {}
for r in rd('trips.txt'):
    if r['service_id'] in active and r['route_id'] in routes:
        trips[r['trip_id']] = routes[r['route_id']]

# stops near Aachen, grouped into "stations" by name (both sides of the street)
stops = {}
for r in rd('stops.txt'):
    la, lo = float(r['stop_lat']), float(r['stop_lon'])
    x, y = xy(la, lo)
    if math.hypot(x, y) <= RADIUS:
        stops[r['stop_id']] = (r['stop_name'], la, lo, x, y)
stations, st_of = [], {}
by_name = defaultdict(list)
for sid, (name, la, lo, x, y) in stops.items():
    grp = None
    for gi in by_name[name]:
        g = stations[gi]
        if math.hypot(g['x']-x, g['y']-y) < 350:
            grp = gi; break
    if grp is None:
        grp = len(stations); stations.append({'name': name, 'pts': [], 'x': x, 'y': y}); by_name[name].append(grp)
    stations[grp]['pts'].append((la, lo)); st_of[sid] = grp
for s in stations:
    s['la'] = sum(p[0] for p in s['pts'])/len(s['pts']); s['lo'] = sum(p[1] for p in s['pts'])/len(s['pts'])

# read stop times of the trips we keep
seq = defaultdict(list)
for r in rd('stop_times.txt'):
    tid = r['trip_id']
    if tid in trips and r['stop_id'] in st_of:
        seq[tid].append((int(r['stop_sequence']), st_of[r['stop_id']], secs(r['departure_time']), secs(r['arrival_time'])))

deps = defaultdict(set)                  # (a,b) -> departure times from a
rides = defaultdict(list)                # (a,b) -> ride minutes
lines = defaultdict(lambda: defaultdict(int))
for tid, s in seq.items():
    s.sort()
    for i, (_, a, dep, _) in enumerate(s):
        if not (T0 <= dep < T1):
            continue
        for _, b, _, arr in s[i+1:]:
            ride = (arr-dep)/60
            if ride > MAX_TRIP: break
            if b == a: continue
            deps[(a, b)].add(dep); rides[(a, b)].append(ride); lines[(a, b)][trips[tid]] += 1

line_names, line_idx = [], {}
edges = defaultdict(list)
for (a, b), ds in deps.items():
    n = len(ds)
    if n < 2:      # once in three hours is not a service you can count on
        continue
    wait = WINDOW_MIN/n/2
    ride = median(rides[(a, b)])
    if wait+ride > MAX_TRIP:
        continue
    top = sorted(lines[(a, b)].items(), key=lambda kv: -kv[1])[:2]
    label = ' / '.join(k for k, _ in top)
    if label not in line_idx:
        line_idx[label] = len(line_names); line_names.append(label)
    edges[a].append([b, round(wait*2)/2, round(ride*2)/2, line_idx[label]])

used = sorted(set(edges) | {b for v in edges.values() for b, *_ in v})
remap = {o: i for i, o in enumerate(used)}
S = [[round(stations[o]['la'], 5), round(stations[o]['lo'], 5), stations[o]['name']] for o in used]
E = [[[remap[b], w, r, l] for b, w, r, l in sorted(edges.get(o, []))] for o in used]
data = {'date': DATE, 'from': '09:00', 'to': '12:00', 's': S, 'e': E, 'l': line_names}
js = '// AVV timetable (CC0), Tuesday 19 Jan 2027, 9:00-12:00. Built by training/build_transit.py\nwindow.TRANSIT=' + json.dumps(data, ensure_ascii=False, separators=(',', ':')) + ';\n'
open(OUT, 'w', encoding='utf-8').write(js)
print('services', len(active), 'trips', len(trips), 'stations', len(S), 'edges', sum(map(len, E)), 'lines', len(line_names), 'bytes', len(js.encode()))
