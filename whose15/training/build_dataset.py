import openpyxl, csv, sys
wb=openpyxl.load_workbook(sys.argv[1])
manual={}
for r in wb['Para etiquetar (50)'].iter_rows(min_row=3,values_only=True):
    if r[0] and r[5]: manual[r[0]]=r[5]
rows=[]
for r in wb['Todos los lugares'].iter_rows(min_row=2,values_only=True):
    oid,name,tag,spec,osmcat,defin=r[:6]
    lab=defin or manual.get(oid) or osmcat
    src='manual' if (defin or oid in manual) else 'osm'
    if lab in ('¿Médico? (sin especialidad)','No verificable'): continue
    rows.append(dict(id=oid,name=name,tag=tag,spec=spec or '',label=lab,source=src,lat=r[8],lon=r[9]))
with open(sys.argv[2],'w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
from collections import Counter
print(len(rows),Counter(r['source'] for r in rows))
