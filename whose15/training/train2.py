import csv,json,numpy as np,openpyxl
from feats import featurize,text_of,DIM
from sklearn.linear_model import LogisticRegression
rows=list(csv.DictReader(open('dataset.csv',encoding='utf-8')))
# 250 proposed labels from v2 excel
wb=openpyxl.load_workbook('../osm/Aachen_lugares_v2.xlsx',data_only=True)
lab250={}
for r in wb['Etiquetar 250'].iter_rows(min_row=4,values_only=True):
    if r[0]: lab250[r[0]]=(r[8] or r[5])
for r in rows:
    if r['id'] in lab250: r['label']=lab250[r['id']]; r['source']='manual250'
test=[r for r in rows if r['source']=='manual']
train=[r for r in rows if r['source']!='manual']
X=lambda rs:np.stack([featurize(text_of(r['name'],r['tag'],r['spec'])) for r in rs])
noTag=lambda rs:[dict(r,tag='',spec='') for r in rs]
Xtr=np.vstack([X(train),X(noTag(train))]); ytr=[r['label'] for r in train]*2
Xte=X(test); yte=[r['label'] for r in test]
Xte2=X(noTag(test))
m=LogisticRegression(max_iter=4000,C=8,class_weight='balanced').fit(Xtr,ytr)
p=m.predict(Xte); acc=np.mean(p==np.array(yte))
docs=[i for i,r in enumerate(test) if r['tag'] in('amenity=doctors','healthcare=doctor') and not r['spec']]
p2=m.predict(Xte2);print('name only',f'{np.mean(p2==np.array(yte)):.0%}');print('test manual',len(test),f'{acc:.0%}','doctors',len(docs),f'{np.mean([p[i]==yte[i] for i in docs]):.0%}')
# final on all
mall=LogisticRegression(max_iter=4000,C=8,class_weight='balanced').fit(np.vstack([Xtr,Xte,Xte2]),ytr+yte+yte)
from skl2onnx import to_onnx
from skl2onnx.common.data_types import FloatTensorType
onx=to_onnx(mall,initial_types=[('x',FloatTensorType([None,DIM]))],options={id(mall):{'zipmap':False}},target_opset=15)
open('/home/claude/web/whose15/model/classifier.onnx','wb').write(onx.SerializeToString())
json.dump({'classes':list(mall.classes_),'dim':DIM,'ngrams':[2,3,4],'hash':'fnv1a32','text':'" {name} | {tag} | {spec} ".lower()','test_accuracy':round(float(acc),3),'test_size':len(test)},open('/home/claude/web/whose15/model/model.json','w'),ensure_ascii=False,indent=1)
import pickle;pickle.dump((mall,rows),open('final.pkl','wb'))
