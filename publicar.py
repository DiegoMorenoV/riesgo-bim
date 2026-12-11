import gzip, json, joblib, numpy as np, pandas as pd
from pathlib import Path
from inferencia import predict

root = Path(__file__).parent
web = root/'pages'
web.mkdir(exist_ok=True)
df = pd.read_csv(root/'data.csv')
m = joblib.load(root/'model.joblib')
meta = json.loads((root/'metrics.json').read_text())
p = m['prep']
num = list(p.transformers_[0][2])
scaler = p.named_transformers_['num']['scale']
cats = dict(zip(meta['categorical'],[a.tolist() for a in p.named_transformers_['cat']['encode'].categories_]))
trees = []
for est in m['model'].estimators_:
    t = est.tree_
    trees.append([[int(t.feature[i]),float(t.threshold[i]),int(t.children_right[i])] if t.feature[i]>=0
                  else [-1,*t.value[i,0].tolist()] for i in range(t.node_count)])
for c in ['Planned_Cost','Actual_Cost','Cost_Overrun']:
    df[c]=df[c].str.strip().str.replace('(','-',regex=False).str.replace(r'[$,)]','',regex=True).astype(float)
stats = df.describe().T.round(6).to_dict('index')
groups = {c:pd.crosstab(df[c],df.Risk_Level).to_dict('index') for c in cats}
hist = {}
for c in stats:
    edges=np.linspace(df[c].min(),df[c].max(),13)
    hist[c]={'edges':edges.tolist(),**{k:np.histogram(g[c],bins=edges)[0].tolist() for k,g in df.groupby('Risk_Level')}}
data=dict(meta=meta,num=num,cats=cats,means=scaler.mean_.tolist(),scales=scaler.scale_.tolist(),
          stats=stats,groups=groups,hist=hist,corr=df[list(stats)].corr().round(3).to_dict(),
          counts=df.Risk_Level.value_counts().to_dict(),missing=int(df.isna().sum().sum()),
          duplicates=int(df.duplicated().sum()),trees=trees)
blob=gzip.compress(json.dumps(data,separators=(',',':'),allow_nan=False).encode(),mtime=0)
check=json.loads(gzip.decompress(blob))
x=df[meta['features']]
actual=np.array([predict(check,r) for r in x.to_dict('records')])
expected=m.predict_proba(x)
np.testing.assert_allclose(actual,expected,atol=1e-12,rtol=0)
print(len(blob),len(x),np.max(np.abs(expected-actual)))
(web/'modelo.bin').write_bytes(blob)
(web/'inferencia.py').write_bytes((root/'inferencia.py').read_bytes())
