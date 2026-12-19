from pathlib import Path
import numpy as np, csv,json
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score,balanced_accuracy_score,roc_auc_score,confusion_matrix,classification_report
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler,normalize
from threadpoolctl import threadpool_limits
V=Path(__file__).resolve().parent
seeds=[17,42,2026]
def data():
    idx=json.loads((V/'split.json').read_text())
    return [{k:a[idx[s]] for k,a in np.load(V/(s+'.npz')).items()} for s in ('train','validation')]
def subset(y,seed,p):
    rng=np.random.default_rng(seed)
    return np.concatenate([rng.permutation(np.where(y==c)[0])[:round(sum(y==c)*p/100)] for c in [0,1]])
def design(d,name,seed=17):
    t,i,c=d['t'],d['i'],d['ct']
    if name=='shuffle': i=np.roll(i,1,axis=0)
    if name in ['RR','PR','RP','PP']:
        return np.c_[t if name[0]=='P' else d['t'+str(seed)],i if name[1]=='P' else d['i'+str(seed)]]
    if name=='text':return t
    if name=='image':return i
    if name=='dual':return np.c_[c,i]
    a,b=normalize(c),normalize(i)
    return np.c_[t,i,c,a*b,abs(a-b),(a*b).sum(1)]
def record(y,prob,seed,p,name,prior):
    pred=(prob>=.5).astype(int)
    return dict(seed=seed,pct=p,model=name,f1=f1_score(y,pred,average='macro'),balanced=balanced_accuracy_score(y,pred),auc=roc_auc_score(y,prob),cm=confusion_matrix(y,pred).tolist(),report=classification_report(y,pred,output_dict=True,zero_division=0),quantile_f1=f1_score(y,prob>=np.quantile(prob,1-prior),average='macro'),scores=prob.tolist())
def run():
    tr,va=data()
    idx=json.loads((V/'split.json').read_text())
    rows=list(csv.DictReader((V.parent/'data/memotion_splits.csv').open(encoding='utf-8-sig',newline='')))
    texts={}
    for s in ['train','validation']:
        rs=[r for r in rows if r['split_name']==s]
        texts[s]=np.array([rs[j]['text_corrected'] or rs[j]['text_ocr'] or '[NO TEXT]' for j in idx[s]])
    out=[]
    for seed in seeds:
        for p in [1,5,10,25,50,100]:
            ix=subset(tr['y'],seed,p)
            y=tr['y'][ix]
            for m in ['RR','PR','RP','PP','tfidf','majority']+(['text','image','dual','interaction'] if p==100 else []):
                if m=='majority':
                    out.append(record(va['y'],np.ones(len(va['y'])),seed,p,m,y.mean()))
                    continue
                if m=='tfidf':
                    sc=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True)
                    a=sc.fit_transform(texts['train'][ix]);b=sc.transform(texts['validation'])
                else:
                    sc=StandardScaler()
                    a=sc.fit_transform(design(tr,m,seed)[ix]);b=sc.transform(design(va,m,seed))
                clf=LogisticRegression(C=.01,max_iter=1500,class_weight='balanced').fit(a,y)
                out.append(record(va['y'],clf.predict_proba(b)[:,1],seed,p,m,y.mean()))
                if m=='interaction':
                    out.append(record(va['y'],clf.predict_proba(sc.transform(design(va,'shuffle')))[:,1],seed,p,'shuffle',y.mean()))
                    np.savez(V/'head.npz',mu=sc.mean_,std=sc.scale_,w=clf.coef_[0],bias=clf.intercept_[0])
    (V/'runs.json').write_text(json.dumps(out))
    with (V/'summary.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['pct','n','model','macro_F1','sd','balanced_acc','auc','quantile_F1'])
        for p,m in dict.fromkeys((r['pct'],r['model']) for r in out):
            group=[r for r in out if r['pct']==p and r['model']==m]
            avg=lambda k: np.mean([r[k] for r in group])
            w.writerow([p,len(subset(tr['y'],17,p)),m,*[round(z,5) for z in [avg('f1'),np.std([r['f1'] for r in group],ddof=1),avg('balanced'),avg('auc'),avg('quantile_f1')]]])
    y=va['y'];rng=np.random.default_rng(2026)
    def boot(m,ids):
        a=np.array([r['scores'] for r in out if r['pct']==10 and r['model']==m])[:,ids]>=.5
        b=y[ids].astype(bool)
        e=(a!=b).sum(-1);u=(a&b).sum(-1);v=(~a&~b).sum(-1)
        return (u/(2*u+e)+v/(2*v+e)).mean(0)
    dif=[]
    for _ in range(50):
        ids=rng.integers(len(y),size=(100,len(y)))
        dif.extend(boot('PP',ids)-boot('RR',ids))
    (V/'interval.json').write_text(json.dumps(np.quantile(dif,[.025,.975]).tolist()))
    print(np.quantile(dif,[.025,.975]))
if __name__=='__main__':
    with threadpool_limits(limits=2): run()
