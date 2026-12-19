import json
from features import *
from study import subset,record
from torch import nn
from sklearn.preprocessing import normalize
idx=json.loads((V/'split.json').read_text())
rows=list(csv.DictReader((D/'memotion_splits.csv').open(encoding='utf-8-sig',newline='')))
def rows_for(s):
    rs=[r for r in rows if r['split_name']==s]
    return [rs[j] for j in idx[s]]
train,val=rows_for('train'),rows_for('validation')
y=lambda rows:np.array([int(r['sarcasm']!='not_sarcastic') for r in rows])
tok,b,proc,c=models()
pixels={}
runs=[]
for seed in [17,42,2026]:
    tr=[train[j] for j in subset(y(train),seed,10)]
    rs=tr+val
    for r in rs:
        k=r['image_file']
        if k not in pixels:
            with Image.open(D/'split_images'/k) as im: pixels[k]=proc(images=im.convert('RGB'),return_tensors='pt').pixel_values[0]
    tokens=tok([r['text_corrected'] or r['text_ocr'] or '[NO TEXT]' for r in rs],padding='max_length',max_length=96,truncation=True,return_tensors='pt')
    for name in ['RR','PP','PR','RP']:
        torch.manual_seed(seed)
        bt=BertModel(b.config).to(dev).eval()
        cl=CLIPModel(c.config).to(dev).eval()
        if name[0]=='P':bt.load_state_dict(b.state_dict())
        if name[1]=='P':cl.load_state_dict(c.state_dict())
        bt.requires_grad_(False);cl.requires_grad_(False)
        layers=[bt.encoder.layer[-1],cl.vision_model.encoder.layers[-1]]
        for layer in layers:layer.requires_grad_(True)
        torch.manual_seed(seed)
        head=nn.Sequential(nn.LayerNorm(1280),nn.Linear(1280,2)).to(dev)
        opt=torch.optim.AdamW([dict(params=layer.parameters(),lr=2e-5) for layer in layers]+[dict(params=head.parameters(),lr=.0005)])
        target=torch.tensor(y(tr),device=dev)
        weights=len(tr)/(2*target.bincount().float())
        def forward(ids):
            pix=torch.stack([pixels[rs[j]['image_file']] for j in ids]).to(dev)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                t=bt(**{k:v[ids].to(dev) for k,v in tokens.items()}).last_hidden_state[:,0]
                i=cl.get_image_features(pixel_values=pix)
                return head(torch.cat([t,i],1)).float()
        for ep in range(3):
            for ids in torch.randperm(len(tr)).split(16):
                opt.zero_grad(set_to_none=True)
                loss=nn.functional.cross_entropy(forward(ids),target[ids],weight=weights)
                loss.backward()
                opt.step()
        with torch.no_grad():
            prob=torch.cat([forward(ids) for ids in torch.arange(len(tr),len(rs)).split(32)]).softmax(1)[:,1].cpu().numpy()
        runs.append(record(y(val),prob,seed,10,name,float(y(tr).mean())))
        print(seed,name,runs[-1]['f1'],flush=True)
        (V/'adapt.json').write_text(json.dumps(runs))
        del layers,layer,opt,head,cl,bt,loss

