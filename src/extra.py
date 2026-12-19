from study import *
import torch
from torch import nn
torch.set_num_threads(3)
tr,va=data()
def inputs(d):
    return torch.tensor(np.c_[normalize(d['t']),normalize(d['i'])]*25,dtype=torch.float32)
class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.t=nn.Linear(768,128)
        self.i=nn.Linear(512,128)
        self.g=nn.Linear(256,128)
        self.out=nn.Linear(128,2)
    def forward(self,x):
        t,i=self.t(x[:,:768]),self.i(x[:,768:])
        g=self.g(torch.cat([t,i],1)).sigmoid()
        return self.out((t*g+i*(1-g)).tanh())
a,b=inputs(tr),inputs(va)
y=torch.tensor(tr['y'])
out=[]
for seed in seeds:
    torch.manual_seed(seed)
    model=Gate()
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    for epoch in range(6):
        for ix in torch.randperm(len(a)).split(128):
            opt.zero_grad()
            loss=nn.functional.cross_entropy(model(a[ix]),y[ix],weight=len(a)/(2*y.bincount().float()))
            loss.backward()
            opt.step()
    with torch.no_grad():
        prob=model(b).softmax(1)[:,1].numpy()
    out.append(record(va['y'],prob,seed,100,'gate',y.float().mean().item()))
(V/'gate.json').write_text(json.dumps(out))
print('gate',np.mean([r['f1'] for r in out]))
d=json.loads((V/'adapt.json').read_text())
rng=np.random.default_rng(2026)
def score(m,ix):
    p=np.array([r['scores'] for r in d if r['model']==m])[:,ix]>=.5
    z=va['y'][ix].astype(bool)
    e=(p!=z).sum(-1);u=(p&z).sum(-1);v=(~p&~z).sum(-1)
    return (u/(2*u+e)+v/(2*v+e)).mean(0)
diff=[]
for _ in range(50):
    ix=rng.integers(len(b),size=(100,len(b)))
    diff.extend(score('PP',ix)-score('RR',ix))
print(np.quantile(diff,[.025,.975]))
(V/'adapt_interval.json').write_text(json.dumps(np.quantile(diff,[.025,.975]).tolist()))

