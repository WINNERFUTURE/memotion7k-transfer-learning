from pathlib import Path
import csv, torch, numpy as np
from PIL import Image
from transformers import AutoModel, AutoTokenizer, CLIPModel, CLIPProcessor, BertModel
V=Path(__file__).resolve().parent
D=V.parent/'data'
cache=V.parent/'models/hf_cache'
B=next(cache.glob('models--google-bert--bert-base-uncased/snapshots/*'))
C=next(cache.glob('models--laion--*/snapshots/*'))
dev='cuda' if torch.cuda.is_available() else 'cpu'
def models():
    return (AutoTokenizer.from_pretrained(B),AutoModel.from_pretrained(B).eval().to(dev),
            CLIPProcessor.from_pretrained(C,use_fast=False),CLIPModel.from_pretrained(C).eval().to(dev))

@torch.no_grad()
def encode():
    tok,b,proc,c=models()
    rows=list(csv.DictReader((D/'memotion_splits.csv').open(encoding='utf-8-sig',newline='')))
    for split in ['train','validation']:
        rs=[r for r in rows if r['split_name']==split]
        f=np.load(D/f'features_{split}.npz')
        assert np.array_equal(f['row_idx'],[int(r['row_idx']) for r in rs])
        assert np.array_equal(f['labels'],[int(r['sarcasm']!='not_sarcastic') for r in rs])
        out=dict(t=f['text'],i=f['image'],y=f['labels'])
        texts=[r['text_corrected'] or r['text_ocr'] or '[NO TEXT]' for r in rs]
        for seed in [17,42,2026]:
            torch.manual_seed(seed)
            rb=BertModel(b.config).eval().to(dev)
            rc=CLIPModel(c.config).eval().to(dev)
            parts={k:[] for k in ('t'+str(seed),'i'+str(seed))}
            if seed==17: parts['ct']=[]
            for j in range(0,len(rs),64):
                batch=texts[j:j+64]
                ids=tok(batch,padding=True,truncation=True,max_length=96,return_tensors='pt').to(dev)
                if seed==17:
                    z=proc.tokenizer(batch,padding=True,truncation=True,max_length=77,return_tensors='pt').to(dev)
                    parts['ct'].append(c.get_text_features(**z).cpu().numpy())
                    ims=[]
                    for r in rs[j:j+64]:
                        with Image.open(D/'split_images'/r['image_file']) as im: ims.append(im.convert('RGB'))
                    pix=proc(images=ims,return_tensors='pt').pixel_values.to(dev)
                    torch.save(pix.cpu(),V/f'{split}{j}.tmp')
                else: pix=torch.load(V/f'{split}{j}.tmp',weights_only=True).to(dev).float()
                with torch.no_grad():
                    parts['t'+str(seed)].append(rb(**ids).last_hidden_state[:,0].float().cpu().numpy())
                    parts['i'+str(seed)].append(rc.get_image_features(pixel_values=pix).float().cpu().numpy())
                if j%1024==0: print(split,seed,j,flush=True)
            out.update({k:np.concatenate(v) for k,v in parts.items()})
            np.savez(V/f'{split}.npz',**out)
            del rb,rc
        for j in range(0,len(rs),64): (V/f'{split}{j}.tmp').unlink()
if __name__=='__main__': encode()
