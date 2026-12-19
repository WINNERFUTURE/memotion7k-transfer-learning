from pathlib import Path
import csv,hashlib,json,numpy as np
from PIL import Image
V=Path(__file__).resolve().parent.parent
D=V/'data'
seen={}; removed=[]; kept={}; hashes=[]; ids=[]
rows=list(csv.DictReader((D/'memotion_splits.csv').open(encoding='utf-8-sig',newline='')))
for s in ['validation','train']:
    kept[s]=[]
    for j,r in enumerate(a for a in rows if a['split_name']==s):
        p=D/'split_images'/r['image_file']
        with Image.open(p) as im: a=np.array(im.convert('L').resize((9,8)))
        h=int.from_bytes(np.packbits(a[:,1:]>a[:,:-1]).tobytes(),'big')
        text=' '.join((r['text_corrected'] or r['text_ocr']).casefold().split())
        keys=[hashlib.sha256(p.read_bytes()).hexdigest()]
        if text: keys.append('txt:'+text)
        match=next((seen[k] for k in keys if k in seen),None)
        if not match: match=next((ids[i] for i,v in enumerate(hashes) if (v^h).bit_count()<=4),None)
        if match:
            removed.append([p.name,match])
            continue
        hashes.append(h);ids.append(p.name)
        for k in keys: seen[k]=p.name
        kept[s].append(j)
print({s:len(v) for s,v in kept.items()},len(removed))
(V/'split.json').write_text(json.dumps(dict(**kept,removed=removed)))

