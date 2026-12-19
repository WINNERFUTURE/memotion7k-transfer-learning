import io, tempfile, subprocess,json,webbrowser,threading
from http.server import BaseHTTPRequestHandler,HTTPServer
from features import V,models,torch,dev,Image,np
from study import design
from PIL import ImageOps
tok,b,proc,c=models()
head=dict(np.load(V/'head.npz'))
class Demo(BaseHTTPRequestHandler):
    def reply(self,content,mime):
        self.send_response(200)
        self.send_header('Content-Type',mime+'; charset=utf-8')
        self.end_headers()
        self.wfile.write(content)
    def do_GET(self):
        self.reply((V/'index.html').read_bytes(),'text/html')
    def do_POST(self):
        try:
            n=int(self.headers['Content-Length'])
            if n>16000000: raise ValueError()
            im=ImageOps.exif_transpose(Image.open(io.BytesIO(self.rfile.read(n)))).convert('RGB')
            if self.path=='/ocr':
                with tempfile.TemporaryDirectory() as folder:
                    path=folder+'/image.png'
                    im.thumbnail((2400,2400));im.save(path)
                    raw=subprocess.check_output(['powershell.exe','-NoProfile','-File',str(V/'ocr.ps1'),str(__import__('pathlib').Path(path))],timeout=25)
                    result={'text':raw.decode('utf8').strip()}
            else:
                from urllib.parse import unquote
                text=unquote(self.headers['Caption']).strip() or '[NO TEXT]'
                with torch.inference_mode():
                    t=b(**tok([text],truncation=True,max_length=96,return_tensors='pt').to(dev)).last_hidden_state[:,0]
                    ct=c.get_text_features(**proc.tokenizer([text],truncation=True,max_length=77,return_tensors='pt').to(dev))
                    i=c.get_image_features(pixel_values=proc(images=im,return_tensors='pt').pixel_values.to(dev))
                    x=design(dict(t=t.cpu().numpy(),ct=ct.cpu().numpy(),i=i.cpu().numpy()),'interaction')
                    z=((x-head['mu'])/head['std'])@head['w']+head['bias']
                    result={'score':float(1/(1+np.exp(-z[0])))}
        except Exception as e:
            print(type(e).__name__)
            result={'error':True}
        self.reply(json.dumps(result).encode(),'application/json')
server=HTTPServer(('127.0.0.1',8765),Demo)
webbrowser.open('http://127.0.0.1:8765')
server.serve_forever()
