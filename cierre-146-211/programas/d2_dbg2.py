import sys,numpy as np
from PIL import Image
_a=sys.argv;sys.argv=['x','h','none']
src=open("d2_lib3.py").read().split("\nif __name__")[0];exec(src)
for i in (31,33):
    phi=plan(i)[0];r=float(np.clip(phi/170.,0,1));m=float(suav((r-.22)/.56));j=int(round(m*50));print(i,phi,m,j)
L=[]
for i in (31,33):
    phi=plan(i)[0];r=float(np.clip(phi/170.,0,1));m=float(suav((r-.22)/.56));j=int(round(m*50))
    p=np.load(f'/tmp/d2_lib3_h/m{j}.npy').astype(np.float32)
    d=des(p)
    x=Image.fromarray(d);b=Image.new('RGBA',x.size,(40,90,200,255));b.alpha_composite(x)
    L.append(b.crop((340,340,500,480)).resize((640,560),Image.NEAREST).convert('RGB'))
    L.append(Image.fromarray(d[...,3]).crop((340,340,500,480)).resize((640,560),Image.NEAREST).convert('RGB'))
g=Image.new('RGB',(1290,1130),(255,0,255))
for k,q in enumerate(L):g.paste(q,((k%2)*650,(k//2)*570))
g.save('v/d2_dbg2.png')
