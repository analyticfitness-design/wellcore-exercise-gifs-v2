import numpy as np
from PIL import Image
from b5_com import *
from d2_det import solido
L=[]
for j in (18,30):
    p=np.load(f'/tmp/d2_lib3_h/m{j}.npy').astype(np.float32)
    for q in (p,solido(p)):
        x=Image.fromarray(des(q));b=Image.new('RGBA',x.size,(40,90,200,255));b.alpha_composite(x)
        L.append(b.crop((340,340,500,480)).resize((640,560),Image.NEAREST).convert('RGB'))
g=Image.new('RGB',(1290,1130),(255,0,255))
for k,q in enumerate(L):g.paste(q,((k%2)*650,(k//2)*570))
g.save('v/d2_dbg2.png')
