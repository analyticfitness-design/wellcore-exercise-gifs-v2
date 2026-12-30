import numpy as np
from PIL import Image
from b5_com import *
from d2_det import rojo_detalle
f=pre(carga('circulos-de-hombros-y-brazos',34)[:,::-1].copy()).astype(np.float32)
D=[[(190,145),(268,145),(268,192),(190,192)],[(310,150),(375,150),(375,200),(310,200)]]
zona=np.clip(sum(poli(p_,1.0) for p_ in D),0,1)
o=rojo_detalle(f,zona,poli([(230,160),(350,160),(350,300),(230,300)],3))
G=Image.new('RGB',(1600,700),(225,222,215))
for i,q in enumerate((f,o)):
    x=Image.fromarray(des(q));b=Image.new('RGBA',x.size,(225,222,215,255));b.alpha_composite(x)
    G.paste(b.crop((170,90,390,260)).resize((800,618),Image.LANCZOS).convert('RGB'),(800*i,0))
G.save('v/d2_t3.jpg',quality=93)
