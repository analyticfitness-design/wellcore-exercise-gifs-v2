import numpy as np
from reparar import leer
from PIL import Image
F,D=leer('rE/crunch-abdominal-en-maquina-total-mujer.webp')
for i,f in enumerate(F):
    ys,xs=np.nonzero(f[...,3]>40)
    if xs.max()>530:
        m=xs>530;print('crunch cuadro',i,'px',m.sum(),'x',xs[m].min(),xs[m].max(),'y',ys[m].min(),ys[m].max());break
F,D=leer('rE/press-a-un-brazo-en-trx-mujer.webp')
r=[int(((f[...,0]>120)&(f[...,1]<70)&(f[...,2]<70)&(f[...,3]>200)).sum()) for f in F]
i=int(np.argmin(r));j=int(np.argmax(r));print('trx min',i,r[i],'max',j,r[j])
o=Image.new('RGBA',(1120,752),(150,200,150,255));o.alpha_composite(Image.fromarray(F[i]),(0,0));o.alpha_composite(Image.fromarray(F[j]),(560,0));o.convert('RGB').save('v/b2_qa_trx.jpg',quality=92)
