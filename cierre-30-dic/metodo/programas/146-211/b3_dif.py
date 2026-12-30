"""diferencia cuadro a cuadro (como rev.py) para ver si el salto es un tirón o solo la transición"""
import sys,numpy as np
from PIL import Image
for r in sys.argv[1:]:
    im=Image.open(r);p=None;d=[]
    for i in range(im.n_frames):
        im.seek(i);a=np.asarray(im.convert('RGBA').resize((140,188))).astype(int);a=a[...,:3]*a[...,3:]//255
        if p is None:f0=a
        else:d.append(abs(a-p).mean())
        p=a
    d.append(abs(f0-p).mean());d=np.array(d);m=np.median(d)
    s=' '.join(f'{x/m:.1f}' for x in d)
    j=np.abs(np.diff(np.r_[d,d[0]]))/m
    print(r.split('/')[-1],'mediana %.3f max %.3f'%(m,d.max()),'mayor cambio entre pasos vecinos %.2f'%j.max());print(s)
