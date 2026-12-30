import numpy as np
from PIL import Image
im=Image.open('rH/sentadilla-profunda-sostenida.webp');R=[]
for i in range(im.n_frames):
    im.seek(i);im.load();a=np.asarray(im.convert('RGBA'))[...,3]
    for n,v in (('arriba',a[0]),('abajo',a[-1]),('izq',a[:,0]),('der',a[:,-1])):
        if v.max()>5:R.append((i,n,int(v.max()),int((v>5).sum()),int(np.argmax(v))))
print(len(R));print(R[:6]);print(R[-3:])
