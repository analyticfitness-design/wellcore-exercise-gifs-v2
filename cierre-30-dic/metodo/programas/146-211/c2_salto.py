import sys,numpy as np
from PIL import Image
im=Image.open(sys.argv[1]);F=[]
for i in range(im.n_frames):
    im.seek(i);f=np.array(im.convert('RGBA')).astype(float);F.append(f[...,:3]*f[...,3:]/255)
d=[np.abs(F[(i+1)%len(F)]-F[i]).mean() for i in range(len(F))];m=np.median(d)
print(im.n_frames,'med',round(m,3),[(i,round(d[i]/m,1)) for i in np.argsort(d)[::-1][:12]])
print([round(float(x/m),1) for x in d])
