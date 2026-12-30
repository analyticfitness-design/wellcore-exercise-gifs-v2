import sys,numpy as np;from PIL import Image
im=Image.open(sys.argv[1]);p=None;d=[]
for i in range(im.n_frames):
    im.seek(i);x=im.convert('RGBA');a=np.asarray(x.resize((140,188))).astype(int);a=a[...,:3]*a[...,3:]//255
    if p is not None:d.append(round(float(abs(a-p).mean()),2))
    else:f0=a
    p=a
d.append(round(float(abs(f0-p).mean()),2))
m=np.median(d);print('med',m,'n',len(d));print([(i,v) for i,v in enumerate(d)])
