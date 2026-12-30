import numpy as np,glob,os
from PIL import Image
for p in sorted(glob.glob('rE/*.webp')):
    im=Image.open(p);n=im.n_frames;D=[];red=[];x0=y0=999;x1=y1=0;edge={'izq':0,'der':0,'arr':0,'aba':0};tr=0
    for i in range(n):
        im.seek(i);a=np.array(im.convert('RGBA')).astype(int);D.append(im.info.get('duration',0))
        A=a[...,3]>40;ys,xs=np.nonzero(A);x0=min(x0,xs.min());x1=max(x1,xs.max());y0=min(y0,ys.min());y1=max(y1,ys.max())
        r,g,b=a[...,0],a[...,1],a[...,2]
        red.append(int(((r>120)&(g<70)&(b<70)&(a[...,3]>200)).sum()))
        tr=max(tr,int(a[0,0,3])+int(a[-1,-1,3]))
    print(os.path.basename(p),im.size,'n',n,'ms',sum(D),'x',x0,x1,'y',y0,y1,'rojo min/max',min(red),max(red),'esquinas',tr,'KB',os.path.getsize(p)//1024)
