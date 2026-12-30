import numpy as np
from PIL import Image
for e,refs in [('press-de-banca-plano-en-smith',[0,5,9,12,16]),('curl-predicador-con-barra',[0,11,14,17,24]),('curl-bayesian-en-polea',[0,8,11,14,19])]:
    im=Image.open(f'dann-{e}.webp'); F=[]
    for k in range(im.n_frames):
        im.seek(k); a=np.array(im.convert('RGBA')).astype(np.float32)
        F.append(a[::2,::2,:3]*(a[::2,::2,3:]/255))
    R=[F[r] for r in refs]
    # fase continua: punto de la polilinea de poses mas cercano
    out=[]
    for k,f in enumerate(F):
        d=[np.abs(f-r).mean() for r in R]
        i=int(np.argmin(d))
        out.append((k,i+1,round(float(d[i]),1),round(float(np.abs(f-F[0]).mean()),1)))
    print(e); print(' '.join(f'{k}:{p}({d0})' for k,p,_,d0 in out))
