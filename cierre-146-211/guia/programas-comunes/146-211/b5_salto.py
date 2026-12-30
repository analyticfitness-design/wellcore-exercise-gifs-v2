# b5_salto.py archivo...: diferencia cuadro a cuadro (busca saltos sueltos = un pico aislado)
import sys,numpy as np;from PIL import Image
for r in sys.argv[1:]:
    im=Image.open(r);F=[]
    for i in range(im.n_frames):
        im.seek(i);x=np.asarray(im.convert('RGBA').resize((280,376))).astype(float);F.append(x[...,:3]*x[...,3:]/255)
    d=np.array([np.abs(F[(i+1)%len(F)]-F[i]).mean() for i in range(len(F))])
    pico=max(range(len(d)),key=lambda i:d[i]-max(d[i-1],d[(i+1)%len(d)]))
    print(r.split('/')[-1],'n',len(F),'max %.2f cierre %.2f'%(d.max(),d[-1]),'pico aislado en',pico,'%.2f vs vecinos %.2f %.2f'%(d[pico],d[pico-1],d[(pico+1)%len(d)]))
    print(' '.join('%.1f'%v for v in d))
