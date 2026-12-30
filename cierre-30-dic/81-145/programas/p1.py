from comun import *
for e,d in [('101-mujer','press-de-banca-plano-en-smith'),('140-mujer','curl-predicador-con-barra'),('143-mujer','curl-bayesian-en-polea')]:
    im=Image.open(f'dann-{d}.webp')
    P=[]
    for i in range(1,6):
        p,f=pose(e,i); P.append(p); np.save(f'prep/{e}-{i}.npy',p)
        cuadro=L[f'{e}/pose{i}']['cuadro']; im.seek(cuadro); ref=np.array(im.convert('RGBA').resize((560,752),Image.LANCZOS)).astype(np.float32)
        a1=(p[...,3]>128); a2=ref[...,3]>128
        # corrimiento de la máquina respecto de Dann: solo gris neutro
        def gris(q,a): 
            c=des(q) if q.max()>0 else q
            return ((np.abs(c[...,0].astype(int)-c[...,2])<10)&a&(c[...,:3].mean(-1)>60)).astype(np.float32)
        g1=gris(p,a1); g2=gris(pre(ref),a2)
        (dx,dy),r=cv2.phaseCorrelate(g2,g1)
        print(e,i,'fuera',f,'corrimiento',round(dx,2),round(dy,2),'r',round(r,2),'area',int(a1.sum()),int(a2.sum()))
    Image.fromarray(np.hstack([sobre(des(p)) for p in P])).save(f'prep/{e}-recorte.png')
