import sys;sys.path.insert(0,'/home/user/wellcore-laravel/scripts/ejercicios/animar')
from reparar import leer;from PIL import Image,ImageDraw;import numpy as np
L='apertura-posterior-en-polea-a-un-brazo-mujer aperturas-de-pecho-con-banda-mujer curl-biceps-barra-ez-mujer curl-biceps-con-barra curl-biceps-con-barra-mujer curl-biceps-con-mancuerna-mujer curl-biceps-en-polea curl-femoral-en-polea elevacion-lateral-en-polea extension-de-triceps-en-polea-con-cuerda jalon-al-pecho-agarre-supino-mujer press-de-pecho-en-maquina press-de-pecho-inclinado-en-maquina-mujer press-militar-con-barra-de-pie remo-al-menton-con-barra remo-en-polea-con-banco-inclinado-mujer remo-inclinado-con-agarre-v sentadilla-en-smith toes-to-bar-mujer triceps-press sentadilla-con-barra-mujer'.split()
for a in range(0,len(L),2):
    S=Image.new('RGB',(2000,1500),(232,232,234));d=ImageDraw.Draw(S)
    for r,n in enumerate(L[a:a+2]):
        F,D=leer(f'g/{n}.webp');N=len(F);al=F[...,3].max(0)>60;ys,xs=np.nonzero(al);b=(xs.min(),ys.min(),xs.max(),ys.max());z=min(490/(b[2]-b[0]),710/(b[3]-b[1]))
        print(a//2,n,F.shape,b)
        for i in range(4):
            k=i*N//4;c=Image.fromarray(F[k]).crop(b);c=c.resize((int(c.width*z),int(c.height*z)),3);x0,y0=i*500,r*750+15;S.paste(c,(x0,y0),c)
            for x in range(b[0]//20*20+20,b[2],20):d.line((x0+(x-b[0])*z,y0,x0+(x-b[0])*z,y0+720),fill=(120,170,240) if x%100==0 else (205,215,232));(x%40==0) and d.text((x0+(x-b[0])*z,y0-12),str(x),fill='blue')
            for y in range(b[1]//20*20+20,b[3],20):d.line((x0,y0+(y-b[1])*z,x0+492,y0+(y-b[1])*z),fill=(120,170,240) if y%100==0 else (205,215,232));(y%40==0) and d.text((x0,y0+(y-b[1])*z),str(y),fill='blue')
            S.paste(c,(x0,y0),Image.fromarray((np.array(c)[...,3]*.8).astype(np.uint8)));d.text((x0+400,y0+4),f'c{k} {n[:14]}',fill='red')
    S.save(f'h/{a//2}.jpg',quality=90)
