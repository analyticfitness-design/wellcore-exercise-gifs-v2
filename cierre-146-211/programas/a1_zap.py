"""completa cortes rectos de zapato sobre el webp ya hecho. python3 a1_zap.py banda|frances"""
import sys,numpy as np,cv2
from PIL import Image
from reparar import guardar
def hoja(F,c,o):
    k=640/(c[2]-c[0]);h=int((c[3]-c[1])*k);G=Image.new('RGB',(1920,h*2))
    for j in range(6):
        q=Image.fromarray(F[j*len(F)//6]).crop(c).resize((640,h),3);b=Image.new('RGBA',q.size,(200,220,200,255));b.alpha_composite(q);G.paste(b.convert('RGB'),(j%3*640,j//3*h))
    G.save(o)
def lee(r):
    im=Image.open(r);F=[];D=[]
    for i in range(im.n_frames):im.seek(i);im.load();F.append(np.asarray(im.convert('RGBA')).copy());D.append(im.info['duration'])
    return F,D
C={'banda':('va1/antes/curl-de-biceps-con-banda.webp','rA/curl-de-biceps-con-banda.webp',(290,610,390,680),[(326,632),(331,635.5),(337,640),(343,644.3),(349,647.6),(355,650),(360,652.5),(364,656),(360,660),(345,660),(334,655),(328,645)]),
 'frances':('rB/press-frances-con-barra-ez.webp','rA/press-frances-con-barra-ez.webp',(490,500,560,560),[(528,527.6),(534,530.2),(539,533),(542.6,536.2),(545,539.8),(545.6,543),(544.4,545.4),(542.6,546.6),(538,545),(532,541)])}
def relleno(f,L):
    H,W=f.shape[:2];m=np.zeros((H*4,W*4),np.uint8);cv2.fillPoly(m,[np.round(np.array(L)*4+1.5).astype(np.int32)],255);m=cv2.resize(m,(W,H),interpolation=cv2.INTER_AREA).astype(np.float32)/255;m=cv2.GaussianBlur(m,(0,0),.6)[...,None]
    a=f[...,3:].astype(np.float32)/255;p=f[...,:3]*a;lum=f[...,:3].max(-1);Y=np.mgrid[:H,:W][0]
    # donde ya hay zapato o banda opacos, se conserva; el resto recibe negro con un brillo leve
    s=np.clip((a-.97)/.03,0,1);col=np.array([24,24,26.] if L[0][0]>500 else [19,19,20.],np.float32);t=m*(1-s);p=p*(1-t)+col*t;a=a*(1-t)+t
    return np.dstack([np.clip(p/np.maximum(a,1e-3),0,255),a*255]).round().astype(np.uint8)
if __name__=='__main__':
    s,o,c,L=C[sys.argv[1]];F,D=lee(s);print(len(F),sum(D),F[0].shape);hoja(F,c,f'va1/{sys.argv[1]}_antes.png')
    if L:
        F=[relleno(f,L) for f in F];guardar(F,D,o,92);F,D=lee(o);print(len(F),sum(D));hoja(F,c,f'va1/{sys.argv[1]}_despues.png')
