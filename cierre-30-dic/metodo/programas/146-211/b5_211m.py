"""211 mujer: sentadilla profunda sostenida con el air-squat-mujer (cuadros 60->36, pies iguales).
python3 b5_211m.py [foto]   (repetir hasta que escriba el archivo: guarda intermedios en /tmp)"""
import sys,os,time
from b5_com import *
from b5_rojo import limpia
from pose import ciclo,deforma
import a1_vfi as V

ZR=[(60,440),(470,440),(470,620),(60,620)]
LOGO={60:(355,340),52:(381,371),46:(394,422),36:(403,484)}
TOP={60:(265,191),52:(262,246),46:(264,317),36:(274,383)}   # marca blanca del top
PIES=[[(150,668),(168,640),(205,612),(250,610),(282,640),(286,668),(270,700),(200,716),(150,712)],
      [(318,700),(334,660),(374,645),(418,650),(440,700),(430,735),(340,735)]]
# aductores por cuadro fuente (mismo orden de puntos)
L={60:[(296,384),(318,400),(314,426),(302,452),(294,462),(288,444),(284,420),(284,396)],
   52:[(314,420),(334,440),(318,458),(296,474),(280,478),(288,462),(298,446),(304,428)],
   46:[(318,476),(328,498),(304,509),(268,512),(244,508),(256,494),(280,490),(298,482)],
   36:[(314,510),(324,546),(304,553),(272,546),(248,528),(262,526),(284,524),(300,516)]}
R={60:[(326,386),(340,390),(340,420),(336,452),(332,468),(326,446),(321,414),(320,394)],
   52:[(344,420),(362,428),(356,450),(346,478),(338,488),(336,468),(338,444),(342,428)],
   46:[(320,468),(336,462),(342,476),(336,492),(328,504),(318,498),(314,486),(316,474)],
   36:[(316,498),(328,492),(332,504),(330,520),(326,536),(318,530),(314,516),(314,506)]}
CL=sorted(L)
def interp(T,k):
    return np.array([[np.interp(k,CL,[T[c][j][d] for c in CL]) for d in (0,1)] for j in range(len(T[36]))])

_C={}
def cuadro_fuente(i):
    if i not in _C:
        f=carga('air-squat-mujer',i)
        if i<=43:f=limpia(f,ZR,(160,520,205,600))
        xs=[LOGO[c][0] for c in CL];ys=[LOGO[c][1] for c in CL]
        cx,cy=np.interp(i,CL,xs),np.interp(i,CL,ys)
        m=poli([(cx-11,cy-11),(cx+11,cy-11),(cx+11,cy+11),(cx-11,cy+11)],0)>.5
        v=f[...,:3].astype(int).max(-1);q=cv2.dilate(((v>58)&m).astype(np.uint8),np.ones((3,3)))*m
        f[...,:3]=cv2.inpaint(f[...,:3].copy(),q.astype(np.uint8),4,cv2.INPAINT_TELEA)
        cx,cy=np.interp(i,CL,[TOP[c][0] for c in CL]),np.interp(i,CL,[TOP[c][1] for c in CL])
        m=poli([(cx-8,cy-10),(cx+8,cy-10),(cx+8,cy+10),(cx-8,cy+10)],0)>.5
        z=f[...,:3].astype(int);q=(z.max(-1)>62)&(z.max(-1)-z.min(-1)<48)&m&(f[...,3]>60)
        q=cv2.dilate(q.astype(np.uint8),np.ones((3,3)))*m
        f[...,:3]=cv2.inpaint(f[...,:3].copy(),q.astype(np.uint8),3,cv2.INPAINT_TELEA)
        _C[i]=pre(f).astype(np.float32)
    return _C[i]
def fuente(k):
    a=int(np.floor(k));t=k-a
    if t<.04:return cuadro_fuente(a)
    if t>.96:return cuadro_fuente(a+1)
    r=f'/tmp/b5_211m_v2_{int(round(k*100))}.npy'
    if os.path.exists(r):return np.load(r).astype(np.float32)
    o=V.medio(cuadro_fuente(a),cuadro_fuente(a+1),float(t)).astype(np.float32);np.save(r,o.astype(np.float16));return o

VAI=[((300,250),(0,6)),((318,330),(0,6)),((320,400),(0,6)),((330,470),(0,6)),((390,520),(1,5)),((110,335),(0,6)),((200,345),(0,6)),((280,350),(0,6)),((180,505),(-5,1)),((355,525),(5,1))]
FIJO=[(180,690),(240,660),(360,715),(400,680),(215,620),(375,620),(30,100),(540,100),(30,450),(540,450),(30,740),(540,740),(280,740),(280,60),(280,640)]

def cuadro(k,sw,v,ref,mp,fib):
    o=fuente(k).astype(np.float32)
    o=o*(1-mp)+ref*mp
    m=np.clip(poli(interp(L,k),3.5)+poli(interp(R,k),3),0,1)
    al=np.maximum(o[...,3:],1e-3);lum=(o[...,:3]/al*255)@np.array([.3,.59,.11],np.float32)
    tela=cv2.GaussianBlur((lum<55).astype(np.float32),(0,0),1.5)
    m=m*np.clip((o[...,3]-60)/180,0,1)
    pn=(musculo.encender((o/255.).astype(np.float32),[(m*(1-tela),fib,.92)],v)*255).astype(np.float32)
    al=np.maximum(pn[...,3:],1e-3);rgb=pn[...,:3]/al
    Ls=cv2.GaussianBlur((lum/255).astype(np.float32),(0,0),2.0);li=np.clip(1+(Ls-.09)*1.8+.07*np.clip(fib,-2,2),.6,1.22)
    rojo=np.dstack([.80*li**.8,.115*li,.115*li])
    w=np.clip(m*tela*.9*(.25+.75*v),0,1)[...,None]
    pn[...,:3]=np.clip(rgb*(1-w)+rojo*w,0,1)*pn[...,3:]
    if abs(sw)>.01:
        P=[p for p,d in VAI]+FIJO;Q=[(p[0]+d[0]*sw,p[1]+d[1]*sw) for p,d in VAI]+FIJO
        pn=deforma(pn,P,Q)
    return mov(pn,(20,0))

import json
_T={float(k):v for k,v in json.load(open('v/b5_211k.json')).items()}   # hecha con b5_211k.py
def plan(i,n):
    u=float(ciclo(i,n,(0,0),(.05,0),(.34,1.),(.76,1.),(.985,0)))
    d=35+u*176
    k=min(sorted(_T),key=lambda j:abs(_T[j]-d))      # avance parejo en pixeles (cabeza)
    t=i/n
    env=float(np.clip((t-.34)/.08,0,1)*np.clip((.76-t)/.08,0,1));env=env*env*(3-2*env)
    sw=env*np.sin(2*np.pi*(t-.34)/.21)
    sw+=.12*np.sin(2*np.pi*t*4)*(1-env)
    v=.4+.55*u+.08*env*np.sin(2*np.pi*(t-.34)/.21)
    return float(k),float(sw),float(min(1,max(.3,v)))

def go(foto=False):
    t0=time.time()
    ref=cuadro_fuente(36)
    pies=np.clip(sum(poli(p,.8) for p in PIES),0,1)
    top=min(min(y for x,y in p) for p in PIES)
    mp=(pies*np.clip((Y-top-4)/16,0,1))[...,None]
    fib=musculo.fibras((H,W),80,5,1.6,24)
    if foto:
        S=[fin(cuadro(k,0,.4+.55*(60-k)/24,ref,mp,fib)) for k in (60,52,46,40,36)]
        vista(S,'v/b5_211m.jpg');return
    n=114;P=[plan(i,n) for i in range(n)]
    for j,(k,sw,v) in enumerate(P):
        fuente(k)
        if time.time()-t0>48:print('falta, correr otra vez; voy en',j);return
    if time.time()-t0>25:print('intermedios listos, correr otra vez');return
    out=[fin(cuadro(k,sw,v,ref,mp,fib)) for k,sw,v in P]
    salva(out,'sentadilla-profunda-sostenida-mujer')
if __name__=='__main__':go(len(sys.argv)>1)
