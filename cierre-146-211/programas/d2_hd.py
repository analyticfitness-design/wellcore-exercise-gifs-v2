"""sentadilla profunda (hombre): la cadera y el tren superior bajan por debajo de las rodillas (pies y rodillas quietos).
Toma los cuadros ya compuestos de /tmp/d2_h3/v2 y los separa en tren superior / piernas.  python3 d2_hd.py a b | prueba k..."""
import sys,os,numpy as np,cv2
from b5_com import *
from pose import ciclo,deforma
from d2_h import TRK
from d2_ha3 import plan
DELTA=32.
# borde del tren superior en el cuadro mas hondo (cabeza, camiseta, brazos y codos)
UP=[(40,0),(40,440),(160,440),(172,470),(178,481),(190,484.5),(208,482.5),(218,479.5),(225,482),(232,486),(245,492),(280,495),(310,492),
    (322,486),(330,483),(340,487),(347,483.5),(353,474),(359,465),(366,452),(379,420),(520,420),(520,0)]
def hondo(u):
    f=float(np.clip((u-.45)/.55,0,1));return f*f*(3-2*f)
def baja(d,k):
    s,u,env,resp,v=plan(k);f=hondo(u)
    if f<=.004:return d
    e=DELTA*f
    dx,dy=[float(np.interp(s,range(len(TRK)),[t_[c] for t_ in TRK])) for c in (0,1)]
    p=pre(d).astype(np.float32)
    sup=(p*poli([(x+dx,y+dy) for x,y in UP],.8)[...,None]).astype(np.float32)
    inf=(p*(1-poli([(x+dx,y+dy-2.5) for x,y in UP],.8))[...,None]).astype(np.float32)
    P_=[];Q_=[]
    def pon(q,mx,my,hy=.7):
        x,y=q;y=y+dy*(1 if y<525 else hy*.6);P_.append((x+dx,y));Q_.append((x+dx+mx,y+my))
    for q in [(240,500),(262,498),(290,497),(312,497),(250,530),(285,535),(300,540),(275,552)]:pon(q,0,e)
    for q in [(362,490),(372,508),(375,522),(368,538),(362,552),(352,498),(358,515)]:pon(q,3*f,e*.55)
    for q in [(222,492),(330,490),(228,548),(320,552)]:pon(q,0,e*.5)
    for q in [(160,505),(152,532),(180,492),(170,515),(338,495),(345,505),(340,522)]:pon(q,(-7 if q[0]<260 else 7)*f,0)
    for q in [(170,562),(195,592),(338,580),(345,605)]:pon(q,0,0)
    FX=[(185,600),(215,640),(170,665),(222,690),(325,640),(355,645),(315,690),(385,680),(60,100),(500,100),(60,300),(500,300),(60,720),(500,720),(280,740),(280,30),(270,640),(90,520),(470,520)]
    inf=deforma(inf,P_+FX,Q_+FX)
    sup=mov(sup,(0,e))
    o=sobre(sup,np.nan_to_num(inf).astype(np.float32))
    r=fin(o.astype(np.float32));r[...,3][r[...,3]<10]=0
    return r
if __name__=='__main__':
    os.makedirs('/tmp/d2_h4',exist_ok=True)
    if sys.argv[1]=='prueba':
        from PIL import Image
        S=[]
        for k in map(int,sys.argv[2:]):
            r=baja(np.load(f'/tmp/d2_h3/v2/o{k}.npy').astype(np.uint8),k)
            im=Image.fromarray(r,'RGBA');q=Image.new('RGBA',im.size,(225,222,215,255));q.alpha_composite(im)
            S.append(q.convert('RGB').crop((110,250,450,720)).resize((510,705),Image.LANCZOS))
        G=Image.new('RGB',(520*len(S),705),'magenta')
        for i,x in enumerate(S):G.paste(x,(520*i,0))
        G.save('v/d2_t_hd.png')
    else:
        a,b=map(int,sys.argv[1:3])
        for k in range(a,b):np.save(f'/tmp/d2_h4/o{k}.npy',baja(np.load(f'/tmp/d2_h3/v2/o{k}.npy').astype(np.uint8),k))
        print('listo',a,b)
