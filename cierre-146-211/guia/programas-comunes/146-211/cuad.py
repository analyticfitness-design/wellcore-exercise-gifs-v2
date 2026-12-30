"""Cuatro apoyos: vacuum y gato-vaca. python3 cuad.py [vacuum|gato] [h|m]"""
import sys,numpy as np,cv2
from reparar import leer,guardar,verde
from pose import *
import orilla
C=dict(
 h=dict(src='patada-de-gluteo-en-cuadrupedia',cuello=(150,258),
  cab=[(76,206),(64,278),(116,298),(112,226),(40,250),(90,250)],
  col=[(148,236),(188,217),(218,220),(248,233),(280,246),(308,257)],                       # espalda
  vie=[(207,328),(230,328),(256,328),(280,331)],                                            # abdomen
  pel=[(320,262),(352,266),(390,302),(384,394),(300,394),(296,330),(340,330)],cad=(345,350),
  hom=[(165,275),(195,290)],fijo=[(172,394),(160,494),(128,510),(92,512),(128,466),(104,468),(186,440),(148,440),(324,492),(296,450),(345,440),(416,458),(480,422),(512,494),(480,470),(370,480),(480,404)],
  mus=[[(243,300),(262,290),(288,296),(302,308),(299,326),(282,329),(258,325),(244,320)]],esp=[[(192,222),(225,226),(262,241),(306,262),(303,284),(262,270),(225,252),(192,244)]],lum=[[(214,300),(240,292),(300,300),(302,330),(240,328),(212,326)]]),
 m=dict(src='patada-de-gluteo-en-cuadrupedia-mujer',cuello=(145,290),
  cab=[(72,223),(60,315),(92,327),(96,219),(30,268),(80,275),(108,250)],
  col=[(140,275),(160,277),(196,279),(232,287),(262,296),(288,302)],
  vie=[(205,381),(228,379),(246,368),(278,368)],
  pel=[(306,303),(344,303),(396,355),(388,402),(296,402),(296,376),(345,350)],cad=(345,375),
  hom=[(150,320),(180,330)],fijo=[(164,439),(164,535),(128,551),(92,552),(112,527),(84,527),(140,500),(184,470),(324,541),(296,470),(350,480),(370,440),(416,519),(464,467),(524,535),(480,520),(400,530)],
  mus=[[(243,335),(262,326),(288,334),(284,364),(264,367),(244,363)]],esp=[[(228,289),(262,298),(294,304),(290,331),(262,325),(230,317)],[(150,281),(172,280),(192,284),(206,300),(196,312),(176,300),(156,294)]],lum=[[(236,320),(290,320),(284,368),(238,368)]]))
def base(q):
    c=C[q];F,_=leer('g/'+c['src']+'.webp');f=verde(F[0][None])[0];H,W=f.shape[:2]
    s=(f[...,3]>60).astype(np.uint8);n,l,st,_=cv2.connectedComponentsWithStats(s);k=1+np.argmax(st[1:,4]);f[...,3][cv2.dilate((l==k).astype(np.uint8),np.ones((3,3)))==0]=0
    return c,orilla.orilla(f)
def luz(p,c,v,som,giro=0):
    """v: músculo encendido; som: hundimiento del abdomen (sombra)."""
    H,W=p.shape[:2];sat=(p[...,0]-p[...,2]);pi=cv2.GaussianBlur((sat>28).astype(np.float32),(0,0),1.2);t=p/255.
    m=pol(H,W,c['mus'],7)*pi
    if v>.02:t=encender(t.astype(np.float32),[(m,fibras((H,W),20),.9)],v)
    if som>.01:t=t.copy();t[...,:3]*=(1-.42*som*(pol(H,W,c['mus'],9)*pi)[...,None]*np.linspace(0,1,H)[:,None,None]**0)
    return (t*255).astype(np.float32)
def vacuum(q):
    c,f=base(q);p=pre(f);n=108;o=[];P=c['cab']+c['col']+c['vie']+c['pel']+c['hom']+c['fijo'];iv=len(c['cab'])+len(c['col'])
    S=np.array(c['mus'][0]);y0=S[:,1].min()
    for i in range(n):
        d=ciclo(i,n,(0,0),(.17,-1),(.37,1),(.80,1),(.96,0))+.035*np.sin(6*np.pi*i/n);Q=np.array(P,float)
        amp=(17 if q=='h' else 16);nc=len(c['cab']);Q[:nc]=gira(c['cab'],c['cuello'],1.8*d,dy=1.5*d);Q[nc:iv,1]+=1.6*d*np.array([1,1,1,.8,.4,.1]);w=[.35,.9,1.,.75] if q=='h' else [.0,.25,1.,.85]
        for k in range(4):Q[iv+k,1]-=(d*amp if d>0 else d*10)*w[k]
        # el costado acompaña a medias
        ex=[(np.mean(S[:,0]),y0-6)];P2=P+ex;Q2=np.vstack([Q,[(ex[0][0],ex[0][1]-max(d,0)*2)]])
        g=luz(p,c,.3+max(d,0)*.65,max(d,0)*.55);o.append(des(deforma(g,P2,Q2)))
    return np.stack(o),n
def gato(q):
    c,f=base(q);p=pre(f);n=132;o=[];G=c['cab'];N=c['cuello']
    up=np.array([[10,14,22,34,36,24],[9,14,22,30,30,20]][q=='m'],float);dn=np.array([[4,10,22,34,33,15],[4,10,20,29,28,14]][q=='m'],float)
    vu=np.array([16,28,34,26.]) if q=='h' else np.array([14,22,30,24.]);vd=np.array([12,24,31,21.]) if q=='h' else np.array([10,20,27,18.])
    P=G+c['col']+c['vie']+c['pel']+c['hom']+c['fijo']
    for i in range(n):
        d=ciclo(i,n,(0,0),(.22,1),(.36,1),(.72,-1),(.86,-1),(1,0))+.03*np.sin(6*np.pi*i/n);a,b=max(d,0),max(-d,0)
        he=gira(G,N,-24*a+20*b if q=='h' else -20*a+22*b,dx=4*a-3*b,dy=2*a+4*b)
        col=[(x,y-u*a+v*b) for (x,y),u,v in zip(c['col'],up,dn)];vie=[(x,y-u*a+v*b) for (x,y),u,v in zip(c['vie'],vu,vd)]
        pe=gira(c['pel'],c['cad'],-0+(11*a-13*b),dy=-3*a+2*b)
        pc=gira(c['col'],c['cad'],11*a-13*b,dy=-3*a+2*b);w=[0,0,0,.08,.4,.9]
        col=[(p_[0]*(1-t)+r_[0]*t,p_[1]*(1-t)+r_[1]*t) for p_,r_,t in zip(col,pc,w)]
        pv=gira(c['vie'],c['cad'],11*a-13*b,dy=-3*a+2*b);vie=vie[:-1]+[tuple(np.array(vie[-1])*.6+np.array(pv[-1])*.4)]
        ho=[(x,y-9*a+6*b) for x,y in c['hom']]
        g=luz(p,dict(c,mus=c['esp']) if 'esp' in c else c,.35+.6*abs(d),0);o.append(des(deforma(g,P,he+col+vie+pe+ho+c['fijo'])))
    return np.stack(o),n
N=dict(vacuum='vacuum-en-cuadrupedia',gato='gato-y-vaca')
if __name__=='__main__':
    for a in sys.argv[1].split(','):
        for q in sys.argv[2]:
            G,n=globals()[a](q);guardar(G,[42,42,41]*(n//3),f'r1/{N[a]}{"-mujer" if q=="m" else ""}.webp',90);print(a,q)
