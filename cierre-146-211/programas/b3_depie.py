"""186 hipopresivo de pie. python3 b3_depie.py h|m [foto]
Cuadro 0 de pogo-hops: rodillas flojas, brazos separados con los codos doblados; el abdomen se mete y las costillas se abren."""
import sys,numpy as np,cv2
from reparar import leer,guardar,verde
from pose import *
import orilla
from b3_acostado import poli,hueso,rota,sobre
H,W=752,560
Y,X=np.mgrid[:H,:W].astype(np.float32)

def carga(s,i):
    F,_=leer(f'g/{s}.webp');f=verde(F[i][None])[0]
    n,l,st,_=cv2.connectedComponentsWithStats((f[...,3]>40).astype(np.uint8));k=1+np.argmax(st[1:,4]);f[...,3][cv2.dilate((l==k).astype(np.uint8),np.ones((3,3)))==0]=0
    return f
def logo(f,b):
    e=f.shape[1]/560;x0,y0,x1,y1=[int(v*e) for v in b];r=f[y0:y1,x0:x1];c=r[...,:3].astype(int);m=cv2.dilate(((c.max(-1)>52)&(c.max(-1)-c.min(-1)<44)).astype(np.uint8),np.ones((5,5)));r[...,:3]=cv2.inpaint(r[...,:3].copy(),m,5,cv2.INPAINT_TELEA)

C=dict(
 h=dict(src='pogo-hops',n='hipopresivo-de-pie-postura-basica',eje=281.5,
   brazo=[(224,156),(196,163),(183,186),(176,204),(169,226),(164,250),(159,272),(156,292),(156,322),(153,342),(153,372),(163,389),(184,392),(199,382),(199,366),(190,348),(186,335),(192,320),(200,300),(200,280),(202,264),(206,254),(211,246),(214,238),(217,230),(218.5,220),(219,208),(216,200),(232,180)],
   suela=636,J=(209,184),E=(186.5,255),Wr=(171,340),re=18.5,corte=224,lat=([196,204,210,232,238,244,252,262],[216,218,222,222,220,223,227,228]),
   web=[([(207,199),(226,199),(236,214),(236,260),(229,264),(222,255),(215,243),(210,230),(207,215)],None)],ext=[(207,199),(207,215),(210,230),(215,243),(222,255),(229,264)],Wn=(12,68),ang=13,kw=.62,logos=[],
   baja=9,piernas=[((244,330),(0,9)),((320,330),(0,9)),((282,345),(0,9)),((230,390),(-2,8)),((332,390),(2,8)),((262,455),(-4,5)),((230,455),(-4,5)),((303,455),(4,5)),((336,455),(4,5)),((240,530),(-2,2)),((325,530),(2,2)),((236,615),(0,0)),((328,615),(0,0)),((230,660),(0,0)),((335,660),(0,0))],
   # cintura y costillas (coordenadas de pie, sin bajar): (punto, hundido, toma de aire)
   mueve=[((230,238),(-6,-3),(-2,-1)),((229,254),(1,-4),(-2,0)),((229,270),(11,-5),(-3,0)),((228,285),(14,-5),(-3,0)),((228,300),(11,-4),(-2,0)),((226,312),(5,-2),(-1,0)),
          ((333,238),(6,-3),(2,-1)),((334,254),(-1,-4),(2,0)),((334,270),(-11,-5),(3,0)),((335,285),(-14,-5),(3,0)),((335,300),(-11,-4),(2,0)),((337,312),(-5,-2),(1,0)),
          ((282,283),(0,-9),(0,3)),((282,305),(0,-4),(0,1)),((282,256),(0,-7),(0,2)),((282,235),(0,-6),(0,-1)),((255,272),(7,-6),(-1,1)),((309,272),(-7,-6),(1,1)),((240,211),(-3,-5),(-1,-1)),((325,210),(3,-5),(1,-1)),((282,200),(0,-4),(0,-1))],
   fijo=[(282,318),(245,317),(320,317),(218,200),(346,200),(215,160),(350,160),(282,130),(282,90),(282,60),(190,250),(175,300),(170,360),(374,250),(390,300),(394,360)],
   mus=[[(226,262),(244,276),(262,289),(282,292),(302,289),(320,276),(338,262),(337,290),(336,312),(320,317),(282,321),(244,317),(227,312),(227,288)]],
   somb=[(282,262,24,18,.46),(236,282,10,24,.26),(327,282,10,24,.26),(282,303,28,9,.16)],reb=[(254,248,18,5,.30,36),(310,248,18,5,.30,-36)]),
 m=dict(src='pogo-hops-mujer',n='hipopresivo-de-pie-postura-basica-mujer',eje=282,
   brazo=[(233,130),(214,138),(206,160),(203,190),(199,214),(193,240),(189,265),(184,290),(180,312),(176,332),(179,350),(188,362),(200,366),(208,356),(208,340),(205,328),(205,314),(209,295),(216,272),(223,246),(227,227),(229,213),(231,203),(232,190),(231,175),(229,160),(232,150),(240,146)],
   J=(224,147),E=(210.5,233),Wr=(195,314),re=13,corte=190,lat=([170,175,184,192,200,207,216,230,240],[231,231,232,233,235,238,242,243,238]),
   web=[([(225,156),(238,156),(242,170),(242,183),(237,188),(232,180),(227,170)],None)],ext=[(225,156),(227,170),(232,180),(237,188)],Wn=(12,66),ang=14,kw=.45,logos=[(236,142,256,163),(226,270,248,294)],
   baja=8,piernas=[((244,305),(0,8)),((320,305),(0,8)),((282,318),(0,8)),((236,380),(-2,7)),((328,380),(2,7)),((266,440),(-4,4)),((236,440),(-4,4)),((300,440),(4,4)),((328,440),(4,4)),((244,520),(-2,2)),((320,520),(2,2)),((240,610),(0,0)),((325,610),(0,0)),((235,655),(0,0)),((330,655),(0,0))],
   mueve=[((243,190),(-5,-3),(-2,-1)),((244,206),(2,-4),(-2,0)),((245,218),(8,-4),(-2,0)),((243,231),(9,-4),(-3,0)),((239,244),(5,-3),(-2,0)),((235,254),(2,-1),(-1,0)),
          ((321,190),(5,-3),(2,-1)),((320,206),(-2,-4),(2,0)),((319,218),(-8,-4),(2,0)),((321,231),(-9,-4),(3,0)),((326,244),(-5,-3),(2,0)),((331,254),(-2,-1),(1,0)),
          ((283,237),(0,-7),(0,2)),((283,250),(0,-3),(0,1)),((283,213),(0,-6),(0,1)),((264,218),(5,-5),(-1,0)),((302,218),(-5,-5),(1,0)),((245,170),(-3,-5),(-1,-1)),((320,170),(3,-5),(1,-1)),((283,185),(0,-4),(0,-1))],
   fijo=[(283,262),(250,262),(316,262),(225,150),(342,150),(240,120),(326,120),(283,90),(283,60),(283,35),(200,230),(190,290),(188,350),(366,230),(376,290),(378,350)],
   mus=[[(241,212),(254,223),(268,229),(283,231),(298,229),(312,223),(325,212),(322,232),(328,250),(312,255),(283,258),(254,255),(236,250),(242,232)]],
   somb=[(283,213,18,12,.42),(249,230,8,18,.24),(316,230,8,18,.24),(283,247,22,8,.14)],reb=[(264,206,13,4,.26,32),(302,206,13,4,.26,-32)]),
 )

def figura(q):
    """pone los brazos en postura: separados y con los codos doblados"""
    c=C[q];f=carga(c['src'],0)
    for b in c['logos']:logo(f,b)
    p=pre(f);eh=f.shape[1]/560
    if f.shape[1]!=W:p=cv2.resize(cv2.GaussianBlur(p,(0,0),.3*eh),(W,H),interpolation=cv2.INTER_AREA)
    if c.get('suela'):
        a=p[...,3];s_=cv2.morphologyEx(((a>26)&(Y>c['suela'])).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5)))
        nb=np.clip((cv2.GaussianBlur(s_.astype(np.float32),(0,0),.8)-.3)/.45,0,1)*255;falta=np.clip(nb-a,0,255)*(Y>c['suela'])
        p=p+np.dstack([falta*.80,falta*.80,falta*.81,falta]).astype(np.float32)
    ej=c['eje'];esp=lambda L:[(2*ej-x,y) for x,y in L];quitar=np.zeros((H,W),np.float32);capas=[]
    J,E,Wr=[np.array(c[k],float) for k in('J','E','Wr')]
    for lado in(1,-1):
        P=c['brazo'] if lado==1 else esp(c['brazo']);Jl,El,Wl=[v if lado==1 else np.array((2*ej-v[0],v[1])) for v in(J,E,Wr)]
        br=poli(H,W,P,.7);quitar=np.maximum(quitar,br*np.clip((Y-c['corte'])/8,0,1))
        ly,lx=c['lat'];xl=np.interp(Y[:,0],ly,lx)[:,None];xx=X if lado==1 else 2*ej-X
        quitar=np.maximum(quitar,np.clip((xl-xx)/1.5+.5,0,1)*np.clip((Y-ly[0])/3,0,1)*np.clip((ly[-1]-Y)/3,0,1))
        cir=poli(H,W,[],2.6,[(El[0],El[1],c["re"])])
        arriba=p*(br*np.maximum(np.clip((El[1]-3-Y)/3,0,1),cir))[...,None]
        ante=p*(br*np.maximum(np.clip((Y-El[1]-3)/3,0,1),cir))[...,None]
        ang=c['ang']*lado;E2=np.array(gira([El],Jl,ang)[0]);W2=E2+np.array((c['Wn'][0]*lado,c['Wn'][1]))
        a2=rota(arriba,Jl,-ang)
        capas.append(sobre(hueso(ante,El,Wl,E2,W2),a2))
    torso=p*(1-quitar)[...,None]
    # el dorsal (o el costado del top) une el brazo abierto con el tronco
    web=np.zeros((H,W,4),np.float32);ej=c['eje'];ly,lx=c['lat']
    for P_,col in c['web']:
        for lado in(1,-1):
            z=poli(H,W,P_ if lado==1 else [(2*ej-x,y) for x,y in P_],.8)
            corte=np.interp(Y[:,0],ly,lx)[:,None].astype(np.float32);xs=X if lado==1 else 2*ej-X
            fuente=np.where(xs<corte+3,2*(corte+3)-xs,xs).astype(np.float32);fx=fuente if lado==1 else (2*ej-fuente).astype(np.float32)
            t=cv2.remap(p,fx,Y,cv2.INTER_LINEAR);al=np.maximum(t[...,3],1)
            rgb_=cv2.GaussianBlur(np.clip(t[...,:3]*255/al[...,None],0,255),(0,0),.7)
            borde=np.interp(Y[:,0],[p_[1] for p_ in c['ext']],[p_[0] for p_ in c['ext']])[:,None]
            som_=.50+.44*np.clip((xs-borde)/15,0,1)
            t=np.dstack([rgb_*som_[...,None]*z[...,None],z*255]).astype(np.float32);web=sobre(t,web)
    r=sobre(capas[1],sobre(capas[0],sobre(torso,web)))
    # rodillas flojas: baja el tronco, las rodillas se abren un poco, los pies quietos
    b=c['baja'];arr=[(x,y) for x in(150,215,282,350,415) for y in(40,120,200,260)]+[(150,330),(415,330),(170,390),(395,390)]
    P=arr+[a for a,_ in c['piernas']];Q=[(x,y+b) for x,y in arr]+[(a[0]+d[0],a[1]+d[1]) for a,d in c['piernas']]
    return deforma(r.astype(np.float32),P,Q)

def go(q,foto=False):
    c=C[q];base=figura(q);b=c['baja'];n=120;o=[];A=lambda t:(t[0],t[1]+b)
    rgb=des(base);sat=rgb[...,0].astype(int)-rgb[...,2];pi=cv2.GaussianBlur(((sat>26)&(rgb[...,3]>200)).astype(np.float32),(0,0),1.)
    mm=pol(H,W,[[A(t) for t in z] for z in c['mus']],5)*pi;fb=fibras((H,W),3,fino=1.7,largo=28)
    som=np.zeros((H,W),np.float32);luz_=np.zeros((H,W),np.float32)
    for x,y,a,bb,f in c['somb']:som=np.maximum(som,f*np.exp(-((X-x)/a)**2-((Y-y-b)/bb)**2))
    for x,y,a,bb,f,ang in c['reb']:
        t=np.radians(ang);u=(X-x)*np.cos(t)-(Y-y-b)*np.sin(t);v_=(X-x)*np.sin(t)+(Y-y-b)*np.cos(t);luz_=np.maximum(luz_,f*np.exp(-(u/a)**2-(v_/bb)**2))
    P=[A(a) for a,_,_ in c['mueve']]+[A(t) for t in c['fijo']]+[(150,500),(415,500),(282,420),(100,100),(460,100),(100,400),(460,400),(282,640)]
    fij=P[len(c['mueve']):]
    for i in ([0,66] if foto else range(n)):
        t_=i/n
        # respira, suelta todo el aire, abre las costillas y sostiene
        d=ciclo(i,n,(0,0),(.13,-.8),(.25,.15),(.30,.18),(.47,1),(.80,1),(.975,0));v,r=max(d,0),max(-d,0)
        h=v+.035*np.sin(2*np.pi*t_*3)*max(v-.5,0)*2
        tx=encender(base/255.,[(mm,fb,.9)],.34+.66*v).astype(np.float32)
        s_=np.clip((v-.1)/.9,0,1)
        tx[...,:3]*=(1-(s_*som*pi)[...,None]*np.array([.78,1.0,1.1],np.float32)+(s_*luz_*pi)[...,None]);tx[...,:3]=np.minimum(tx[...,:3],tx[...,3:])
        Q=[(A(a)[0]+m_[0]*h*(c['kw'] if (a[0]-c['eje'])*m_[0]<0 else 1)+r*z[0],A(a)[1]+m_[1]*h+r*z[1]) for a,m_,z in c['mueve']]+fij
        g=deforma((tx*255).astype(np.float32),P,Q)
        g[...,:3]=np.minimum(g[...,:3],g[...,3:]);o.append(orilla.orilla(des(g)))
    guardar(np.stack(o),80 if foto else [42,42,41]*(n//3),(f'v/b3_f_{c["n"]}' if foto else f'rF/{c["n"]}')+'.webp',90)
if __name__=='__main__':
    for q in sys.argv[1]:go(q,len(sys.argv)>2)
