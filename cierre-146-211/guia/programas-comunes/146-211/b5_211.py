"""211 sentadilla profunda sostenida. python3 b5_211.py h|m [foto]
Baja (RIFE entre cuadros limpios), sostiene con vaiven leve y sube; aductores en rojo; pies quietos."""
import sys,os,time
from b5_com import *
from pose import ciclo,deforma
import a1_vfi as V

def alinea(f,d):
    return des(warp(pre(f),[[1,0,d[0]],[0,1,d[1]]])) if d!=(0,0) else f

C=dict(
 h=dict(n='sentadilla-profunda-sostenida',
   pies=[[(150,605),(175,590),(215,578),(238,584),(252,600),(276,622),(274,668),(140,668),(136,640)],[(318,590),(350,583),(372,596),(408,636),(402,668),(318,668),(312,636)]],
   logos=[([(355,628),(384,626),(388,657),(357,660)],),([(349,602),(366,602),(366,616),(349,616)],)],
   cortes=[[(254,570),(285,570),(285,601),(254,601)],[(380,570),(410,570),(410,601),(380,601)]],
   musL=[[(246, 398), (258, 382), (274, 374), (284, 392), (273, 420), (259, 452), (245, 448), (245, 420)], [(205, 472), (224, 459), (246, 450), (264, 446), (272, 458), (264, 476), (248, 489), (226, 485)], [(207, 476), (226, 463), (248, 454), (266, 450), (274, 462), (266, 480), (250, 493), (228, 489)], [(207, 484), (226, 471), (248, 462), (266, 458), (274, 470), (266, 488), (250, 501), (228, 497)]],
   musR=[[(292,386),(304,378),(312,392),(309,420),(302,452),(296,436),(292,420),(290,400)],[(284,426),(296,418),(306,424),(300,438),(294,452),(286,466),(279,456),(280,438)],[(286,432),(298,422),(308,428),(302,442),(296,456),(288,470),(281,460),(282,444)],[(286,440),(298,434),(308,438),(302,450),(296,464),(288,478),(281,468),(282,452)]],
   # por clave (de pie, 37, 36, 35): cuadro, ajuste, centro de cintura, giro, escala, linea de cintura, piernas
   K=[(10,(8,10),(304,301),-13,1.06,[(150,330),(236,311),(262,299),(300,293),(330,291),(351,292),(368,272)]),
      (37,(2,-1),(322,389),0,1.02,[(150,408),(262,400),(283,414),(298,418),(341,406),(383,379),(448,376)]),
      (36,(2,-1),(327,395),0,1.01,[(150,414),(261,406),(282,420),(297,424),(340,412),(382,388),(447,382)]),
      (35,(0,0),(324,413),0,1.0,[(150,432),(264,424),(285,438),(300,442),(343,430),(385,406),(450,400)])],
   C35=(324,413),
   tronco=[(60,150),(500,150),(500,450),(262,450),(292,438),(284,424),(272,411),(246,408),(190,416),(175,423),(60,423)],
   brazo=[(230,377),(263,403),(280,414),(297,419),(310,416),(321,404),(339,383),(351,362),(340,320),(300,340),(250,345),(230,340)],
   # vaiven: (punto, desplazamiento)
   vai=[((280,200),(0,6)),((250,300),(0,6)),((320,300),(0,6)),((280,380),(0,6)),((230,330),(0,5)),((360,330),(0,5)),((330,420),(0,5)),((370,400),(1,4)),((190,465),(-5,1)),((345,470),(5,1)),((150,330),(0,5)),((410,330),(0,5))],
   fijo=[(180,640),(225,650),(340,640),(390,650),(200,580),(360,580),(60,100),(500,100),(60,400),(500,400),(60,700),(500,700),(280,700),(280,30)]),
)

LEGS_H={10:[(250,306),(262,297),(330,291),(349,291),(366,318),(374,345),(372,380),(366,420),(362,470),(378,540),(396,600),(425,680),(140,680),(150,600),(170,500),(192,440),(201,412),(207,401),(220,376),(231,356),(242,338)],
 37:[(236,394),(262,396),(300,404),(336,390),(378,372),(398,388),(412,420),(404,450),(385,480),(358,500),(362,540),(385,600),(425,680),(130,680),(150,600),(160,520),(158,470),(175,440),(200,425),(225,412)],
 36:[(236,408),(262,400),(300,412),(340,398),(380,382),(400,398),(416,436),(408,466),(388,492),(360,512),(365,545),(390,600),(425,680),(130,680),(150,600),(160,525),(158,475),(175,448),(200,438),(225,424)],
 35:[(236,416),(262,420),(300,434),(340,418),(382,398),(402,408),(418,444),(410,478),(390,500),(362,516),(368,545),(392,600),(425,680),(130,680),(150,600),(162,530),(160,480),(176,455),(200,444),(225,432)]}

def quita(p,z,umbral=62,ymax=999):
    m=poli(z,0)>.5;d=des(p);v=d[...,:3].astype(int)
    claro=((v.max(-1)>umbral)&(Y<ymax)&m).astype(np.uint8);claro=cv2.dilate(claro,np.ones((3,3)))*m
    d[...,:3]=cv2.inpaint(d[...,:3].copy(),claro.astype(np.uint8),4,cv2.INPAINT_TELEA);return pre(d).astype(np.float32)

def prepara(q):
    c=C[q];F=[pre(alinea(carga('squat-jump',k[0]),k[1])).astype(np.float32) for k in c['K']]
    F[0]=quita(F[0],[(328,374),(356,374),(356,400),(328,400)],40)     # logo del short (cuadro de pie)
    for z, in c['logos']:F[3]=quita(F[3],z,62,652)
    ref=F[3]
    L=[F[j]*poli(LEGS_H[k[0]],.8)[...,None] for j,k in enumerate(c['K'])]
    pies=np.clip(sum(poli(p,.8) for p in c['pies']),0,1)
    top=min(min(y for x,y in p) for p in c['pies'])
    fade=np.clip((Y-top-6)/16,0,1)
    T=ref*poli(c['tronco'],.8)[...,None];B=ref*poli(c['brazo'],.7)[...,None]
    return c,L,ref,(pies*fade)[...,None],T,B

def entre(P,s,q='h'):
    a=int(min(np.floor(s),len(P)-2));t=float(s-a)
    if t<1e-3:return P[a]
    if t>1-1e-3:return P[a+1]
    r=f'/tmp/b5_211{q}_{int(round(s*1000))}.npy'
    if os.path.exists(r):return np.load(r).astype(np.float32)
    o=V.medio(P[a],P[a+1],t).astype(np.float32);np.save(r,o.astype(np.float16));return o

def pose_(c,s):
    a=int(min(np.floor(s),len(c['K'])-2));t=s-a;A,B=c['K'][a],c['K'][a+1]
    mix=lambda i:np.array(A[i],float)*(1-t)+np.array(B[i],float)*t
    return mix(2),float(mix(3)),float(mix(4)),mix(5)

def tronco(c,T,B,s):
    w,g,e,linea=pose_(c,s);c0=np.array(c['C35'],float)
    t=rota(T,c['C35'],g,tuple(w-c0),e);b=rota(B,c['C35'],g,tuple(w-c0),e)
    P=[(0,linea[0][1])]+[(x,y+3) for x,y in linea]+[(560,linea[-1][1]),(560,0),(0,0)]
    t=t*poli(P,.7)[...,None]
    return sobre(b,t)

def musculo_(c,s,o,v):
    a=int(min(np.floor(s),len(c['musL'])-2));t=s-a
    Z=[]
    for k in ('musL','musR'):
        Z.append((np.array(c[k][a],float)*(1-t)+np.array(c[k][a+1],float)*t))
    m=np.clip(poli(Z[0],4)+poli(Z[1],4),0,1)
    al=np.maximum(o[...,3:],1e-3);rgb=o[...,:3]/al*255;L=rgb@np.array([.3,.59,.11],np.float32)
    tela=cv2.GaussianBlur((L<48).astype(np.float32),(0,0),1.5)
    m=m*np.clip((o[...,3]-60)/180,0,1)
    fib=c['fib']
    pn=o.copy();pn=musculo.encender((pn/255.).astype(np.float32),[(m*(1-tela),fib,.92)],v)
    al=np.maximum(pn[...,3:],1e-3);rgb=pn[...,:3]/al
    Ls=cv2.GaussianBlur((L/255).astype(np.float32),(0,0),2.0);lum=np.clip(1+(Ls-.09)*1.8+.07*np.clip(fib,-2,2),.6,1.22)
    rojo=np.dstack([.80*lum**.8,.115*lum,.115*lum])
    w=np.clip(m*tela*.95*(.25+.75*v),0,1)[...,None]
    rgb=rgb*(1-w)+rojo*w;pn[...,:3]=np.clip(rgb,0,1)*pn[...,3:]
    return (pn*255).astype(np.float32)

def cuadro(c,L,ref,mp,T,B,s,sw,v):
    o=entre(L,round(float(s),3),c['q']).astype(np.float32)
    o=o*(1-sum(poli(p,.8) for p in c['cortes']))[...,None]
    o=o*(1-mp)*(1-np.clip((Y-597)/4,0,1))[...,None]+ref*mp
    o=sobre(tronco(c,T,B,s),o)
    o=musculo_(c,s,o,v)
    if abs(sw)>.01:
        Pv=[p for p,d in c['vai']]+c['fijo'];Qv=[(p[0]+d[0]*sw,p[1]+d[1]*sw) for p,d in c['vai']]+c['fijo']
        o=deforma(o.astype(np.float32),Pv,Qv)
    return o

def plan(i,n,m,D=(0,90,98,116)):
    u=float(ciclo(i,n,(0,0),(.05,0),(.34,1.),(.76,1.),(.985,0)))
    s=float(np.interp(u*D[-1],D,range(len(D))))    # avance parejo en pixeles, no por clave
    t=i/n
    env=float(np.clip((t-.34)/.08,0,1)*np.clip((.76-t)/.08,0,1));env=env*env*(3-2*env)
    sw=env*np.sin(2*np.pi*(t-.34)/.21)
    sw+=.12*np.sin(2*np.pi*t*4)*(1-env)
    v=.4+.55*u+.08*env*np.sin(2*np.pi*(t-.34)/.21)
    return s,float(sw),float(min(1,max(.3,v)))

def go(q,foto=False):
    t0=time.time()
    c,L,ref,mp,T,B=prepara(q);c['q']=q;c['fib']=musculo.fibras((H,W),70,5,1.6,24);m=len(L)-1
    if foto:
        S=[fin(cuadro(c,L,ref,mp,T,B,s,0,.3+.7*s/m)) for s in (0,.5,1,1.5,2.4,m)]
        vista(S,f'v/b5_211{q}.jpg');return
    n=114;P=[plan(i,n,m) for i in range(n)]
    for k,(s,sw,v) in enumerate(P):      # primero las piernas intermedias, por tandas
        entre(L,round(s,3),q)
        if time.time()-t0>48:print('falta, correr otra vez; voy en',k);return
    if time.time()-t0>20:print('piernas listas, correr otra vez');return
    out=[fin(cuadro(c,L,ref,mp,T,B,s,sw,v)) for s,sw,v in P]
    for o in out:    # sin bruma suelta pegada al borde del lienzo
        b=np.ones(o.shape[:2],bool);b[5:-5,5:-5]=False;o[b&(o[...,3]<48)]=0
    salva(out,c['n']+('' if q=='h' else '-mujer'))
if __name__=='__main__':
    for q in sys.argv[1]:go(q,len(sys.argv)>2)

