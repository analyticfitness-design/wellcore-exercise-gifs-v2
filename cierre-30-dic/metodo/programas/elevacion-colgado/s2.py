from s1 import *
def persona(k):
    f=F[k].copy();s=f[...,:3].astype(int);y,x=np.mgrid[0:752,0:560];piel=(s[...,0]-s[...,2]>22);cl=s.max(-1)>112
    m=f[...,3]>60;m&=~((x<72)&(y>0));m&=~((x>488)&(y>150)&~(piel|cl))       # postes fuera
    n,l,st,_=cv2.connectedComponentsWithStats(m.astype(np.uint8));m=l==1+np.argmax(st[1:,4])
    if (x>488)[m].any():
        z=cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3)));m=np.where(x>486,z>0,m)
    a=cv2.GaussianBlur(m.astype(np.float32),(0,0),.7);return lz(pm(f)*np.minimum(1,a*1.15)[...,None]*m[...,None])
ZP=np.zeros((210,160,4),np.float32);ZP[:]=pm(SQ[500:710,120:280]);ZP=ZP[:,::-1].copy();ZP[...,:]=poli(ZP,[(19,26),(63,13),(70,45),(140,130),(140,150),(110,160),(70,150),(15,100),(15,60),(30,40)],.8)
# en ZP espejado: tobillo (borde alto de la media) = 160-1-113=46, 17
TOB=(47,20);ANG=15
def zapato(q,ang,s): return warp(ZP,sim(TOB,q,ang-ANG,s))
# canilla propia del cuadro 11
P11=persona(11);RC,TC=(327,641),(377,748);RL,TL=(380,634),(417,744)
BD=[(353,622),(358,655),(367,690),(379,720),(393,752)]
CAN=poli(P11,[(296,622)]+BD+[(352,752),(320,712),(306,680)],.6);LEJ=poli(P11,[(420,618),(430,690),(436,738),(436,744)]+BD[::-1],.6)
P5=lz(pm(F[5]));P5=P5*(1-((np.mgrid[0:H,0:W][1]>500)&(P5[...,:3].max(-1)<.42))[...,None]*0.);SUE=poli(P5,[(427,350),(449,295),(460,273),(475,269),(488,280),(504,272),(520,284),(526,300),(524,320),(520,341),(509,372),(503,392),(484,390),(466,393),(452,390),(443,376),(437,358)],.8)
def suelas(q,g,z=1.): return warp(SUE,sim((444,372),q,-g,z))
def sin_tenis(P,x0,media=False):
    y,x=np.mgrid[0:H,0:W];c=P[...,:3]/np.maximum(P[...,3:],1e-3);mx=c.max(-1);gris=(c[...,0]-c[...,2]<.10)&(mx>.3 if not media else mx>-1)&(x>x0)
    m=cv2.dilate(gris.astype(np.uint8),np.ones((3,3)))>0;Q=P*(1-m[...,None]);n,l,st,_=cv2.connectedComponentsWithStats((Q[...,3]>.3).astype(np.uint8));return Q*cv2.dilate((l==1+np.argmax(st[1:,4])).astype(np.uint8),np.ones((3,3)))[...,None]
a11=lambda a,b:np.degrees(np.arctan2(b[0]-a[0],b[1]-a[1]))
def suave(I,r,q,ang0,ang,lar0,lar):
    s=1.;w=warp(I,sim(r,q,ang-ang0,s,lar/lar0));return w
def pierna(I,R0,T0,R,ang,lar,cx,z,cu):
    """gira la canilla alrededor de la rodilla, la estira a lo largo y la afina arriba para que case con la rodilla"""
    a0=np.radians(a11(R0,T0));l0=np.hypot(T0[0]-R0[0],T0[1]-R0[1]);an=np.radians(ang)
    y,x=np.mgrid[0:H,0:W].astype(np.float32);dx,dy=x-R[0],y-R[1];u=dx*np.sin(an)+dy*np.cos(an);v=dx*np.cos(an)-dy*np.sin(an)
    t=np.clip((u-6)/55,0,1);b=np.clip((lar-u)/34,0,1);v=v/((.86+.14*t*t*(3-2*t))*(.84+.16*b*b*(3-2*b)));u0=u*l0/lar
    g=cv2.remap(I,np.float32(R0[0]+u0*np.sin(a0)+v*np.cos(a0)),np.float32(R0[1]+u0*np.cos(a0)-v*np.sin(a0)),cv2.INTER_LINEAR)
    g=g*np.where(y<737,cu,1.)[...,None]
    g=g*(np.clip((u-cx)/16,0,1)*np.clip((lar+4-u)/3,0,1))[...,None];T=np.array(R)+(lar-3)*np.array([np.sin(an),np.cos(an)]);return sobre(g,zapato(T,ang,z)),u
# cuadro: rodilla cerca, rodilla lejos, ángulo, largo
Q={11:((327,641),(380,634),24,120),12:((329,650),(375,647),17,122),13:((322,667),(370,660),9,133),14:((313,686),(363,683),3,142),15:((313,687),(362,686),2,143),16:((299,696),(346,694),-1,146)}
def corta(I,yc,b=10):
    y=np.arange(H)[:,None];return I*np.clip((yc-y)/b,0,1)[...,None]
def tijera(P,A,B,m=8):
    y,x=np.mgrid[0:H,0:W];q=np.zeros((H,W),bool);r=None
    for (p,a) in (B,A):
        a=np.radians(a);u=(x-p[0])*np.sin(a)+(y-p[1])*np.cos(a);v=(x-p[0])*np.cos(a)-(y-p[1])*np.sin(a)
        if r is None: q|=(u>m)&(v>-13);r=1
        else: q|=(u>m)&(v<14)
    return P*(1-cv2.GaussianBlur(q.astype(np.float32),(0,0),.7))[...,None]
def clave(k):
    P=persona(k)
    if k in Q:
        rc,rl,a,l=Q[k];z=.80;cu=cv2.GaussianBlur((P[...,3]>.6).astype(np.float32),(0,0),.7)
        g2,_=pierna(LEJ,RL,TL,rl,a+(1.5 if k>11 else -4),l*.97,2,z*.97,cu);g1,_=pierna(CAN,RC,TC,rc,a,l,2,z,cu);return sobre(sobre(g2,g1),corta(P,746,34))

    if k==10: P=tijera(P,((402,677),44),((441,672),38));return sobre(sobre(P,zapato((441,672),38,.77)),zapato((402,677),44,.79))
    if k==9: P=tijera(P,((412,663),50),((454,652),45));return sobre(sobre(P,zapato((454,652),45,.77)),zapato((412,663),50,.79))
    if k==8: return sobre(sin_tenis(P,440),suelas((447,576),24))
    if k==7: return sobre(sin_tenis(P,440),suelas((446,513),12))
    if k==6: return sobre(sin_tenis(P,440),suelas((446,478),4))
    if k==5: return sobre(sin_tenis(P,440),suelas((441,373),0))
    return P
if __name__=='__main__':
    S=Image.new('RGB',(2000,1500),'white')
    for i,k in enumerate((16,13,12,11,10,9,8,7,6,5)):
        C=clave(k);a=C[...,3:];u=(np.concatenate([C[...,:3]/np.maximum(a,1e-4),a],-1).clip(0,1)*255).astype(np.uint8)
        im=Image.fromarray(u).crop((170,430-120*(k<8),570,950-120*(k<8))).resize((400,520));S.paste(im,(i%5*400,i//5*560),im)
    S.save('e.png')
