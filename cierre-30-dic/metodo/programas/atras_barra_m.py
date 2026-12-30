# encogimiento con la barra detrás de Silvia: misma vista; la barra cruza por delante del short y la mano derecha sale de la izquierda en espejo
exec(open('/root/w/t3/encoger_barra_m.py').read().split("if __name__")[0])
f8=np.float32
# antebrazo y mano izquierdos sin reloj ni barra ni disco
AN=[(246,226),(238,240),(228,262),(222,280),(214,305),(208,328),(208,340),(205,352),(200,362),(199,372),(203,384),(212,391),(226,391),(235,386),(238,376),(237,366),(233,352),(232,338),(238,325),(247.5,313),(253,300),(258,288),(263,273),(267,262),(275,245),(281,233)]
m=pol(AN);d=f.copy();r_,g_,b_=[d[...,i].astype(int) for i in(0,1,2)]
piel=(r_-b_>28);barra=(m>0)&~piel&(y>358);rel=(pol([(203,333),(238,334),(236,354.5),(201,353)])>0)&(m>0)
# reloj: cada columna a lo largo del antebrazo se interpola entre la piel de arriba y la de abajo
def cam(yy):return np.interp(yy,[331,357],[0,1])
xo=lambda yy:np.interp(yy,[331,357],[222,217]);u=(x-np.interp(y[:,0],[331,357],[222,217])[:,None])
def mu(yy):
    mx=((u+xo(yy))*s).astype(f8);my=np.full_like(mx,yy*s);return cv2.remap(cv2.GaussianBlur(d[...,:3],(0,0),1).astype(f8),mx,my,cv2.INTER_LINEAR)
t=np.clip((y-332)/(355-332),0,1)[...,None];d[rel,:3]=(mu(331.5)*(1-t)+mu(356.)*t)[rel]
bq=cv2.morphologyEx(barra.astype(np.uint8),cv2.MORPH_OPEN,K(5));A0=pr(d)*sua(m&(1-bq),.4)
def afin(p,q):
    # espejo en x y luego semejanza p->q
    P=np.array([[-a,b] for a,b in p],float);Q=np.array(q,float);z=complex(*(Q[1]-Q[0]))/complex(*(P[1]-P[0]));R=np.array([[z.real,-z.imag],[z.imag,z.real]]);M=R@np.diag([-1,1]);return np.c_[M,(Q[0]-M@np.array(p[0]))*s].astype(f8)
M=afin([(254,250),(221,333)],[(354.5,250),(369,328)])
A=cv2.warpAffine(A0,M,(W,H),flags=cv2.INTER_CUBIC).clip(0,255);fad=np.clip((y-243)/14,0,1)[...,None];A=A*fad
A[...,:3]*=.93
# barra: perfil del trozo que se ve entre la mano y el disco
def tubo(x0,x1,y0,y1,g0,g1,xp,yp,gp):
    t=((x-x0)/(x1-x0)).clip(0,1);v=(y-y0-(y1-y0)*t)/(g0+(g1-g0)*t);P=f[int((yp-gp/2)*s):int((yp+gp/2)*s),int(xp*s):int((xp+4)*s),:3].astype(f8).mean(1);i=((v+.5)*(len(P)-1)).clip(0,len(P)-1)
    c=np.stack([np.interp(i,np.arange(len(P)),P[:,j]) for j in range(3)],-1);a=np.clip((.5-np.abs(v))*(g0+(g1-g0)*t)*s+.5,0,1)*np.clip((x-x0)*s+.5,0,1)*np.clip((x1-x)*s+.5,0,1);return np.dstack([c*a[...,None],a*255]).astype(f8)
T=tubo(228,404,374,362.5,11,9.,380,365.5,10)
so=cv2.GaussianBlur(np.roll(T[...,3],int(6*s),0),(0,0),3*s)*.45*(base[...,3]/255)*((x>236)&(x<372));so=np.dstack([np.zeros((H,W,3)),so]).astype(f8)
sa=cv2.GaussianBlur(np.roll(A[...,3],int(-4*s),1),(0,0),3*s)*.4*(base[...,3]/255)*(y>262);sa=np.dstack([np.zeros((H,W,3)),sa]).astype(f8)
viejo=(1-np.clip((y-262)/9,0,1))[...,None]
atras=ju(pr(f)*sua(de)*viejo,pr(f)*sua(di))
frente=ju(Li,A,T,sa,so)
z_=(x>236)&(x<243)&(y>371)&(y<384)&(base[...,0].astype(int)-base[...,2]>22);B0[z_]=0;B1[z_]=0
if __name__=='__main__':go('encogimiento-de-hombros-con-barra-detras-mujer',(frente,atras))
