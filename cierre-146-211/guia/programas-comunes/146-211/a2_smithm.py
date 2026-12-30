"""158 hombre: Smith completa y fija."""
import sys
from a2_smith import *
def movil(i):
    m=np.zeros((H,W),np.uint8);cv2.ellipse(m,(182+DX[i],297+DN[i]),(50,58),0,0,360,1,-1);cv2.fillPoly(m,[np.array([(105,298),(185,282),(185,316),(105,326)])+(DX[i],DN[i])],1);cv2.ellipse(m,(374,257+DF[i]),(39,49),0,0,360,1,-1);cv2.rectangle(m,(400,240+DF[i]),(420,262+DF[i]),1,-1)
    d,s=distb(i);m[(d<9)&(s>-8)&(s<150)]=1;p=cu(i);sk=((sat(p)>16)&(p[...,3]>60)).astype(np.uint8);m=np.maximum(m,cv2.dilate(cv2.morphologyEx(sk,cv2.MORPH_OPEN,np.ones((3,3))),np.ones((9,9))));return m>0
def fondo():
    best=np.zeros((H,W,4),np.float32);A=np.zeros((H,W))-1
    for i in (3,11,4,2,0,9,7,5,17):
        q=des(cu(i)).astype(np.float32);a=np.where(movil(i),-1,q[...,3]);k=a>A+6;best[k]=q[k];A[k]=a[k]
    a=best[...,3:];best[...,:3]=np.where(a>25,np.minimum(best[...,:3]*255/np.maximum(a,1),230),0);return best,A
def med(v,a):
    for u in (60,20,-2):
        k=(a>u)&(v.max(-1)<165)
        if k.sum()>8:return np.median(v[k],0)
    return np.float32([90,90,92])
def maquina():
    b,A=fondo();Z=[[(144,47),(160,46),(196,44.5),(197,50),(188,52),(187,96),(169.5,98.5),(171.5,250),(173.5,400),(176,480),(154,480),(152,330),(148,200)],[(187,50),(193.5,50),(196,250),(199.5,460),(193,460),(190,250)],[(190,62.5),(321,76.5),(332,78),(332,103),(321,103),(190,95)],[(324,68),(368,67.5),(368,71),(357,72.5),(359,80),(359,96),(354,107),(324,105.5)],[(322.5,100),(341,106),(341,405),(322.5,405)],[(360.5,70),(364.5,70),(366,390),(361,390)],[(323,273.5),(311,273.5),(299,279),(289,291),(281,308),(244,378),(238,395),(262,395),(272,372),(293,322),(302,305),(310,297),(323,292)],[(290,316),(306,309),(310.5,312),(310,318),(293,323)],[(337,385),(343,384),(368,384),(369,402),(360,406),(337,398)]]
    c=b.copy()
    for x in range(321,343):
        v=med(b[100:320,x,:3],A[100:320,x]) if x<340 else c[250,339,:3];c[322:410,x,:3]=np.where((A[322:410,x]>150)[:,None]&(Y[322:410,x]>384)[:,None]&(x>336),c[322:410,x,:3],v)
        k=A[190:322,x]<60;c[190:322,x,:3][k]=v
    for x in range(359,367):
        v=med(b[90:370,x,:3],A[90:370,x]);c[68:384,x,:3]=v
    for x in range(144,176):
        k=(A[225:275,x]<90);v=np.median(b[180:225,x,:3],0);c[225:275,x,:3][k]=v
    m=rect(Z,.45);cl=((c[...,:3].min(-1)>158)|(A<20))&(rect(Z,.1)>.02)&(Y<446)&~((X>186)&(X<200)&(Y>52))&~((X>358)&(Y>74));cl=cv2.dilate(cl.astype(np.uint8),np.ones((2,2),np.uint8));f=cv2.inpaint(c[...,:3].clip(0,255).astype(np.uint8),np.maximum(cl,(rect(Z,.1)<.02).astype(np.uint8)),3,cv2.INPAINT_TELEA) if 0 else None
    zp=(rect([Z[0],Z[4]],.1)>.3)&(Y>108)&(c[...,:3].max(-1)<62);zh=(rect([Z[6]],.1)>.3)&(rect([Z[7]],.1)<.05)&(c[...,:3].max(-1)<75);cl=np.maximum(cl,cv2.dilate((zp|zh).astype(np.uint8),np.ones((3,3),np.uint8))*(rect([Z[7]],.1)<.05));cl[(X>335)&(Y>383)]=0
    g_=c[...,:3].copy();ok=(rect(Z,.1)>.5)&(cl==0);wt=cv2.GaussianBlur(ok.astype(np.float32),(0,0),2.2)[...,None];av=cv2.GaussianBlur(g_*ok[...,None],(0,0),2.2)/np.maximum(wt,1e-3);c[...,:3]=np.where(cl[...,None]>0,av,g_)
    # cuerno del rack detras de la cabeza: color parejo donde falte
    h=rect([Z[6]],.1)>.5;ok=h&(A>120);md=np.median(c[...,:3][ok],0);c[...,:3][h&~ok]=md
    iz=((A>95)&(X<153)).astype(np.uint8);iz=cv2.morphologyEx(iz,cv2.MORPH_OPEN,np.ones((3,3),np.uint8));n,l,st,_=cv2.connectedComponentsWithStats(iz);iz=(l==1+np.argmax(st[1:,4]))
    m=np.maximum(m*(Y<482),cv2.GaussianBlur(iz.astype(np.float32),(0,0),.5)*np.clip((448-Y)/2,0,1));up=np.dstack([c[...,:3]*m[...,None],m*255])
    LZ=[(-.5,-.28,(92,92,95)),(-.15,.18,(172,172,175)),(.3,.5,(84,84,87))];up=sobre(trazo(H,W,[(362.4,71),(363.6,384)],5,(126,126,129),LZ),up);up=sobre(trazo(H,W,[(190,51),(196.3,457)],6,(126,126,129),LZ),up);bo=rect([Z[8]],.45)*(Y>383.5);up=sobre(np.dstack([np.minimum(c[...,:3],80)*bo[...,None],bo*255]),up)
    q=cu(11);d=des(q).astype(np.float32);bl=((d[...,:3].min(-1)>150)&(sat(d)<25)&(X>440)&(Y<482)).astype(np.float32);q=q*(1-cv2.dilate(bl,np.ones((3,3))))[...,None]*np.clip((Y-442)/3,0,1)[...,None]*(1-((X>204)&(Y<470)))[...,None]
    q=q*np.where((Y<456)&(X<330),np.clip((q[...,3]-110)/90,0,1),1)[...,None];return np.nan_to_num(sobre(up,q))
def _elip():
    m=np.zeros((H,W),np.uint8);cv2.ellipse(m,(int(374*16),int(257.5*16)),(int(32.4*16),int(41.2*16)),0,0,360,255,-1,cv2.LINE_AA,4);return m.astype(np.float32)/255
def sale2(g):return des(cv2.warpAffine(g.astype(np.float32),np.float32([[.97,0,10],[0,.97,10]]),(W,H),flags=cv2.INTER_CUBIC).clip(0,255))
_m=None
def smith(i):
    global _m
    if _m is None:
        p=cu(3);t=rect([[(188,243),(200,243),(203,253),(190,253)],[(403,247),(412,245),(414,250),(412,258),(404,259)]],.5);_m=(maquina(),sobre(cerca()[0],p*(t*(X<300))[...,None]),sobre(sobre(lejos(False)[0],np.dstack([np.full((H,W,3),30.,np.float32),np.full((H,W),255.,np.float32)])*(_elip())[...,None]),p*(t*(X>300))[...,None]))
    z,m=persona(i);A,B=barra(i);return np.round(sobre(T(_m[1],DX[i],DN[i]),sobre(m,sobre(tubo(A,B,False),sobre(z,sobre(T(_m[2],0,DF[i]),_m[0])))))).clip(0,255)
if __name__=='__main__':
    if len(sys.argv)>1:
        K=KS[::-1];P=[smith(i) for i in K];n=108;r=recorrido(n,.42,.08,.46);G,ix=cuadros(P,r);k=np.interp(ix,np.arange(len(K)),K)
        guardar(np.stack([sale2(luz(g,t,.4+.6*r[j]+.02*np.sin(j*1.3))) for j,(g,t) in enumerate(zip(G,k))]),[42,42,41]*(n//3),'rB/jm-press-en-banca-en-smith.webp',90);sys.exit()
    guardar(np.stack([des(maquina())]+[des(luz(smith(i),i,1-.6*i/17)) for i in (0,6,11,17)]),100,'va2/fo.webp')
