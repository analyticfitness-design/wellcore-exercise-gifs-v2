import sys,numpy as np,cv2
exec(open('c4_pant.py').read().split('n=108')[0])
h=H0;T=h-hip;K=h+(At-h)*LT/(LT+LS);Kf=ik(h,Aft,LTf,LSf,-1)
pel=fijo(T,*PEL)
A=dobla(BK,[pel,segm(h,K,hip,Ks,.28,.93,30),segm(K,At,Ks,As,.07,1.25,24)])
B=dobla(FR,[pel,segm(h,Kf,hip,Kfs,.3,.93,32),segm(Kf,Aft,Kfs,Afs,.07,1.25,24)])
def v(q):d=des(q.astype(np.float32));return (d[...,:3]*(d[...,3:]/255.)+np.array((120,190,120))*(1-d[...,3:]/255.)).astype(np.uint8)
cv2.imwrite(f'v/c4_dbg_{V}.jpg',np.hstack([v(x) for x in(BK,FR,A,B)])[200:,:,::-1])
