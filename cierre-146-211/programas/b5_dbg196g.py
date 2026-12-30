import b5_196 as m,b5_vz,numpy as np,cv2,sys
from b5_com import *
c,k=m.prepara('m')
f=.87;esc=c['esc']*f;cint=np.array(c['cint'],float);cw=np.array(c['cw'],float)
C=np.array((300.,c['suelo']));G=lambda p:(np.array(p,float)-C)*f+C+(-30,0)
dv=G(cw)-cint
S=rp(c['sh'],cint,c['gi'],dv,esc);print('S',S,'suelo',c['suelo'],'G420',G((0,420)))
MG=np.float32([[f,0,(1-f)*C[0]-30],[0,f,(1-f)*C[1]]])
legs=warp(espejo(capa(k['p'],c['legs'],.7)),MG)
g=np.zeros((752,560,3));g[:]=(120,190,120)
im=des(legs);a=im[...,3:4]/255.
o=(im[...,:3]*a+g*(1-a)).astype(np.uint8)[...,::-1]
cv2.imwrite('v/b5_ver.jpg',cv2.resize(o[300:560,160:360],None,fx=3,fy=3))
