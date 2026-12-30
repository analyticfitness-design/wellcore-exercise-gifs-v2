import sys,json,numpy as np
import b5_208 as m,b5_vz
from b5_com import *
q=sys.argv[1];c=m.CFG[q];M=json.load(open(f"v/b5_208_{c['s']}.json"))
PS={i:np.mean([m.psi(c['S'][k],m.manos(c,i,M)[k]) for k in range(2)]) for i in c['cuadros']}
fr=carga(c['r'],0);perf=m.palo_base(c);pu=m.punos(c,m.sin_madera(c,fr,perf),M);fib=musculo.fibras((H,W),10,5,1.6,24)
ths=[float(v) for v in sys.argv[2].split(',')];cajas=[tuple(int(v) for v in a.split(',')) for a in sys.argv[3:]]
import cv2
S=[]
for j,th in enumerate(ths):
    o=des(pre(fin(m.cuadro(c,q,M,PS,pu,perf,fib,th,.6))))
    x0,y0,x1,y1=cajas[j%len(cajas)]
    b5_vz.amplia(o,[(x0,y0,x1,y1)],f'v/b5_v{j}.jpg',520);S.append(cv2.imread(f'v/b5_v{j}.jpg'))
cv2.imwrite('v/b5_ver.jpg',np.hstack(S))
