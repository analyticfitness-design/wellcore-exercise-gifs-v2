from comun import *
import sys
e=sys.argv[1]
P=[np.load(f'prep/{e}-{i}.npy') for i in range(1,6)]
B=P[2]
S=[]
for p in P:
    d=dif_tol(p,B,2)
    v=sobre(des(p)).astype(float); m=d>28
    v[m]=v[m]*.35+np.array([255,0,255])*.65
    S.append(v.astype(np.uint8))
Image.fromarray(np.hstack(S)).save(f'prep/dif-{e}.png')
