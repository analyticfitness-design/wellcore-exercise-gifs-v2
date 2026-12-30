"""ver capas de la maquina del JM press mujer"""
import sys;sys.argv=['x','no']
src=open('/home/user/w/b1_158n.py').read().split("if A_=='ver':")[0]
from a1_base import ver as ver1_
exec(src.replace("import sys,os,time;A_=sys.argv[1];","import sys,os,time;A_='no';"))
from a1_base import ver as _v
_v([np.round(des(FONDO)).astype(np.uint8),np.round(des(MAQ)).astype(np.uint8),np.round(des(sobre(RIEL,np.zeros_like(FONDO)))).astype(np.uint8),np.round(des(esc(np.load('v/b1_158_maq.npy').astype(np.float32),S,OX,OY))).astype(np.uint8)],'v/c1_158p.jpg',4,1,50,fondo=(150,200,150))
RAW=esc(np.load('v/b1_158_maq.npy').astype(np.float32),S,OX,OY)
_v([np.round(des(RAW)).astype(np.uint8),np.round(des(FONDO)).astype(np.uint8)],'v/c1_158p2.jpg',2,3,10,caja=(160,480,360,740),fondo=(150,200,150))
np.save('/tmp/c1_158_raw.npy',RAW);np.save('/tmp/c1_158_fondo.npy',FONDO)
