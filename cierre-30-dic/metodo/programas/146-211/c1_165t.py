"""ver la placa del torso del press cerrado"""
import sys;sys.argv=['x','no']
exec(open('/home/user/w/b1_165.py').read().split("if __name__=='__main__':")[0])
D=piezas();from a1_base import ver as _v
import pickle
t=sale(D['t']);np.save('/tmp/c1_165_t.npy',D['t'])
_v([t],'v/c1_165t.jpg',1,8,10,caja=(210,330,420,460),fondo=(150,200,150))
c=np.round(cuerpo(16)).clip(0,255)
_v([sale(c)],'v/c1_165c.jpg',1,4,20,caja=(150,150,500,480),fondo=(150,200,150))
