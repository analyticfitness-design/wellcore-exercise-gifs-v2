"""ver la fuente del triceps"""
import sys;sys.argv=['x','no']
exec(open('/home/user/w/b1_151.py').read().split("if __name__=='__main__':")[0])
base0=np.round(cuerpo(16))
B=monta(base0,9)
ver([B],'v/c1_151s.jpg',1,6,10,caja=(150,30,300,230),fondo=(150,200,150))
import pickle;pickle.dump(base0,open('/tmp/c1_151.pkl','wb'))
