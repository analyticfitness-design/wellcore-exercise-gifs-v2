import pickle,time,sys,numpy as np
sys.argv=['x','h']
import a1_banda as B_
t=time.time()
c,P,B=B_.base('h');P=B_.rellena_h(P,B,c);c['q']='h';SU=B_.suelo_(P,c)
pickle.dump((c,P,B,SU),open('/tmp/b4_banda.pkl','wb'))
from a1_base import ver
from pose import des
ver([des(p) for p in P],'v/b4_bkeys.jpg',5,2.0,0,caja=(150,100,430,370))
print(time.time()-t,len(P),np.round(B,0).astype(int).tolist())
