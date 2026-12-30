import sys,numpy as np,time
t=time.time()
sys.argv=['x']
src=open('b2_167r.py').read().split('if len(sys.argv)>1:')[0]
exec(src)
np.save('v/c2_cm_K.npy',np.stack(K));print(time.time()-t,[x.shape for x in K][:2],K[0].dtype)
