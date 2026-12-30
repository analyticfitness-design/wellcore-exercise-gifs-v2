# puntos del puño y codo cercano de cada momento original de b1_148n (coordenadas del archivo final)
import sys,pickle,numpy as np
exec(open('b1_148n.py').read().split("def pieza(p,e,w,ang,sa)")[0].replace("A=sys.argv[1:];sys.argv=['x','m','no']","sys.argv=['x','m','no']"))
o=[]
PS=pasos(108,47,6)
for i in range(108):
    x=float(PS[i]);r=[]
    for k in (0,1):
        a=float(ANG[k](x));l=float(LAR[k](x));B=E[k]+l*np.array([np.cos(a),np.sin(a)])
        if k==1:B=B+np.array((-2.,1.))*(1-x)
        r+=[B*.95+(9,16),E[k]*.95+(9,16)]
    o.append(r)
pickle.dump(np.array(o),open('/tmp/c1_cib.pkl','wb'));print(np.round(o[0]),np.round(o[53]))
