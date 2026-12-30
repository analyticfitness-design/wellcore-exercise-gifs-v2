import sys,pickle,numpy as np
sys.argv=['x','m']
import a1_banda as A1
from a1_base import *
c,P,B=A1.base('m');P=A1.limpia_brazos(P,B,c);c['q']='m';SU=A1.suelo_(P,c);F=A1.prepara('m')[1]
pickle.dump((c,P,B,SU,F),open('/tmp/c1_mb.pkl','wb'))
ver([des(P[0]),des(P[-1]),des(SU)],'v/c1_mP.jpg',3,1.4,40,fondo=(150,200,150))
ver([F[0],F[6]],'v/c1_mF06.jpg',2,4.2,10,caja=(160,90,420,400),fondo=(150,200,150))
