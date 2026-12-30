from pose import ciclo
from reparar import leer
F,D=leer('t5/crunch-abdominal-en-maquina-total-mujer.webp');t=0
TL=[]
for d in D:TL.append(int(round(t*24/1000)));t+=d
for i in range(len(D)):
    u=ciclo(TL[i],96,(0,0),(.07,0),(.45,1),(.57,1),(.95,0),(1,0));print(i,TL[i],round(float(u),3),end='; ')
