from d2_h import *
from d2_piel import rojo_a_piel
for i in (60,40):
    d=np.array(TRK[i][:2]);f=pre(carga('goblet-squat',i)).astype(np.float32)
    zona=poli([(0,300),(560,300),(560,700),(0,700)],2)
    skin=poli([(150,540),(260,540),(260,640),(150,640)],0)+poli([(350,560),(440,560),(440,660),(350,660)],0)+poli([(160,330),(240,330),(240,480),(160,480)],0)
    a=rojo_a_piel(f,zona,np.clip(skin,0,1))
    b=sobre(manos(d),sin_pesa(a,d))
    guardar(np.stack([des(f),des(b)]),[500]*2,f'v/d2_h{i}.webp',95)
