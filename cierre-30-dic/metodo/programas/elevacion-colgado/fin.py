import sys,numpy as np;sys.path.insert(0,'/home/user/wellcore-laravel/scripts/ejercicios/animar')
from reparar import guardar;from orilla import todas;from PIL import Image
D=[42,42,41]*32;S=Image.new('RGB',(2000,1340),(17,17,20))
for k,(a,b) in enumerate((('ho','elevacion-de-piernas-colgado'),('mu','elevacion-de-piernas-colgado-mujer'))):
    G=todas(np.load(f'/root/w/ep/{a}.npy'));guardar(G,D,f'/mnt/project-files/ejercicios-animados/tu-lista/{b}.webp');im=Image.fromarray(G[36]).resize((1000,1343),3);S.paste(im,(k*1000,0),im)
S.save('/root/w/o.png')
