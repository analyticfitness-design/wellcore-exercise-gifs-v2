"""bases del flexor de cadera: figuras de la zancada con rotacion, a 560x752 premultiplicado."""
import numpy as np,cv2
from b5_com import *
def base(nombre,cuadro):
    f=carga(nombre,cuadro)
    return pre(f).astype(np.float32)
