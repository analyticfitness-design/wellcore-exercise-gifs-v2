import pie;from reparar import leer,verde,guardar;import numpy as np
F,_=leer('g/circulos-de-cadera-de-pie-mujer.webp');f=pie.C['m']['prep'](verde(F[24][None])[0]);guardar(np.stack([f]),42,'v/m.webp')
F,_=leer('g/circulos-de-cadera-de-pie.webp');f=pie.C['h']['prep'](verde(F[0][None])[0]);guardar(np.stack([f]),42,'v/h.webp')
