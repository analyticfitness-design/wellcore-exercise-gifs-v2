from rojo101 import ROJO
TAM=(560,752); DANN='press-de-banca-plano-en-smith'; BASE=2; ANGS=[-20,22]; BORDE=2.0; TH=26; Q=80
FIJO=[[(0,480),(560,480),(560,752),(0,752)],[(30,440),(150,430),(175,480),(30,480)]]
def arreglar(P): return P
import numpy as np
def fase(k):
    sube=lambda f: float(np.interp(f,[0,5,9,12,16],[0,1,2,3,4]))
    if k<=16: return sube(k)
    if k<=31: return 4.
    return sube(max(0,49-k))
