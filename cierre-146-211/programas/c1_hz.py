# zoom de cuadros del hombre: python3 c1_hz.py salida k x0:y0:x1:y1 c...
import sys
A=sys.argv[1:];sys.argv=['x']
exec(open('c1_h.py').read().split("if __name__=='__main__':")[0])
F_=[final(cuadro(int(i),PS[int(i)])[0]) for i in A[3:]]
ver(F_,A[0],min(3,len(F_)),float(A[1]),0,caja=tuple(map(int,A[2].split(':'))),fondo=(150,200,150))
