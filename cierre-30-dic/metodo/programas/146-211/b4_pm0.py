import numpy as np,sys
sys.argv=['x']
exec(open('a2_patada.py').read().split("if __name__=='__main__':")[0])
for i in [10,9,8,7,6,5,4,0]:
    g=DIR-ang(S[i],E[i]) if i<10 else 0
    M=(Z@np.vstack([rot(E[i],g,CODO),[0,0,1]]))[:2]
    h=M@np.r_[MANO[i],1];e=M@np.r_[E[i],1];s=M@np.r_[S[i],1]
    print(i,'g=%.1f'%g,'S',np.round(s),'E',np.round(e),'H',np.round(h),'ang EH=%.1f'%ang(e,h),'len=%.1f'%np.linalg.norm(h-e),'gdb',GDB[i])
