import sys
s=open('h139/h.py').read()
exec(s.split("if __name__")[0]+s[s.index('def final('):])
final()
