"""Optional CAS regression tests: python test_calculus.py (SymPy 1.13.3)."""
import json
import sympy as sp
from cas import (Context, Parser, calculate, calculate_json, differential, zero_like,
                 ZeroMatrix, Determinant, Trace, KroneckerProduct)

defs=[dict(id='svvara',alias='a',kind='vector',rows='m',cols='1'),dict(id='svvarb',alias='b',kind='matrix',rows='1',cols='m'),dict(id='svvarc',alias='A',kind='matrix',rows='n',cols='m'),dict(id='svvard',alias='t'),dict(id='svvare',alias='B',kind='matrix',rows='m',cols='m'),dict(id='svvarf',alias='u',kind='vector',rows='n',cols='1')]
ctx=Context(defs)
a,b,A,t,B,u=[ctx.by_name[name] for name in ('a','b','A','t','B','u')]
da=differential(a);dB=differential(B);dt=differential(t);dA=differential(A)
assign=[dict(target='b',latex=r"\svvara^{\svtranspose}")]
def check(op,latex,expected,target=None,assignments=assign):
    lines=calculate(dict(op=op,latex=latex,target=target,variables=defs,assignments=assignments))
    result=Parser(lines[0],ctx).parse()
    assert result==expected or (result-expected).expand().doit()==zero_like(expected), (latex,lines,result,expected)
    print(op,latex,lines)
check('diff',r"\svvara\svvarb",da*a.T+a*da.T,'a')
check('total_diff',r"\svvara\svvarb",da*a.T+a*da.T)
check('diff',r"\svvarc\svvara",A,'a')
check('diff',r"\svtrace(\svvara\svvarb)",2*a,'a')
check('diff',r"\svtrace(\svvare^2)",2*B.T,'B')
check('diff',r"\svvard\svvarc",A,'t')
check('total_diff',r"\svvare^{-1}",-B.inverse()*dB*B.inverse())
check('total_diff',r"\svvard^2\svvara",2*t*dt*a+t**2*da)
check('total_diff',r"\svvare^3",dB*B**2+B*dB*B+B**2*dB)
check('total_diff',r"\det(\svvare)",Determinant(B)*Trace(B.inverse()*dB))
check('total_diff',r"\svvarc\svvara",dA*a+A*da)
check('diff',r"\svvarf",ZeroMatrix(u.rows,a.rows),'a')
check('diff',r"\svvard^3",3*t**2,'t')
check('total_diff',r"\sin(\svvard)",sp.cos(t)*dt)
check('diff',r"\svvara\svvarb",a*differential(b),'b')
check('total_diff',r"\svvarf",dA*a+A*da,assignments=assign+[dict(target='u',latex=r"\svvarc\svvara")])
check('total_diff',r"\svvarc\svkron\svvare",KroneckerProduct(dA,B)+KroneckerProduct(A,dB))
for assignments,error in [([dict(target='b',latex=r"\svvarb")],'Circular'),([dict(target='b',latex=r"\svvarb"),dict(target='b',latex=r"\svvara^{\svtranspose}")],'Multiple'),([dict(target='b',latex=r"\svvarz")],'no longer defined')]:
    result=json.loads(calculate_json(json.dumps(dict(op='total_diff',latex=r"\svvarb",variables=defs,assignments=assignments))))
    assert error in result['error'],result
# Least squares: no trace wrapper, editable gradient, and a clean solve.
residual=r"(\svvarc\svvara-\svvarf)"
objective=residual+r"^{\svtranspose}"+residual
check('diff',objective,2*A.T*(A*a-u),'a')
check('diff',objective+r"+\svvara^{\svtranspose}\svvara",2*A.T*(A*a-u)+2*a,'a')
check('diff',r"\svvarb\svvara",2*a,'a') # assigned row vector
check('diff',r"\svvara^{\svtranspose}\svvare\svvara",(B+B.T)*a,'a')
gradient=calculate(dict(op='diff',latex=objective,variables=defs,target='a'))[0]
expanded=calculate(dict(op='expand',latex=gradient+'=0',variables=defs))[0]
solution=calculate(dict(op='solve',latex=expanded,variables=defs,target='a'))[0]
left,right=solution.split('=')
assert Parser(left,ctx).parse()==a
assert Parser(right,ctx).parse()==(A.T*A).inverse()*A.T*u,solution
print("Least squares solution:",solution)
# The outer product is still matrix-valued; genuine 1x1 matrices are
# not silently converted, and old assignment metadata need not migrate.
one_defs=[dict(id='svvarz',alias='M',kind='matrix',rows='1',cols='1'),
          dict(id='svvarq',alias='q',kind='vector',rows='1',cols='1')]
one_ctx=Context(one_defs)
M,q=one_ctx.by_name['M'],one_ctx.by_name['q']
for latex,target,expected in [(r"\svvarz",'M',differential(M)),
                              (r"\svvarq^{\svtranspose}\svvarq",'q',2*q)]:
    result=calculate(dict(op='diff',latex=latex,target=target,variables=one_defs))[0]
    assert Parser(result,one_ctx).parse()==expected,result
shape=calculate(dict(op='infer_shape',latex=r"\svvara^{\svtranspose}\svvara",variables=defs))
assert json.loads(shape[0])==dict(kind='matrix',rows='1',cols='1')
print("Matrix calculus cases passed")
