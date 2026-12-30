"""Regression cases for nonlinear notebook primitives (SymPy only)."""
import json
import math
import cas

def run(op,latex,**kw):
    result=json.loads(cas.calculate_json(json.dumps(dict(op=op,latex=latex,**kw))))
    assert "lines" in result,result
    return result["lines"][0]

defs=[dict(id="svvara",alias="X",kind="matrix",rows="m",cols="n"),
      dict(id="svvarb",alias="w",kind="vector",rows="n"),
      dict(id="svvarc",alias="y",kind="vector",rows="m"),
      dict(id="svvard",alias="lam",kind="scalar",assumptions={"real":True,"nonnegative":True}),
      dict(id="svvare",alias="z",kind="vector",rows="n")]
objective=r"(\svvara\svvarb-\svvarc)^{\svtranspose}(\svvara\svvarb-\svvarc)"
hessian=run("hessian",objective,targets=["w"],variables=defs)
ctx=cas.Context(defs);X=ctx.symbol("X")
assert cas.Parser(hessian,ctx).parse()==2*X.T*X
assert "matrix" in run("hessian","x^2+xy+3y^2",targets=["x","y"])
assert run("simplify",r"\svhessop_x\left(x^3\right)")==r"6 \cdot x"
assert run("simplify",r"\svproxop_x\left(2\left|x\right|,3\right)")=="1"
assert run("simplify",r"\svproxop_x\left(x^2/2,4\right)")=="2"
assert r"\svargminop" in run("prox_definition",r"\svproxop_x\left(2\left|x\right|,z\right)")
assert run("solve",r"0\in x-3+2\svsubgradop_x\left(\left|x\right|\right)",target="x")=="x=1"
assert run("solve",r"0\in x-1+2\svsubgradop_x\left(\left|x\right|\right)",target="x")=="x=0"
assert run("solve",r"-2x+1\in\left[3,7\right]",target="x")==r"x\in \left[-3, -1\right]"
assert run("solve",r"2x+1\in\left\{3,7\right\}",target="x")==r"x\in \left\{1, 3\right\}"
assert r"\svsoftop" in run("simplify",r"\svproxop_{\svvarb}\left(\svvard\left\lVert\svvarb\right\rVert_1,\svvare\right)",variables=defs)
assert r"\svsoftop" in run("solve",r"\svzero{n}{1}\in\svvarb-\svvare+\svvard\svsubgradop_{\svvarb}\left(\left\lVert\svvarb\right\rVert_1\right)",target="w",variables=defs)
assert run("iterate","x_{k+1}:=x_k/2",lhs="x_{k+1}",rhs="x_k/2",values={"x":[8]},steps=3,start=0).endswith("1.0")
newton=run("iterate",r"x_{k+1}:=x_k-\frac{x_k^2-2}{2x_k}",lhs="x_{k+1}",rhs=r"x_k-\frac{x_k^2-2}{2x_k}",values={"x":[1]},steps=5,start=0)
assert abs(float(newton.split(r"\approx ")[1])-math.sqrt(2))<1e-8
defs[1]["rows"]="2";defs[4]["rows"]="2"
ista=run("iterate",r"\svvarb_{k+1}:=\svsoftop(\svvarb_k+\svvare,\svvard)",lhs=r"\svvarb_{k+1}",rhs=r"\svsoftop(\svvarb_k+\svvare,\svvard)",steps=2,start=0,variables=defs,values={"w":[0,0],"z":[2,.5],"lam":[1]})
assert "2.0" in ista and "matrix" in ista
for p in [
    dict(op="solve",latex=r"0\in x^2+\svsubgradop_x\left(\left|x\right|\right)^2",target="x"),
    dict(op="simplify",latex=r"\svproxop_x\left(-x^2,z\right)"),
    dict(op="iterate",latex="x_{k+1}:=1/x_k",lhs="x_{k+1}",rhs="1/x_k",steps=1,start=0,values={"x":[0]})]:
    assert "error" in json.loads(cas.calculate_json(json.dumps(p))),p
print("Gradient/Hessian, proximal operators, interval/L1 inclusions, Newton and vector iterations passed.")
