"""Regression tests for the method-independent optimization tools."""
import json
from cas import calculate_json

def solve(op,latex,targets=('x',),**options):
    r=json.loads(calculate_json(json.dumps(dict(op=op,latex=latex,targets=targets,**options))))
    assert "lines" in r,r
    return '\n'.join(r["lines"])

assert r"\mu=2" in solve("opt_curvature","x^4+x^2")
assert "No finite global" in solve("opt_smoothness","x^4+x^2")
assert "not convex" in solve("opt_curvature",r"\sin(x)")
assert "L=1" in solve("opt_smoothness",r"\sin(x)")
assert "check the" in solve("opt_curvature",r"\frac{1}{x}")
assert r"\svsubgradop" in solve("opt_conditions",r"x^2+2\left|x\right|")
assert "smooth part only" in solve("opt_smoothness",r"x^2+2\left|x\right|")
assert "L=2" in solve("opt_smoothness","x^2+y^2",("x","y"))
assert "KKT" in solve("opt_conditions","(x-3)^2",constraints=[r"x\le1"])
assert r"N_{\mathcal{C}}" in solve("opt_conditions","(x-3)^2",constraints=[r"x\le1"])
defs=[dict(id="svvara",alias="X",kind="matrix",rows="m",cols="n"),dict(id="svvarb",alias="w",kind="vector",rows="n"),dict(id="svvarc",alias="y",kind="vector",rows="m"),dict(id="svvard",alias="lam",kind="scalar",assumptions={"real":True,"nonnegative":True})]
obj=r"\frac{1}{2}(\svvara\svvarb-\svvarc)^{\svtranspose}(\svvara\svvarb-\svvarc)+\svvard\left\lVert\svvarb\right\rVert_1"
assert r"\svsubgradop" in solve("opt_conditions",obj,("w",),variables=defs)
res=solve("opt_curvature",obj,("w",),variables=defs)
assert "Objective convex" in res and r"\lambda_{\mathrm{min}}" in res
assert r"L=\lambda_{\mathrm{max}}" in solve("opt_smoothness",obj,("w",),variables=defs)
assert "L=0" in solve("opt_smoothness",r"\left\lVert\svvarb\right\rVert_1",("w",),variables=defs)
print("Analytical optimization regressions passed.")
