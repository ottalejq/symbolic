"""Optional regression tests: python test_optimize.py (SymPy, NumPy, SciPy)."""
import json
import re
from cas import calculate_json

def solve(op,latex,targets=('x',),**options):
    result=json.loads(calculate_json(json.dumps(dict(op=op,latex=latex,targets=targets,**options))))
    assert "lines" in result,result
    return result["lines"]

assert solve("opt_stationary","(x-3)^2")==[r"0=2 \cdot x - 6"]
assert r"\svsubgradop" in solve("opt_subgradient",r"(x-3)^2+2\left|x\right|")[0]
assert len(solve("opt_kkt","(x-3)^2",constraints=[r"x\le 1"]))==4
assert abs(float(solve("opt_numeric",r"(x-3)^2+2\left|x\right|")[0].split(r"\approx ")[1])-2)<1e-5
assert abs(float(solve("opt_numeric","x^2",constraints=[r"x\ge 1"])[0].split(r"\approx ")[1])-1)<1e-5
assert abs(float(solve("opt_numeric","-(x-3)^2",direction="max")[0].split(r"\approx ")[1])-3)<1e-5
defs=[dict(id="svvara",alias="X",kind="matrix",rows="2",cols="2"),dict(id="svvarb",alias="w",kind="vector",rows="2"),dict(id="svvarc",alias="y",kind="vector",rows="2"),dict(id="svvard",alias="lam",kind="scalar",assumptions={"real":True,"nonnegative":True})]
obj=r"\frac{1}{2}(\svvara\svvarb-\svvarc)^{\svtranspose}(\svvara\svvarb-\svvarc)+\svvard\left\lVert\svvarb\right\rVert_1"
assert r"\svsubgradop" in solve("opt_subgradient",obj,("w",),variables=defs)[0]
info=json.loads(solve("opt_prepare",obj,("w",),variables=defs)[0])
assert info["targets"][0]["shape"]==[2,1] and len(info["parameters"])==3
result=solve("opt_numeric",obj,("w",),variables=defs,values=dict(X=[1,0,0,1],y=[3,.5],lam=[1]))[0]
values=re.search(r"\\begin\{bmatrix\}(.*?)\\end\{bmatrix\}",result)[1].split(r"\\")
assert abs(float(values[0])-2)<1e-5 and abs(float(values[1]))<1e-5, result
assert "error" in json.loads(calculate_json(json.dumps(dict(op="opt_stationary",latex=r"\left|x\right|",targets=["x"]))))
print("Scalar and vector optimization, L1 epigraph, KKT, maximization and nonsmooth guards passed.")
