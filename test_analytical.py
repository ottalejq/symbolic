"""Regression cases for general symbolic differentiation and set membership."""
import json
from cas import calculate_json

def solve(op,latex,target="x",**options):
    r=json.loads(calculate_json(json.dumps(dict(op=op,latex=latex,target=target,**options))))
    assert "lines" in r,r
    assert not any(line.startswith(r"\text{") for line in r["lines"]),r
    return r

assert "2" in solve("subgradient","x^2")["lines"][0]
assert r"\svsubgradop" in solve("subgradient",r"x^2+2\left|x\right|")["lines"][0]
assert solve("solve",r"0\in x-3+2\svsubgradop_x(\left|x\right|)")["lines"]==["x=1"]
assert r"\begin{cases}" in solve("solve",r"0\in x^2+\svsubgradop_x(\left|x\right|)")["lines"][0]
assert r"\leq" in solve("solve",r"x^2\le4")["lines"][0]
defs=[dict(id="svvara",alias="X",kind="matrix",rows="m",cols="n"),dict(id="svvarb",alias="w",kind="vector",rows="n"),dict(id="svvarc",alias="y",kind="vector",rows="m"),dict(id="svvard",alias="a",kind="scalar",assumptions={"real":True,"nonnegative":True})]
obj=r"(\svvara\svvarb-\svvarc)^{\svtranspose}(\svvara\svvarb-\svvarc)+\svvard\left\lVert\svvarb\right\rVert_1"
r=solve("subgradient",obj,"w",variables=defs)
assert len(r["lines"])==1 and r"\svsubgradop" in r["lines"][0]
expr=r["lines"][0]
for op in ("simplify","expand","factor","evaluate"):
    for source in (expr,r"0\in "+expr):
        out=solve(op,source,"w",variables=defs)["lines"][0]
        assert r"\svsubgradop" in out
        assert (r"\in " in out)==(r"\in " in source)
for source in (expr,r"0\in "+expr):
    r=solve("solve",source,"w",variables=defs)
    assert r"\begin{cases}" in r["lines"][0] and r"_{i}" in r["lines"][0] and "component" in r["notes"][0],r
# Sign-unknown weight remains formal; do not claim a convex subdifferential identity.
defs[-1]["assumptions"]={"real":True}
r=solve("subgradient",obj,"w",variables=defs)
assert r"\svsubgradop" in solve("simplify",r["lines"][0],"w",variables=defs)["lines"][0]
assert "nonnegative" in json.loads(calculate_json(json.dumps(dict(op="solve",latex=r["lines"][0],target="w",variables=defs))))["error"]
print("Subgradients, implicit L1 cases, membership algebra and inequality regressions passed.")
