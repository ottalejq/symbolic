"""Small, strict LaTeX-to-SymPy adapter for Symbolic's math keyboard.

Registered MathLive commands map to symbols before any algebra. This parser does
not execute Python supplied by the notebook.
"""
import json
import re
import sympy as sp
from sympy.printing.latex import LatexPrinter
from sympy.core.function import AppliedUndef
from sympy.matrices.expressions import MatrixExpr, MatrixSymbol, MatMul, MatAdd, Identity, ZeroMatrix, Transpose, Adjoint, Determinant, Trace, KroneckerProduct, DiagMatrix, DiagonalMatrix, DiagonalOf
from sympy.matrices.exceptions import ShapeError

TOKEN = re.compile(r"\\[A-Za-z]+|\\[^A-Za-z]|(?:\d+(?:\.\d*)?|\.\d+)|[A-Za-z]|[^\s]")
SKIP = {r"\left", r"\right", r"\,", r"\;", r"\!", r"\:", r"\quad", r"\qquad", r"\displaystyle"}
FUNCTIONS = {r"\sin":sp.sin,r"\cos":sp.cos,r"\tan":sp.tan,r"\cot":sp.cot,r"\sec":sp.sec,r"\csc":sp.csc,
             r"\arcsin":sp.asin,r"\arccos":sp.acos,r"\arctan":sp.atan,r"\sinh":sp.sinh,r"\cosh":sp.cosh,
             r"\tanh":sp.tanh,r"\ln":sp.log,r"\log":sp.log,r"\exp":sp.exp}
CONSTANTS = {r"\pi":sp.pi,r"\infty":sp.oo}
DIFF = {r"\svdiffop",r"\svpartialop",r"\partial"}
TRAITS = {r"\alpha",r"\beta",r"\gamma",r"\delta",r"\epsilon",r"\varepsilon",r"\zeta",r"\eta",r"\theta",r"\vartheta",r"\iota",r"\kappa",r"\lambda",r"\mu",r"\nu",r"\xi",r"\rho",r"\varrho",r"\sigma",r"\varsigma",r"\tau",r"\upsilon",r"\phi",r"\varphi",r"\chi",r"\psi",r"\omega",r"\Gamma",r"\Delta",r"\Theta",r"\Lambda",r"\Xi",r"\Pi",r"\Sigma",r"\Upsilon",r"\Phi",r"\Psi",r"\Omega",r"\ell",r"\hbar"}
class InputError(ValueError): pass
def dimension(name):
    name=str(name)
    if re.fullmatch(r"[1-9]\d*",name):return sp.Integer(name)
    if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*",name):return sp.Symbol(name,integer=True,positive=True)
    raise InputError("Matrix dimensions must be positive integers or symbolic names (e.g. n).")

def variable_object(v):
    kind=v.get("kind","scalar")
    if kind in ("matrix","vector"):
        return MatrixSymbol(v["alias"],dimension(v.get("rows","n")),sp.S.One if kind=="vector" else dimension(v.get("cols","n")))
    return sp.Symbol(v["alias"])

class Differential(sp.Function):
    nargs=2

class MatrixRank(sp.Function):
    nargs=1
    is_commutative=True
    is_integer=True
    is_nonnegative=True
    @classmethod
    def eval(cls,a):
        if isinstance(a,Identity):return a.rows
        if isinstance(a,ZeroMatrix):return sp.S.Zero
        if isinstance(a,(Transpose,Adjoint)):return cls(a.arg)
        if isinstance(a,sp.Inverse):return a.rows


class Context:
    def __init__(self, definitions, dependent=None, independent=None):
        self.by_command = {"\\"+v["id"]: variable_object(v) for v in definitions}
        self.by_name = {v["alias"]: self.by_command["\\"+v["id"]] for v in definitions}
        self.names = {symbol: command+" " for command,symbol in self.by_command.items()}
        self.dependent = self.symbol(dependent) if dependent else None
        self.independent = self.symbol(independent) if independent else None
        if self.dependent is not None and self.dependent == self.independent:
            raise InputError("Dependent and independent variables must be different.")
        if isinstance(self.dependent,MatrixExpr) or isinstance(self.independent,MatrixExpr):raise InputError('ODE solving currently requires scalar variables.')
        self.function = sp.Function(self.dependent.name) if self.dependent is not None else None
    def symbol(self, name):
        return self.by_name.get(name, sp.Symbol(name)) if name else None
    def value(self,symbol):
        return self.function(self.independent) if self.function and symbol == self.dependent else symbol

class Parser:
    def __init__(self, source, ctx):
        # The differential glyph is explicitly upright; a plain d remains a variable.
        source = re.sub(r"\\mathrm\s*\{\s*d\s*\}", r"\\svdiffop ", source)
        self.ts = [x for x in TOKEN.findall(source) if x not in SKIP]
        self.i=0
        self.ctx=ctx
    def peek(self): return self.ts[self.i] if self.i<len(self.ts) else None
    def take(self):
        t=self.peek()
        if t is None: raise InputError("Incomplete expression.")
        self.i+=1
        return t
    def expect(self,t):
        if self.take()!=t: raise InputError("Expected "+t)
    def group(self, start="{", end="}"):
        self.expect(start); v=self.expr(); self.expect(end); return v
    def arg(self):
        return self.group() if self.peek()=="{" else self.atom()
    def exponent(self):
        return self.group() if self.peek()=="{" else self.atom()
    def parse(self):
        if not self.ts: raise InputError("Enter an expression first.")
        result=self.expr()
        if self.peek() is not None: raise InputError("Unsupported or incomplete notation near "+self.peek())
        return result
    def expr(self, minimum=0):
        left=self.factor()
        while True:
            t=self.peek()
            if t in (None, "}",")","]","|",",","="): break
            if t in ("+","-"): prec=10; op=t
            elif t in ("*",r"\cdot",r"\times","/",r"\div",r"\svkron",r"\otimes"): prec=20; op=t
            else: prec=20; op="implicit"
            if prec<minimum: break
            if op!="implicit": self.take()
            right=self.expr(prec+1)
            if op in ("+","-"):
                lm,rm=isinstance(left,MatrixExpr),isinstance(right,MatrixExpr)
                if lm and rm and left.shape!=right.shape:raise ShapeError("Matrix addition requires matching dimensions.")
                if lm!=rm:
                    if lm and right==0:right=ZeroMatrix(*left.shape)
                    elif rm and left==0:left=ZeroMatrix(*right.shape)
                    else:raise ShapeError("Cannot add a scalar to a matrix.")
                left=left+right if op=="+" else left-right
            elif op in ("/",r"\div"): left=self.divide(left,right)
            elif op in (r"\svkron",r"\otimes"):
                if not isinstance(left,MatrixExpr) or not isinstance(right,MatrixExpr):raise InputError("Kronecker product requires two matrices.")
                left=KroneckerProduct(left,right)
            else:
                if isinstance(left,MatrixExpr) and isinstance(right,MatrixExpr) and left.cols!=right.rows:raise ShapeError('Inner matrix dimensions must match.')
                left=left*right
        return left
    def factor(self):
        if self.peek() in ("+","-"):
            sign=self.take(); v=self.factor(); return v if sign=="+" else -v
        v=self.atom()
        if self.peek()=="^":
            self.take(); power=self.exponent()
            if isinstance(power,sp.Symbol) and power.name in ("svtranspose","svadjoint"):
                if not isinstance(v,MatrixExpr):raise InputError("Transpose requires a matrix or vector.")
                v=v.T if power.name=="svtranspose" else v.adjoint()
            else:
                if isinstance(v,MatrixExpr) and v.rows!=v.cols:raise ShapeError('Matrix powers require a square matrix.')
                v=v**power
        return v
    def atom(self):
        t=self.take()
        if t in ("{","(","["):
            v=self.expr(); self.expect({"{":"}","(":")","[":"]"}[t]);return v
        if t=="|":
            v=self.expr();self.expect("|");return sp.Abs(v)
        if t in DIFF:
            n=sp.S.One
            if self.peek()=="^": self.take();n=self.exponent()
            if not n.is_Integer or n<1: raise InputError("Derivative order must be a positive integer.")
            return Differential(self.factor(),n)
        if t in (r"\frac",r"\dfrac",r"\tfrac"):
            return self.divide(self.arg(),self.arg())
        if t==r"\sqrt":
            order=self.group("[","]") if self.peek()=="[" else 2
            return sp.root(self.arg(),order)
        if t in (r"\svtranspose",r"\svadjoint",r"\dagger"):
            return sp.Symbol("svtranspose" if t==r"\svtranspose" else "svadjoint")
        if t in (r"\svidentity",r"\svzero"):
            def read_dim():
                self.expect("{");parts=[]
                while self.peek() not in ("}",None):parts.append(self.take())
                self.expect("}");return dimension("".join(parts))
            rows=read_dim()
            return Identity(rows) if t==r"\svidentity" else ZeroMatrix(rows,read_dim())
        if t in (r"\svrank",r"\svdiag",r"\svdiagof"):
            value=self.atom() if self.peek() in ("{","(","[") else self.factor()
            if not isinstance(value,MatrixExpr):raise InputError("This operation requires a matrix or vector.")
            if t==r"\svrank":return MatrixRank(value)
            if t==r"\svdiagof":return DiagonalOf(value)
            if value.cols==1 or value.rows==1:return DiagMatrix(value)
            return DiagonalMatrix(value)
        if t in (r"\det",r"\svtrace"):
            value=self.atom() if self.peek() in ("{","(","[") else self.factor()
            if not isinstance(value,MatrixExpr) or value.rows!=value.cols:raise InputError("Determinant and trace require a square matrix.")
            return Determinant(value).doit() if t==r"\det" else Trace(value).doit()
        if t==r"\svfun":
            # Explicit, round-trippable symbolic function application.
            self.expect("{"); name=self.take(); self.expect("}")
            symbol=self.ctx.by_command.get(name,sp.Symbol(name))
            arg=self.arg()
            return sp.Function(symbol.name)(arg)
        if t in FUNCTIONS:
            fun=FUNCTIONS[t]
            power=None
            if self.peek()=="^":self.take();power=self.exponent()
            v=self.atom() if self.peek() in ("{","(","[") else self.factor()
            result=fun(v)
            return result if power is None else result**power
        if t==r"\int":
            return self.integral()
        if t==r"\sum":
            return self.summation()
        if t in CONSTANTS: return CONSTANTS[t]
        if re.fullmatch(r"(?:\d+(?:\.\d*)?|\.\d+)",t):return sp.Rational(t)
        if t in self.ctx.by_command: v=self.ctx.by_command[t]
        elif t==r"\mathrm":
            self.expect("{"); letters=[]
            while self.peek() not in ("}",None):letters.append(self.take())
            self.expect("}")
            if letters==["e"]:return sp.E
            if letters==["i"]:return sp.I
            raise InputError("Save decorated notation as a variable before calculating.")
        elif t in TRAITS: v=sp.Symbol(t[1:])
        elif re.fullmatch("[A-Za-z]",t): v=sp.Symbol(t)
        else: raise InputError("Unsupported notation: "+t)
        if self.peek()=="_":
            if isinstance(v,MatrixExpr):raise InputError("Define indexed matrices as separate variables.")
            self.take(); sub=self.arg()
            v=sp.Symbol(v.name+"_"+str(sub))
        return self.ctx.value(v)
    def divide(self,a,b):
        if isinstance(b,MatrixExpr):raise InputError("Matrix division is ambiguous. Use inverse and multiply on the correct side.")
        if isinstance(a,Differential) and isinstance(b,Differential):
            expr,order=a.args; var,border=b.args
            if border!=1: raise InputError("Use d^n y / d x^n for higher derivatives.")
            if order!=1:
                if not isinstance(var,sp.Pow) or var.exp!=order:raise InputError("Derivative orders must match.")
                var=var.base
            if not isinstance(var,sp.Symbol):raise InputError("Differentiate with respect to a variable.")
            return sp.Derivative(expr,(var,int(order)),evaluate=False)
        return a/b
    def bounds(self):
        low=high=None
        while self.peek() in ("_","^"):
            t=self.take()
            if t=="_":low=self.arg()
            else:high=self.arg()
        return low,high
    def integral(self):
        lo,hi=self.bounds()
        # Separate the integral expression from the first trailing differential.
        start=self.i; depth=0
        while self.i<len(self.ts):
            t=self.peek()
            if depth==0 and t in DIFF:break
            if t in ("{","(","["):depth+=1
            if t in ("}",")","]"):depth-=1
            if depth<0:break
            self.i+=1
        if self.peek() not in DIFF:raise InputError("An integral needs a differential, such as dx.")
        sub=Parser("",self.ctx);sub.ts=self.ts[start:self.i];expr=sub.parse()
        self.take(); var=self.atom()
        if not isinstance(var,sp.Symbol):raise InputError("Integral requires an integration variable.")
        if (lo is None)!=(hi is None):raise InputError("Complete both integration bounds.")
        return sp.Integral(expr,var if lo is None else (var,lo,hi))
    def summation(self):
        # Standard MathLive sum bounds use i=lower; handle the relation explicitly.
        if self.peek()!="_":raise InputError("Sum requires lower and upper bounds.")
        self.take();self.expect("{");index=self.atom();self.expect("=");lo=self.expr();self.expect("}")
        self.expect("^");hi=self.arg()
        if not isinstance(index,sp.Symbol):raise InputError("Sum requires an index variable.")
        return sp.Sum(self.factor(),(index,lo,hi))

class NotebookPrinter(LatexPrinter):
    def __init__(self,ctx):
        super().__init__({"symbol_names":ctx.names,"mul_symbol":"dot","imaginary_unit":"ri"})
        self.ctx=ctx
    def _matrix_operand(self,expr):
        value=self._print(expr)
        return value if isinstance(expr,(MatrixSymbol,Identity,ZeroMatrix)) else r"\left("+value+r"\right)"
    def _print_Transpose(self,expr):
        return self._matrix_operand(expr.arg)+r"^{\svtranspose}"
    def _print_Adjoint(self,expr):
        return self._matrix_operand(expr.arg)+r"^{\svadjoint}"
    def _print_Determinant(self,expr):
        return r"\det\left("+self._print(expr.arg)+r"\right)"
    def _print_Trace(self,expr):
        return r"\svtrace\left("+self._print(expr.arg)+r"\right)"
    def _print_Identity(self,expr):
        return r"\svidentity{"+str(expr.rows)+"}"
    def _print_ZeroMatrix(self,expr):
        return r"\svzero{"+str(expr.rows)+"}{"+str(expr.cols)+"}"
    def _print_KroneckerProduct(self,expr):
        return r"\svkron ".join(self._matrix_operand(a) for a in expr.args)
    def _print_DiagMatrix(self,expr):
        return r"\svdiag\left("+self._print(expr.args[0])+r"\right)"
    def _print_DiagonalMatrix(self,expr):
        return r"\svdiag\left("+self._print(expr.arg)+r"\right)"
    def _print_DiagonalOf(self,expr):
        return r"\svdiagof\left("+self._print(expr.arg)+r"\right)"
    def _print_MatrixRank(self,expr,exp=None):
        value=r"\svrank\left("+self._print(expr.args[0])+r"\right)"
        return value if exp is None else value+"^{"+str(exp)+"}"
    def _print_Function(self,expr,exp=None):
        if isinstance(expr,AppliedUndef) and len(expr.args)==1:
            name=expr.func.__name__
            label=self.ctx.names.get(sp.Symbol(name),name)
            call=r"\svfun{"+label+"}{"+self._print(expr.args[0])+"}"
            return call if exp is None else "{"+call+"}^{"+str(exp)+"}"
        if isinstance(expr,Differential):
            a,n=expr.args
            return r"\svdiffop "+("" if n==1 else "^{"+self._print(n)+"}")+self._print(a)
        return super()._print_Function(expr,exp)
    def _print_Derivative(self,expr):
        if len(expr.variable_count)==1:
            x,n=expr.variable_count[0]
            sup="" if n==1 else "^{"+str(n)+"}"
            return r"\frac{\svdiffop "+sup+self._print(expr.expr)+r"}{\svdiffop "+self._print(x)+sup+"}"
        return super()._print_Derivative(expr)
    def _print_Exp1(self,expr):return r"\mathrm{e}"
    def _print_ImaginaryUnit(self,expr):return r"\mathrm{i}"
    def _print_exp(self,expr,exp=None):
        body=r"\mathrm{e}^{"+self._print(expr.args[0])+"}"
        return body if exp is None else "{"+body+"}^{"+str(exp)+"}"

def differential_equation(expr,ctx):
    ds=expr.atoms(Differential)
    if not ds:return expr
    if not ctx.function:raise InputError("Choose dependent and independent variables with Solve ODE.")
    y=ctx.function(ctx.independent);x=ctx.independent
    replacements={}
    for d in ds:
        if d.args==(y,1):replacements[d]=sp.Derivative(y,x)
        elif d.args==(x,1):replacements[d]=sp.S.One
        else:raise InputError("Differential forms must contain only first-order dx and dy.")
    # Only homogeneous linear differential forms M dx + N dy = 0 are valid here.
    dummy={d:sp.Dummy() for d in ds}
    try:
        p=sp.Poly(expr.xreplace(dummy),*dummy.values())
        if any(sum(monom)!=1 for monom,coeff in p.terms()):raise InputError("A differential equation must be linear in dx and dy.")
    except sp.PolynomialError as e:raise InputError("Unsupported differential form.") from e
    return expr.xreplace(replacements)

def explicit_value_equation(equation, expected=None):
    """Treat an isolated function value as an algebraic unknown.

    Keep implicit equations, derivatives, and other calls of that same function
    intact. An ODE solver may still need the full function representation.
    """
    if not isinstance(equation, sp.Equality):
        return equation
    for call, other in ((equation.lhs, equation.rhs), (equation.rhs, equation.lhs)):
        if not isinstance(call, AppliedUndef) or len(call.args)!=1 or not isinstance(call.args[0],sp.Symbol):
            continue
        if expected is not None and call!=expected:
            continue
        value=sp.Symbol(call.func.__name__)
        if other.has(value) or any(f.func==call.func for f in other.atoms(AppliedUndef)):
            continue
        return sp.Eq(value,other,evaluate=False)
    return equation

def matrix_sides(sides):
    left,right=sides[0],sides[1] if len(sides)>1 else sp.S.Zero
    if isinstance(left,MatrixExpr) and right==0:right=ZeroMatrix(*left.shape)
    if isinstance(right,MatrixExpr) and left==0:left=ZeroMatrix(*right.shape)
    if not isinstance(left,MatrixExpr) or not isinstance(right,MatrixExpr) or left.shape!=right.shape:
        raise InputError("Matrix equation sides must have matching dimensions.")
    return left,right

def matrix_product(factors, size):
    return MatMul(*factors).doit() if factors else Identity(size)

def inverse_checked(value):
    if value.rows!=value.cols:raise InputError("Cannot isolate the variable using a non-square inverse.")
    if isinstance(value,ZeroMatrix):raise InputError("Coefficient matrix is singular.")
    return value.inverse().doit()

def split_matrix_term(term,target):
    coefficient,mats=term.as_coeff_matrices() if isinstance(term,MatMul) else (sp.S.One,[term])
    if mats.count(target)!=1 or any(m.has(target) for m in mats if m!=target):
        raise InputError("Matrix Solve supports equations linear in the selected matrix.")
    i=mats.index(target)
    left=matrix_product(mats[:i],target.rows)
    if coefficient!=1:left=MatMul(coefficient,left).doit()
    return left,matrix_product(mats[i+1:],target.cols)

def solve_matrix(sides,target):
    left,right=matrix_sides(sides)
    residual=(left-right).expand()
    terms=list(residual.args) if isinstance(residual,MatAdd) else [residual]
    dependent=[t for t in terms if t.has(target)]
    independent=[t for t in terms if not t.has(target)]
    if not dependent:raise InputError("Selected matrix is absent after simplification.")
    parts=[split_matrix_term(t,target) for t in dependent]
    if all(r==parts[0][1] for l,r in parts):
        L=MatAdd(*(l for l,r in parts)).doit() if len(parts)>1 else parts[0][0]
        R=parts[0][1]
    elif all(l==parts[0][0] for l,r in parts):
        L=parts[0][0]
        R=MatAdd(*(r for l,r in parts)).doit()
    else:raise InputError("Cannot isolate this matrix by left/right multiplication (e.g. Sylvester equation).")
    rhs=-MatAdd(*independent).doit() if independent else ZeroMatrix(*residual.shape)
    return MatMul(inverse_checked(L),rhs,inverse_checked(R)).doit()

def matrix_factor(expr):
    if not isinstance(expr,MatAdd):return expr
    terms=[]
    for term in expr.args:
        c,m=term.as_coeff_matrices() if isinstance(term,MatMul) else (sp.S.One,[term])
        terms.append((c,m))
    # Factor only common ordered outer products, never commute matrix factors.
    if all(m and m[0]==terms[0][1][0] for c,m in terms):
        outer=terms[0][1][0]
        rest=MatAdd(*(MatMul(c,matrix_product(m[1:],outer.cols)).doit() for c,m in terms)).doit()
        return MatMul(outer,rest).doit()
    if all(m and m[-1]==terms[0][1][-1] for c,m in terms):
        outer=terms[0][1][-1]
        rest=MatAdd(*(MatMul(c,matrix_product(m[:-1],outer.rows)).doit() for c,m in terms)).doit()
        return MatMul(rest,outer).doit()
    return expr

def calculate(payload):
    op=payload["op"]; raw=payload["latex"]; defs=payload.get("variables",[])
    if len(raw)>12000:raise InputError("Expression is too long.")
    ctx=Context(defs,payload.get("dependent") if op=="ode" else None,payload.get("independent") if op=="ode" else None)
    pr=NotebookPrinter(ctx)
    # Split only top-level equalities, not e.g. a summation index i=1.
    depth=0; positions=[]
    for match in TOKEN.finditer(raw):
        token=match[0]
        if token in ("{","(","["):depth+=1
        elif token in ("}",")","]"):depth-=1
        elif token=="=" and depth==0:positions.append(match.start())
    if len(positions)>1:raise InputError("Use one equality per line.")
    expressions=[raw] if not positions else [raw[:positions[0]],raw[positions[0]+1:]]
    sides=[Parser(side,ctx).parse() for side in expressions]
    if op=="ode":
        if ctx.function is None:raise InputError("Choose dependent and independent variables.")
        y=ctx.function(ctx.independent)
        eq=differential_equation(sides[0]-(sides[1] if len(sides)>1 else 0),ctx)
        if not eq.has(sp.Derivative):raise InputError("Enter a differential equation using a derivative or d notation.")
        sol=sp.dsolve(eq,y)
        return [pr.doprint(explicit_value_equation(s,y)) for s in (sol if isinstance(sol,list) else [sol])]
    if any(v.has(Differential) for v in sides):raise InputError("Use Solve ODE for differential forms.")
    if op=="solve":
        x=ctx.symbol(payload.get("target"))
        if x is None:raise InputError("Choose a variable.")
        if isinstance(x,MatrixSymbol):
            solution=solve_matrix(sides,x)
            return [pr.doprint(x)+" = "+pr.doprint(solution)]
        if any(isinstance(v,MatrixExpr) for v in sides):raise InputError("Select a matrix or vector to solve a matrix equation.")
        equation=sp.Eq(sides[0],sides[1] if len(sides)>1 else 0,evaluate=False)
        # Old explicit ODE results contain f(x). An isolated function value can
        # be rearranged like an ordinary symbol; do not strip arbitrary calls.
        if len(sides)==2:equation=explicit_value_equation(equation)
        eq=equation.lhs-equation.rhs
        if not eq.has(x):raise InputError("Selected variable is absent after simplification.")
        sol=sp.solve(eq,x)
        if not sol:raise InputError("No explicit solution found.")
        return [pr.doprint(sp.Eq(x,s,evaluate=False)) for s in sol]
    if op in ("diff","integrate"):
        if len(sides)!=1:raise InputError("Select an expression without an equals sign.")
        x=ctx.symbol(payload.get("target"))
        if x is None:raise InputError("Choose a variable.")
        if isinstance(x,MatrixExpr) or isinstance(sides[0],MatrixExpr):raise InputError("Matrix differentiation and integration are not implemented.")
        return [pr.doprint(sp.diff(sides[0],x) if op=="diff" else sp.integrate(sides[0],x))]
    transform={"simplify":lambda x:sp.simplify(x.doit()),"expand":sp.expand,"factor":lambda x:matrix_factor(x) if isinstance(x,MatrixExpr) else sp.factor(x),"evaluate":lambda x:x.doit()}.get(op)
    if transform is None:raise InputError("Unknown operation.")
    return ["=".join(pr.doprint(transform(s)) for s in sides)]

def calculate_json(request):
    try:return json.dumps({"lines":calculate(json.loads(request))})
    except ShapeError:return json.dumps({"error":"Incompatible matrix dimensions for this operation."})
    except Exception as e:return json.dumps({"error":str(e) or type(e).__name__})
