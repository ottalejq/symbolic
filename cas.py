"""Small, strict LaTeX-to-SymPy adapter for Symbolic's math keyboard.

Registered MathLive commands map to symbols before any algebra. This parser does
not execute Python supplied by the notebook.
"""
import json
import math
import re
import sympy as sp
from sympy.printing.latex import LatexPrinter
from sympy.core.function import AppliedUndef
from sympy.matrices.expressions import MatrixExpr, MatrixSymbol, MatMul, MatAdd, Identity, ZeroMatrix, Transpose, Adjoint, Determinant, Trace, KroneckerProduct, DiagMatrix, DiagonalMatrix, DiagonalOf
from sympy.matrices.exceptions import ShapeError
from sympy.matrices.expressions.matexpr import MatrixElement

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
    # Derived shapes (e.g. Kronecker products) may multiply dimensions.
    # Accept only positive integer factors and named factors, optionally
    # raised to positive integer powers; never evaluate user input as code.
    factors=re.split(r"(?<!\*)\*(?!\*)",name)
    if len(factors)>1 or "**" in name:
        values=[]
        for factor in factors:
            match=re.fullmatch(r"([1-9]\d*|[A-Za-z][A-Za-z0-9_]*)(?:\*\*([1-9]\d*))?",factor)
            if not match:break
            values.append(dimension(match[1])**int(match[2] or 1))
        else:return sp.Mul(*values)
    raise InputError("Matrix dimensions must be positive integers or symbolic names (e.g. n).")

def scalar_properties(v):
    flags=v.get("assumptions",{}) or {}
    allowed={"real","complex","integer","positive","negative","nonnegative","nonpositive"}
    props={k:True for k,val in flags.items() if k in allowed and val is True}
    # Nonzero does not imply real for a complex-valued symbol.
    if flags.get("nonzero") is True:props["zero"]=False
    return props

def variable_object(v):
    kind=v.get("kind","scalar")
    if kind in ("matrix","vector"):
        return MatrixSymbol(v["alias"],dimension(v.get("rows","n")),sp.S.One if kind=="vector" else dimension(v.get("cols","n")))
    return sp.Symbol(v["alias"],**scalar_properties(v))

class NotebookMatrixCall(MatrixExpr):
    """An opaque, shaped function value; preserve its arguments and shape."""
    def __new__(cls,name,rows,cols,*arguments):
        return MatrixExpr.__new__(cls,sp.sympify(name),sp.sympify(rows),sp.sympify(cols),*map(sp.sympify,arguments))
    @property
    def shape(self):return self.args[1:3]
    @property
    def free_symbols(self):
        return set().union(*(a.free_symbols for a in self.args[1:]))
    def _entry(self,i,j,**kwargs):return MatrixElement(self,i,j)

class FormalDifferential(sp.Function):
    nargs=2

class MatrixDifferential(MatrixExpr):
    """A formal differential with the same shape as its operand."""
    @property
    def shape(self):return self.args[0].shape
    @property
    def free_symbols(self):return self.args[0].free_symbols
    def _entry(self,i,j,**kwargs):return MatrixElement(self,i,j)

def differential(value,order=sp.S.One):
    return MatrixDifferential(value,order) if isinstance(value,MatrixExpr) else FormalDifferential(value,order)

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


class NotebookNorm(sp.Function):
    nargs=2
    is_real=True
    is_nonnegative=True
    @classmethod
    def eval(cls,value,p):
        if p!=sp.oo and (p.is_number is not True or p.is_real is not True or p<1):
            raise InputError("Use a numerical norm order p ≥ 1 or infinity.")
        if isinstance(value,sp.MatrixBase):
            entries=[sp.Abs(x) for x in value]
            if p==sp.oo:return sp.Max(*entries)
            return sp.Add(*(x**p for x in entries))**(1/p)
        if isinstance(value,MatrixExpr):
            if value.rows!=1 and value.cols!=1:raise InputError("Vector p-norms require a row or column vector.")
            # Keep vector norms formal: even the 2-norm is not smooth at zero.
            return None
        else:return sp.Abs(value)

    def _eval_power(self,exponent):
        value,p=self.args
        if p==2 and exponent==2 and isinstance(value,MatrixExpr):
            return Trace(value.T*value if value.cols==1 else value*value.T)

class ScalarSubgradient(sp.Function):
    nargs=2

class MatrixSubgradient(MatrixExpr):
    @property
    def shape(self):return self.args[0].shape
    def _entry(self,i,j,**kwargs):return MatrixElement(self,i,j)

class MatrixSoftThreshold(MatrixExpr):
    def __new__(cls,value,threshold):
        if isinstance(value,sp.MatrixBase):
            return value.applyfunc(lambda z:soft_threshold(z,threshold))
        if not isinstance(value,MatrixExpr):raise InputError("Soft threshold needs a real scalar or matrix.")
        return MatrixExpr.__new__(cls,value,threshold)
    @property
    def shape(self):return self.args[0].shape
    def _entry(self,i,j,**kwargs):return soft_threshold(self.args[0][i,j],self.args[1])
    def doit(self,**kwargs):
        return MatrixSoftThreshold(self.args[0].doit(**kwargs),self.args[1].doit(**kwargs))

def soft_threshold(value,threshold):
    if threshold.is_nonnegative is not True:
        raise InputError("The soft-threshold level must be nonnegative.")
    if isinstance(value,(MatrixExpr,sp.MatrixBase)):return MatrixSoftThreshold(value,threshold)
    return sp.sign(value)*sp.Max(sp.Abs(value)-threshold,0)

class Context:
    def __init__(self, definitions, dependent=None, independent=None):
        self.by_command = {"\\"+v["id"]: variable_object(v) for v in definitions}
        self.by_name = {v["alias"]: self.by_command["\\"+v["id"]] for v in definitions}
        self.names = {symbol: command+" " for command,symbol in self.by_command.items()}
        self.metadata={self.by_command["\\"+v["id"]]:v for v in definitions}
        self.symmetric={obj for obj,v in self.metadata.items() if isinstance(obj,MatrixExpr) and obj.rows==obj.cols and v.get("symmetric") is True}
        self.dependent = self.symbol(dependent) if dependent else None
        self.independent = self.symbol(independent) if independent else None
        if self.dependent is not None and self.dependent == self.independent:
            raise InputError("Dependent and independent variables must be different.")
        if isinstance(self.dependent,MatrixExpr) or isinstance(self.independent,MatrixExpr):raise InputError('ODE solving currently requires scalar variables.')
        self.function = self.call(self.dependent,[self.independent]).func if self.dependent is not None and self.independent is not None else None
    def symbol(self, name):
        return self.by_name.get(name, sp.Symbol(name)) if name else None
    def is_function(self,symbol):
        return bool(self.metadata.get(symbol,{}).get("function"))
    def call(self,symbol,args):
        if isinstance(symbol,MatrixExpr):
            if not self.is_function(symbol):raise InputError("Declare the matrix-valued function first.")
            return NotebookMatrixCall(sp.Symbol(symbol.name),*symbol.shape,*args)
        properties=scalar_properties(self.metadata.get(symbol,{}))
        return sp.Function(symbol.name.lstrip("\\"),**properties)(*args)
    def refine(self,value):
        if not self.symmetric:return value
        return value.replace(lambda x:isinstance(x,Transpose) and x.arg in self.symmetric,lambda x:x.arg)
    def value(self,symbol):
        return self.function(self.independent) if self.function and symbol == self.dependent else symbol

class Parser:
    def __init__(self, source, ctx):
        # The differential glyph is explicitly upright; a plain d remains a variable.
        source = re.sub(r"\\mathrm\s*\{\s*d\s*\}", r"\\svdiffop ", source)
        source = re.sub(r"\\(?:left|mleft)\s*\|",r"\\lvert ",source)
        source = re.sub(r"\\(?:right|mright)\s*\|",r"\\rvert ",source)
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
            if t in (None, "}",")","]","|",r"\rVert",r"\rvert",",","="): break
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
                    # Natural scalar objective notation: vector inner product + scalar penalty.
                    if lm and is_inner_product(left,self.ctx) and right!=0:
                        left=Trace(left);lm=False
                    elif rm and is_inner_product(right,self.ctx) and left!=0:
                        right=Trace(right);rm=False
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
                v=self.ctx.refine(v.T) if power.name=="svtranspose" else v.adjoint()
            else:
                if isinstance(v,MatrixExpr) and v.rows!=v.cols:raise ShapeError('Matrix powers require a square matrix.')
                v=v**power
        return v
    def atom(self):
        t=self.take()
        if t==r"\lVert":
            value=self.expr();self.expect(r"\rVert")
            self.expect("_");return NotebookNorm(value,self.arg())
        if t in (r"\svsubgradop",r"\svproxop",r"\svgradop",r"\svhessop"):
            self.expect("_");x=self.arg()
            if not isinstance(x,(sp.Symbol,MatrixSymbol)):raise InputError("Choose a variable in the operator subscript.")
            self.expect("(");f=self.expr()
            if t!=r"\svsubgradop" and getattr(self.ctx,"assignments",None):
                f=expand_assignments(f,self.ctx.assignments,self.ctx,hold=x)
            if t==r"\svproxop":
                self.expect(",");z=self.expr();self.expect(")")
                return proximal(f,x,z,self.ctx,NotebookPrinter(self.ctx))
            self.expect(")")
            if t==r"\svsubgradop":
                if not getattr(self.ctx,"allow_subgradient",False):raise InputError("Use a subgradient in a set-valued inclusion.")
                return MatrixSubgradient(x,f) if isinstance(x,MatrixExpr) else ScalarSubgradient(x,f)
            return calculus_order(f,[x],2 if t==r"\svhessop" else 1,self.ctx,NotebookPrinter(self.ctx))
        if t in (r"\svsignop",r"\svsoftop"):
            self.expect("(");v=self.expr()
            if t==r"\svsoftop":
                self.expect(",");c=self.expr();self.expect(")");return soft_threshold(v,c)
            self.expect(")")
            if isinstance(v,MatrixExpr):raise InputError("Use soft threshold for vectors.")
            return sp.sign(v)
        if t in (r"\svnorm",r"\svabs"):
            value=self.arg()
            return NotebookNorm(value,self.arg() if t==r"\svnorm" else sp.S.One)
        if t in (r"\min",r"\max",r"\svmin",r"\svmax"):
            self.expect("(");args=[self.expr()]
            while self.peek()==",":self.take();args.append(self.expr())
            self.expect(")")
            if any(isinstance(v,MatrixExpr) for v in args):raise InputError("Minimum and maximum require scalar arguments.")
            return (sp.Min if t in (r"\min",r"\svmin") else sp.Max)(*args)
        if t in ("{","(","["):
            v=self.expr(); self.expect({"{":"}","(":")","[":"]"}[t]);return v
        if t in ("|",r"\lvert"):
            v=self.expr();self.expect("|" if t=="|" else r"\rvert")
            if isinstance(v,MatrixExpr):raise InputError("Use a vector norm for matrix-valued expressions.")
            return sp.Abs(v)
        if t in DIFF:
            n=sp.S.One
            if self.peek()=="^": self.take();n=self.exponent()
            if not n.is_Integer or n<1: raise InputError("Derivative order must be a positive integer.")
            return differential(self.factor(),n)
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
        if t in (r"\svfun",r"\operatorname",r"\svapply"):
            # Explicit function notation, distinct from implicit multiplication.
            if t==r"\svapply":name=self.take()
            else:self.expect("{"); name=self.take(); self.expect("}")
            symbol=self.ctx.by_command.get(name,sp.Symbol(name))
            if name not in self.ctx.by_command and re.fullmatch(r"\\svvar[a-z]+",name):raise InputError("A function is no longer defined. Register it on a notebook line.")
            if name not in self.ctx.by_command and not re.fullmatch(r"[A-Za-z]",name) and name not in TRAITS:raise InputError("Choose a saved variable as the function name.")
            start,end=("{","}") if t==r"\svfun" else ("(",")")
            self.expect(start); args=[self.expr()]
            while self.peek()==",":self.take();args.append(self.expr())
            self.expect(end)
            return self.ctx.call(symbol,args)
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
        elif re.fullmatch(r"\\svvar[a-z]+",t):raise InputError("A variable is no longer defined. Register it on a notebook line.")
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
        if self.ctx.is_function(v) and self.peek()=="(":
            self.take();args=[self.expr()]
            while self.peek()==",":self.take();args.append(self.expr())
            self.expect(")")
            return self.ctx.call(v,args)
        return self.ctx.value(v)
    def divide(self,a,b):
        if isinstance(b,MatrixExpr):raise InputError("Matrix division is ambiguous. Use inverse and multiply on the correct side.")
        if isinstance(a,FormalDifferential) and isinstance(b,FormalDifferential):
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
    def _print_sign(self,expr,exp=None):
        value=r"\svsignop\left("+self._print(expr.args[0])+r"\right)"
        return value if exp is None else "{"+value+"}^{"+str(exp)+"}"
    def _print_MatrixSoftThreshold(self,expr):
        return r"\svsoftop\left("+", ".join(self._print(a) for a in expr.args)+r"\right)"
    def _print_ScalarSubgradient(self,expr,exp=None):
        return r"\svsubgradop_{"+self._print(expr.args[0])+r"}\left("+self._print(expr.args[1])+r"\right)"
    def _print_MatrixSubgradient(self,expr):
        return self._print_ScalarSubgradient(expr)
    def _print_NotebookNorm(self,expr,exp=None):
        value=r"\left\lVert "+self._print(expr.args[0])+r"\right\rVert_{"+self._print(expr.args[1])+"}"
        return value if exp is None else "{"+value+"}^{"+str(exp)+"}"
    def _print_Abs(self,expr,exp=None):
        value=r"\left|"+self._print(expr.args[0])+r"\right|"
        return value if exp is None else "{"+value+"}^{"+str(exp)+"}"
    def _print_Min(self,expr):
        return r"\min\left("+", ".join(self._print(a) for a in expr.args)+r"\right)"
    def _print_Max(self,expr):
        return r"\max\left("+", ".join(self._print(a) for a in expr.args)+r"\right)"
    def _print_MatrixRank(self,expr,exp=None):
        value=r"\svrank\left("+self._print(expr.args[0])+r"\right)"
        return value if exp is None else value+"^{"+str(exp)+"}"
    def _print_NotebookMatrixCall(self,expr):
        name=expr.args[0].name
        label=self._print(self.ctx.symbol(name))
        return r"\svapply "+label+r"\left("+", ".join(self._print(a) for a in expr.args[3:])+r"\right)"
    def _print_Function(self,expr,exp=None):
        if isinstance(expr,AppliedUndef):
            name=expr.func.__name__
            label=self._print(self.ctx.symbol(name))
            call=r"\svapply "+label+r"\left("+", ".join(self._print(a) for a in expr.args)+r"\right)"
            return call if exp is None else "{"+call+"}^{"+str(exp)+"}"
        return super()._print_Function(expr,exp)
    def _print_MatrixDifferential(self,expr):
        value,n=expr.args
        body=self._print(value)
        if not isinstance(value,MatrixSymbol):body=r"\left("+body+r"\right)"
        return r"\svdiffop "+("" if n==1 else "^{"+self._print(n)+"}")+body
    def _print_FormalDifferential(self,expr,exp=None):
        a,n=expr.args
        body=self._print(a)
        if not isinstance(a,(sp.Symbol,AppliedUndef)):body=r"\left("+body+r"\right)"
        out=r"\svdiffop "+("" if n==1 else "^{"+self._print(n)+"}")+body
        return out if exp is None else r"\left("+out+r"\right)^{"+str(exp)+"}"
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
    ds=expr.atoms(FormalDifferential)
    if not ds:return expr
    if not ctx.function:raise InputError("Choose dependent and independent variables with Solve ODE.")
    y=ctx.function(ctx.independent);x=ctx.independent
    replacements={}
    for d in ds:
        if d.args==(y,1):replacements[d]=sp.Derivative(y,x)
        elif d.args==(x,1):replacements[d]=sp.S.One
        else:raise InputError("FormalDifferential forms must contain only first-order dx and dy.")
    # Only homogeneous linear differential forms M dx + N dy = 0 are valid here.
    dummy={d:sp.Dummy() for d in ds}
    try:
        p=sp.Poly(expr.xreplace(dummy),*dummy.values())
        if any(sum(monom)!=1 for monom,coeff in p.terms()):raise InputError("A differential equation must be linear in dx and dy.")
    except sp.PolynomialError as e:raise InputError("Unsupported differential form.") from e
    return expr.xreplace(replacements)

def explicit_value_equation(equation, expected=None, ctx=None):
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
        value=ctx.symbol(call.func.__name__) if ctx is not None else sp.Symbol(call.func.__name__)
        if expected is None and ctx is not None and ctx.is_function(value):continue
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
    # Pull a commuting scalar outside the inverse so common factors in the
    # normal equations cancel; keep the matrix factors in their original order.
    if isinstance(value,MatMul):
        coefficient,factors=value.as_coeff_matrices()
        if coefficient!=1:
            return MatMul(1/coefficient,MatMul(*factors).doit().inverse()).doit()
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


RELATIONS={"=":sp.Eq,"<":sp.Lt,">":sp.Gt,r"\le":sp.Le,r"\leq":sp.Le,r"\ge":sp.Ge,r"\geq":sp.Ge,r"\ne":sp.Ne,r"\neq":sp.Ne}
def parse_relation(raw,ctx):
    if len(raw)>12000:raise InputError("Expression is too long.")
    depth=0; positions=[]
    for match in TOKEN.finditer(raw):
        token=match[0]
        if token in ("{","(","["):depth+=1
        elif token in ("}",")","]"):depth-=1
        elif token in RELATIONS and depth==0:positions.append(match)
    if len(positions)>1:raise InputError("Use one relation per line.")
    if not positions:return [Parser(raw,ctx).parse()],""
    m=positions[0]
    return [Parser(raw[:m.start()],ctx).parse(),Parser(raw[m.end():],ctx).parse()],m[0]

def compile_rule(rule,ctx):
    sides,relation=parse_relation(rule["latex"],ctx)
    if not relation:raise InputError("A rule needs an equality or inequality.")
    lhs,rhs=sides
    if isinstance(lhs,MatrixExpr)!=isinstance(rhs,MatrixExpr) or isinstance(lhs,MatrixExpr) and lhs.shape!=rhs.shape:
        raise InputError("Both sides of a rule must have the same shape.")
    wilds={}
    for name in rule.get("patterns",[]):
        sym=ctx.symbol(name)
        if not isinstance(sym,sp.Symbol) or not lhs.has(sym):raise InputError("Each placeholder must be a scalar symbol on the left side.")
        properties=scalar_properties(ctx.metadata.get(sym,{}))
        # A declared placeholder must respect its registered assumptions.
        tests=tuple(lambda value,k=k,expected=expected:getattr(value,"is_"+k,None) is expected for k,expected in properties.items())
        wilds[sym]=sp.Wild("rule_"+name,properties=tests)
    if wilds and lhs in wilds:raise InputError("A wildcard alone would match every expression. Use a structured left side.")
    condition=None
    if rule.get("condition"):
        cs,rel=parse_relation(rule["condition"],ctx)
        if not rel:raise InputError("A condition must be an equality or inequality.")
        condition=RELATIONS[rel](*cs,evaluate=False).xreplace(wilds)
    return lhs.xreplace(wilds),rhs.xreplace(wilds),relation,condition,tuple(wilds.values())

def rewrite(expr,compiled,top_only=False):
    lhs,rhs,rel,condition,wilds=compiled
    if expr.has(sp.Integral,sp.Sum) and not top_only:
        raise InputError("Rewrite bound expressions separately to avoid variable capture.")
    hits=0;blocked=False
    def replacement(node):
        nonlocal hits,blocked
        if not wilds:
            if node!=lhs:return None
            bindings={}
        else:
            # Restrict algebraic matching to nodes with the same outer operator
            # and arity; avoid matching sums/products through neutral elements.
            if node.func!=lhs.func or len(node.args)!=len(lhs.args):return None
            bindings=node.match(lhs)
            if bindings is None or any(w not in bindings for w in wilds):return None
            if lhs.xreplace(bindings)!=node:return None
        if condition is not None and sp.simplify(condition.xreplace(bindings)) is not sp.S.true:
            blocked=True;return None
        result=rhs.xreplace(bindings)
        if isinstance(node,MatrixExpr)!=isinstance(result,MatrixExpr) or isinstance(node,MatrixExpr) and node.shape!=result.shape:
            raise InputError("Rewrite would change matrix shape.")
        if result==node:return None
        hits+=1
        return result
    if not wilds and condition is None and not top_only:
        # Exact substitution also handles factors of larger canonical products.
        result=expr.subs(lhs,rhs)
        return result,int(result!=expr),False
    def visit(node):
        result=replacement(node)
        if result is not None:return result
        if top_only or not node.args:return node
        args=tuple(visit(a) for a in node.args)
        return node if args==node.args else node.func(*args)
    result=visit(expr)
    return result,hits,blocked

def derivation(op,payload,ctx,pr,sides,relation):
    def print_sides(values,rel=relation):
        return (" "+rel+" ").join(pr.doprint(s) for s in values)
    if op=="validate_rule":
        compile_rule(payload["rule"],ctx)
        return []
    if op in ("substitute","transform"):
        rules=payload.get("rules",[])
        if not rules:raise InputError("Choose a saved rule.")
        changed=0
        for rule in rules:
            compiled=compile_rule(rule,ctx)
            _,_,rel,_,_=compiled
            if rel!="=":
                if op!="transform" or len(rules)!=1 or relation:raise InputError("An inequality rule can only transform a whole expression, not a subexpression or equation.")
                result,hits,blocked=rewrite(sides[0],compiled,True)
                if blocked:raise InputError("The rule's condition could not be established.")
                if not hits:raise InputError("The inequality rule did not match the whole expression.")
                return [print_sides([sides[0],result],rel)]
            new=[]
            for side in sides:
                result,hits,blocked=rewrite(side,compiled)
                if blocked:raise InputError("The rule's condition could not be established.")
                changed+=hits;new.append(result)
            sides=new
        if not changed:raise InputError("No matching expression found for the selected rules.")
        return [print_sides(sides)]
    if op=="collect":
        target=Parser(payload["collect"],ctx).parse()
        if target.is_number or isinstance(target,MatrixExpr):raise InputError("Collect requires a scalar symbolic term.")
        if any(isinstance(v,MatrixExpr) for v in sides):raise InputError("Collect currently supports scalar expressions.")
        return [print_sides([sp.collect(sp.expand(v),target,exact=True) for v in sides])]
    if op=="system":
        equations=[]
        for raw in payload.get("equations",[]):
            values,rel=parse_relation(raw,ctx)
            if rel!="=" or any(isinstance(v,MatrixExpr) for v in values):raise InputError("Select scalar equations with an equals sign.")
            equations.append(values[0]-values[1])
        targets=[ctx.symbol(name) for name in payload.get("targets",[])]
        if not equations or not targets or any(not isinstance(x,sp.Symbol) for x in targets):raise InputError("Select equations and scalar unknowns.")
        if any(not any(eq.has(x) for eq in equations) for x in targets):raise InputError("Each unknown must appear in the system.")
        solutions=sp.solve(equations,targets,dict=True)
        if not solutions:raise InputError("No explicit algebraic system solution found.")
        if len(solutions)!=1:raise InputError("Multiple solution branches found; solve individual equations to inspect branches.")
        sol=solutions[0]
        if not all(x in sol for x in targets):raise InputError("Underdetermined system; not all selected unknowns can be isolated.")
        return [pr.doprint(sp.Eq(x,sol[x],evaluate=False)) for x in targets]
    raise InputError("Unknown derivation operation.")

def expand_assignments(expr,assignments,ctx,hold=None):
    """Expand only live, named := definitions; ordinary equations remain rules."""
    candidates={}
    for entry in assignments:
        key=ctx.by_name.get(entry["target"])
        if key is not None and key!=hold and not (isinstance(hold,(set,list,tuple)) and key in hold):
            candidates.setdefault(key,[]).append(entry["latex"])
    resolved={}
    visiting=set()
    def resolve(key):
        if key in resolved:return resolved[key]
        if key in visiting:raise InputError("Circular assignment; cannot differentiate its dependencies.")
        visiting.add(key)
        values=[Parser(raw,ctx).parse() for raw in candidates[key]]
        if any(value!=values[0] for value in values[1:]):
            raise InputError("Multiple assignments for a variable; keep one definition before differentiating.")
        value=values[0]
        if isinstance(key,MatrixExpr)!=isinstance(value,MatrixExpr) or isinstance(key,MatrixExpr) and key.shape!=value.shape:
            raise InputError("Assignment dimensions have changed. Define the assignment again.")
        value=rewrite_value(value)
        visiting.remove(key)
        resolved[key]=value
        return value
    def rewrite_value(value):
        used=[key for key in candidates if value.has(key)]
        if used and value.has(sp.Integral,sp.Sum,sp.Derivative,FormalDifferential,MatrixDifferential):
            raise InputError("Substitute assignments outside bound expressions and existing differentials first.")
        return value.xreplace({key:resolve(key) for key in used})
    return ctx.refine(rewrite_value(expr))

def zero_like(value):
    return ZeroMatrix(*value.shape) if isinstance(value,MatrixExpr) else sp.S.Zero

def is_zero(value):
    return value==0 or isinstance(value,ZeroMatrix)

def first_variation(expr,target=None):
    """First-order classical variation, preserving noncommutative products.
    target=None varies all independent symbols. A scalar target uses unit
    variation; a matrix target uses a formal, shaped differential.
    """
    if expr.has(FormalDifferential,MatrixDifferential):
        raise InputError("Select an expression without existing differentials.")
    def d(value):
        if target is not None and not value.has(target):return zero_like(value)
        if isinstance(value,(MatrixSymbol,sp.Symbol)):
            if target is None:return differential(value)
            if value!=target:return zero_like(value)
            return differential(value) if isinstance(value,MatrixExpr) else sp.S.One
        if isinstance(value,(Identity,ZeroMatrix)) or value.is_number:return zero_like(value)
        if isinstance(value,(MatAdd,sp.Add)):
            return sum_variations(value,[d(a) for a in value.args])
        if isinstance(value,(MatMul,sp.Mul,KroneckerProduct)):
            terms=[]
            for i,arg in enumerate(value.args):
                delta=d(arg)
                if not is_zero(delta):
                    terms.append(value.func(*value.args[:i],delta,*value.args[i+1:]).doit())
            return sum_variations(value,terms)
        if isinstance(value,(Transpose,Adjoint)):
            delta=d(value.arg)
            return zero_like(value) if is_zero(delta) else value.func(delta).doit()
        if isinstance(value,sp.MatPow):
            base,power=value.args
            if not power.is_Integer or abs(power)>50:raise InputError("Matrix differential requires a fixed integer power between -50 and 50.")
            delta=d(base)
            if is_zero(delta) or power==0:return zero_like(value)
            if power<0:
                inv=base.inverse()
                delta=-inv*delta*inv
                base=inv;power=-power
            terms=[base**i*delta*base**(power-1-i) for i in range(int(power))]
            return sum_variations(value,terms)
        if isinstance(value,(Trace,Determinant)):
            base=value.arg;delta=d(base)
            if is_zero(delta):return sp.S.Zero
            if isinstance(value,Trace):return Trace(delta).doit()
            # Jacobi's formula, valid where the matrix is invertible.
            return value*Trace(base.inverse()*delta)
        if isinstance(value,(DiagMatrix,DiagonalMatrix,DiagonalOf)):
            delta=d(value.args[0])
            return zero_like(value) if is_zero(delta) else value.func(delta)
        if isinstance(value,NotebookMatrixCall):
            if target is None:return differential(value)
            raise InputError("Differentiate an explicit matrix function formula, or use Total differential for an opaque matrix function.")
        if isinstance(value,sp.Pow):
            base,power=value.args;db,dp=d(base),d(power)
            return (0 if is_zero(db) else power*base**(power-1)*db)+(0 if is_zero(dp) else value*sp.log(base)*dp)
        if isinstance(value,sp.Function) and all(not isinstance(a,MatrixExpr) for a in value.args):
            if isinstance(value,(MatrixRank,)):raise InputError("Matrix rank is not generally differentiable.")
            terms=[]
            for i,arg in enumerate(value.args):
                delta=d(arg)
                if is_zero(delta):continue
                try:partial=value.fdiff(i+1)
                except (ValueError,NotImplementedError):raise InputError("Unsupported function derivative.")
                if partial.has(sp.Subs):
                    raise InputError("Define the function explicitly before differentiating a composite argument.")
                terms.append(partial*delta)
            return sp.Add(*terms)
        raise InputError("Differential is not implemented for this notation.")
    return d(expr).doit()

def sum_variations(value,terms):
    terms=[t for t in terms if not is_zero(t)]
    if not terms:return zero_like(value)
    return (MatAdd(*terms) if isinstance(value,MatrixExpr) else sp.Add(*terms)).doit()

def is_inner_product(value,ctx):
    """Recognize scalar-valued vector contractions without retyping 1x1 matrices."""
    if not isinstance(value,MatrixExpr) or value.shape!=(1,1):return False
    if isinstance(value,MatAdd):
        return all(is_inner_product(term,ctx) for term in value.args)
    if not isinstance(value,MatMul):return False
    _,factors=value.as_coeff_matrices()
    if len(factors)<2:return False
    # Row x ... x column, with a non-unit (possibly symbolic) contracted axis.
    if any(f.cols!=1 for f in factors[:-1]):return True
    # A declared length-one vector is still a vector.
    first,last=factors[0],factors[-1]
    return (isinstance(first,(Transpose,Adjoint))
            and ctx.metadata.get(first.arg,{}).get("kind")=="vector"
            and ctx.metadata.get(last,{}).get("kind")=="vector")

def differentiate(expr,target,pr,ctx):
    # Differentiate scalar objectives in their natural notation (e.g. r^T r).
    # Leave the parser, inferred assignment shapes and genuine 1x1 matrices
    # untouched. Keep Trace unevaluated: distributing it can interfere with
    # SymPy's matrix-gradient algorithm.
    if is_inner_product(expr,ctx):expr=Trace(expr)
    if not isinstance(target,MatrixExpr):
        if isinstance(expr,MatrixExpr):return first_variation(expr,target)
        # Keep the existing scalar CAS behavior, using explicit rules for
        # scalar expressions containing symbolic matrices (trace/determinant).
        if expr.has(MatrixExpr):return first_variation(expr,target)
        return sp.diff(expr,target)
    vector_jacobian=isinstance(expr,MatrixExpr) and expr.cols==1 and expr.rows!=1 and target.cols==1 and target.rows!=1
    if not isinstance(expr,MatrixExpr) or vector_jacobian:
        shape=(expr.rows,target.rows) if vector_jacobian else target.shape
        if not expr.has(target):return ZeroMatrix(*shape)
        try:
            # Scalar gradients use the target's shape. SymPy's vector
            # derivative orders the input axis first; transpose to J_ij.
            result=sp.diff(expr,target)
            if isinstance(expr,MatrixExpr) and isinstance(result,MatrixExpr):result=result.T
            if isinstance(result,MatrixExpr) and result.shape==shape and not result.has(sp.Derivative):
                # Never insert a tensor or notation the notebook cannot read.
                Parser(pr.doprint(result),ctx).parse()
                return result
        except (ValueError,TypeError,NotImplementedError,AttributeError):pass
    # General matrix derivatives are linear maps (not ordinary matrices).
    # Represent their action on d(target) instead of emitting opaque tensors.
    return first_variation(expr,target)

def optimization_problem(payload,ctx):
    if top_split(payload["latex"],{r"\in","∈"}):
        raise InputError("Select the original objective for Optimize, not its membership or optimality condition.")
    targets=[ctx.symbol(name) for name in payload.get("targets",[])]
    if not targets or len(set(targets))!=len(targets) or any(not isinstance(x,(sp.Symbol,MatrixSymbol)) for x in targets):
        raise InputError("Choose one or more optimization variables.")
    for x in targets:
        meta=ctx.metadata.get(x,{})
        if meta.get("domain") in ("N","Z","C") or isinstance(x,sp.Symbol) and (x.is_integer is True or x.is_real is False or meta.get("assumptions",{}).get("complex") and x.is_real is not True) or ctx.is_function(x):
            raise InputError("Optimize currently requires continuous real variables, not integer, complex or function variables.")
    def scalar(value):
        if is_inner_product(value,ctx):return Trace(value)
        if isinstance(value,MatrixExpr):raise InputError("The objective and constraints must be scalar expressions.")
        return value
    def expand(v):return scalar(expand_assignments(v,payload.get("assignments",[]),ctx,hold=targets))
    sides,rel=parse_relation(payload["latex"],ctx)
    if rel:raise InputError("Select an objective expression, not an equation.")
    f=expand(sides[0])
    if not any(f.has(x) for x in targets):raise InputError("The objective does not depend on the selected variables.")
    constraints=[]
    for x in targets:
        flags=ctx.metadata.get(x,{}).get("assumptions",{}) or {}
        if any(flags.get(k) for k in ("positive","negative","nonzero")):
            raise InputError("Strict sign or nonzero restrictions are not supported as optimization domains. Use a real variable and explicit non-strict constraints.")
        if flags.get("nonnegative") or flags.get("nonpositive"):
            if not isinstance(x,sp.Symbol):raise InputError("Use explicit scalar constraints for optimization.")
            constraints.append((-x if flags.get("nonnegative") else x,False))
    for raw in payload.get("constraints",[]):
        sides,rel=parse_relation(raw,ctx)
        if rel not in ("=",r"\le",r"\leq",r"\ge",r"\geq"):
            raise InputError("Constraints must be equalities or non-strict inequalities (≤ or ≥).")
        lhs,rhs=map(expand,sides)
        g=(rhs-lhs) if rel in (r"\ge",r"\geq") else (lhs-rhs)
        constraints.append((g,rel=="="))
    return f,targets,constraints

def optimization_gradient(f,x,pr,ctx):
    grad=ctx.refine(differentiate(f,x,pr,ctx))
    if grad.has(FormalDifferential,MatrixDifferential,sp.Derivative,sp.Subs) or isinstance(x,MatrixExpr) and (not isinstance(grad,MatrixExpr) or grad.shape!=x.shape):
        raise InputError("An explicit gradient is not available for this objective.")
    return matrix_factor(sp.expand(grad)) if isinstance(grad,MatrixExpr) else grad

def optimization_split(f,targets):
    nonsmooth=(sp.Abs,NotebookNorm,sp.Min,sp.Max,sp.sign,sp.Piecewise,MatrixSoftThreshold)
    smooth=[];rough=[]
    for term in sp.Add.make_args(f):
        (rough if any(a.has(x) for x in targets for a in term.atoms(*nonsmooth)) else smooth).append(term)
    return sp.Add(*smooth),sp.Add(*rough)

def target_label(targets,pr):
    return pr.doprint(targets[0]) if len(targets)==1 else r"\left("+", ".join(map(pr.doprint,targets))+r"\right)"

def condition_lines(f,targets,constraints,maximize,ctx,pr):
    objective=-f if maximize else f
    g,h=optimization_split(objective,targets)
    label=target_label(targets,pr)
    def gradient_lines(v):
        grad=[optimization_gradient(v,x,pr,ctx) for x in targets]
        return grad[0] if len(grad)==1 else sp.ImmutableMatrix(grad)
    def stationarity(v,rough,cone=False):
        grad=gradient_lines(v)
        z=pr.doprint(zero_like(targets[0])) if len(targets)==1 else r"\mathbf{0}"
        parts=[] if is_zero(grad) else [pr.doprint(grad)]
        if rough!=0:
            # Positive scaling is legitimate; keep other expressions inside the formal subdifferential.
            weight,body=rough.as_independent(*targets,as_Add=False)
            if weight.is_nonnegative is not True:weight,body=sp.S.One,rough
            parts.append(("" if weight==1 else pr.doprint(weight)+r"\cdot ")+r"\svsubgradop_{"+label+r"}\left("+pr.doprint(body)+r"\right)")
        if cone:parts.append(r"N_{\mathcal{C}}\left("+label+r"\right)")
        return z+(r"\in " if rough!=0 or cone else "=")+("+".join(parts) if parts else z)
    if not constraints:
        if h==0:return [pr.doprint(zero_like(x))+"="+pr.doprint(optimization_gradient(g,x,pr,ctx)) for x in targets]
        ctx.analysis_notes.append("Formal subgradient condition; check convexity and sum rule.")
        return [stationarity(g,h)]
    condition_text=[pr.doprint(v)+("=" if eq else r"\le ")+"0" for v,eq in constraints]
    lines=[r"\mathcal{C}=\left\{"+label+r"\;\middle|\;"+", ".join(condition_text)+r"\right\}",stationarity(g,h,True)]
    ctx.analysis_notes.append("Normal cone: convex feasible set and sum rule required.")
    if any(optimization_split(v,targets)[1]!=0 for v,_ in constraints):
        ctx.analysis_notes.append("Explicit smooth-constraint KKT conditions unavailable.")
        return lines
    used={str(x) for v in [objective,*[v for v,_ in constraints]] for x in v.free_symbols}
    lag=g;rows=[]
    for i,(v,equality) in enumerate(constraints,1):
        while "mu_"+str(i) in used:i+=1
        name="mu_"+str(i);used.add(name);mu=sp.Symbol(name,real=True)
        lag+=mu*v;rows.append((mu,v,equality))
    ctx.analysis_notes.append("KKT: constraint qualification required.")
    lines.append(stationarity(lag,h))
    for mu,v,equality in rows:
        lines.append(pr.doprint(v)+("=" if equality else r"\le ")+"0")
        if not equality:lines.extend([pr.doprint(mu)+r"\ge 0",pr.doprint(mu*v)+"=0"])
    return lines

def real_targets(value,targets):
    return value.xreplace({x:sp.Dummy(real=True) for x in targets if isinstance(x,sp.Symbol)})

def real_sign(value,targets,prop):
    try:return getattr(sp.simplify(real_targets(value,targets)),prop) is True
    except (ValueError,TypeError,NotImplementedError):return False

def globally_smooth(f,targets):
    # Polynomial/matrix-polynomial expressions and globally smooth elementary
    # compositions. Reject potential decision-dependent singularities.
    def dependent(v):return any(v.has(x) for x in targets)
    for v in sp.preorder_traversal(f):
        if not dependent(v):continue
        if isinstance(v,(sp.Pow,sp.MatPow)):
            base,power=v.args
            if dependent(power) or dependent(base) and not (power.is_Integer and power.is_nonnegative):return False
        elif isinstance(v,sp.Function) and not isinstance(v,(sp.sin,sp.cos,sp.exp,sp.sinh,sp.cosh,sp.tanh,sp.atan,Trace)):
            return False
    return True

def convex_rough(h,targets):
    if h==0:return True
    for term in sp.Add.make_args(h):
        c,body=term.as_independent(*targets,as_Add=False)
        if c.is_nonnegative is not True:return False
        if isinstance(body,(sp.Abs,NotebookNorm)):
            arg=body.args[0]
            if arg in targets:continue
            if all(isinstance(x,sp.Symbol) for x in targets) and not isinstance(arg,MatrixExpr):
                try:
                    if sp.Poly(arg,*targets).total_degree()<=1:continue
                except sp.PolynomialError:pass
        return False
    return True

def psd_certificate(H,targets,strict=False):
    if not isinstance(H,(MatrixExpr,sp.MatrixBase)):
        return real_sign(H,targets,"is_positive" if strict else "is_nonnegative")
    if isinstance(H,sp.MatrixBase):
        try:return (H.is_positive_definite if strict else H.is_positive_semidefinite) is True
        except (ValueError,TypeError,NotImplementedError):return False
    if isinstance(H,Identity):return True
    if isinstance(H,ZeroMatrix):return not strict
    if isinstance(H,MatAdd):
        return all(psd_certificate(a,targets) for a in H.args) and (not strict or any(psd_certificate(a,targets,True) for a in H.args))
    if isinstance(H,MatMul):
        c,factors=H.as_coeff_matrices()
        if not real_sign(c,targets,"is_positive" if strict else "is_nonnegative"):return False
        if len(factors)==1:return psd_certificate(factors[0],targets,strict)
        if not strict and len(factors)==2 and (factors[0]==factors[1].T or factors[1]==factors[0].T):return True
    return False

def eigen_label(H,which,pr):
    return r"\lambda_{\mathrm{"+which+r"}}\left("+pr.doprint(H)+r"\right)"

def scalar_hessian_range(H,x):
    # Only use a certified exact range on the full real line; never sample.
    r=sp.Dummy(real=True)
    v=sp.simplify(H.xreplace({x:r}))
    if v.free_symbols-{r}:return None
    try:
        from sympy.calculus.util import function_range
        result=function_range(v,r,sp.S.Reals)
        if isinstance(result,(sp.Interval,sp.FiniteSet)) and result.is_empty is False:
            return result.inf,result.sup
    except (ValueError,TypeError,NotImplementedError,AttributeError):pass
    return None

def analytical_properties(f,targets,mode,ctx,pr):
    g,h=optimization_split(f,targets)
    label=target_label(targets,pr)
    H=calculus_order(g,targets,2,ctx,pr)
    H=ctx.refine(H)
    lines=[]
    if h!=0:
        ctx.analysis_notes.append("g: smooth part; h: nonsmooth part.")
        lines.extend([r"g="+pr.doprint(g),r"h="+pr.doprint(h)])
    lines.append(r"\svhessop_{"+label+r"}\left("+pr.doprint(g)+r"\right)="+pr.doprint(H))
    scalar=not isinstance(H,(MatrixExpr,sp.MatrixBase))
    constant=not any(H.has(x) for x in targets)
    global_domain=globally_smooth(g,targets)
    # A declared half-line is a different domain; global estimates remain
    # valid when proved on the real line but do not claim exact constants there.
    restricted=any((ctx.metadata.get(x,{}).get("assumptions",{}) or {}).get(flag) for x in targets for flag in ("nonnegative","nonpositive"))
    bounds=None
    if is_zero(H):bounds=(sp.S.Zero,sp.S.Zero)
    elif isinstance(H,Identity):bounds=(sp.S.One,sp.S.One)
    elif scalar and constant:bounds=(H,H)
    elif scalar and len(targets)==1 and isinstance(targets[0],sp.Symbol) and global_domain and not restricted:
        bounds=scalar_hessian_range(H,targets[0])
    elif isinstance(H,sp.MatrixBase) and constant and H.rows<=4 and not H.free_symbols:
        try:
            vals=list(H.eigenvals())
            if vals and all(v.is_real is True for v in vals):bounds=(sp.Min(*vals),sp.Max(*vals))
        except (ValueError,TypeError,NotImplementedError):pass
    if mode=="opt_curvature":
        if not global_domain:
            ctx.analysis_notes.append("Global curvature not established: check the objective domain.")
            return lines
        psd=psd_certificate(H,targets) or bounds is not None and real_sign(bounds[0],targets,"is_nonnegative")
        pd=(constant and psd_certificate(H,targets,True)) or bounds is not None and real_sign(bounds[0],targets,"is_positive")
        rough_convex=convex_rough(h,targets)
        if psd:
            lines.append(pr.doprint(H)+(r"\ge 0" if scalar else r"\succeq 0"))
            ctx.analysis_notes.append("Objective convex." if rough_convex else "Smooth part convex; nonsmooth part not certified.")
        elif bounds is not None and real_sign(bounds[0],targets,"is_negative") and h==0 and not restricted:
            ctx.analysis_notes.append("Objective not convex on the full real domain.")
        else:ctx.analysis_notes.append("Convexity not established.")
        if bounds is not None:
            lo=bounds[0]
            if lo!=sp.S.NegativeInfinity:
                lines.append((pr.doprint(H)+r"\ge "+pr.doprint(lo)) if scalar and lo!=H else r"\underline{\lambda}="+pr.doprint(lo))
            if pd and rough_convex:lines.append(r"\mu="+pr.doprint(lo));ctx.analysis_notes.append("Strong convexity certified (lower bound).")
            elif lo==0 and h==0 and not restricted:ctx.analysis_notes.append("No positive global strong-convexity constant.")
            else:ctx.analysis_notes.append("Strong convexity not established.")
        elif constant and not scalar:
            lines.append(r"\underline{\lambda}="+eigen_label(H,"min",pr))
            if pd and rough_convex:ctx.analysis_notes.append("Strong convexity certified; modulus is at least this eigenvalue.")
            elif rough_convex:ctx.analysis_notes.append("Strong convexity follows if this eigenvalue is positive.")
            else:ctx.analysis_notes.append("Strong convexity of the objective not established.")
        else:ctx.analysis_notes.append("Strong convexity not established.")
        return lines
    if mode!="opt_smoothness":raise InputError("Unknown analytical property.")
    if h!=0:ctx.analysis_notes.append("Lipschitz constant below is for the smooth part only.")
    if not global_domain:
        ctx.analysis_notes.append("No global smoothness bound established: check the domain.")
        return lines
    if bounds is not None:
        lower,upper=bounds
        if lower==-sp.oo or upper==sp.oo:
            ctx.analysis_notes.append("No finite global gradient Lipschitz constant.")
            return lines
        L=sp.Max(sp.Abs(lower),sp.Abs(upper))
        lines.append("L="+pr.doprint(L))
        ctx.analysis_notes.append("Global gradient Lipschitz constant." if not restricted else "Valid gradient Lipschitz bound on the declared domain.")
        return lines
    if constant and not scalar:
        # For a real symmetric constant Hessian, the operator norm is the
        # maximum absolute extreme eigenvalue; PSD simplifies to lambda_max.
        largest=eigen_label(H,"max",pr)
        val=largest if psd_certificate(H,targets) else r"\max\left(\left|"+eigen_label(H,"min",pr)+r"\right|,\left|"+largest+r"\right|\right)"
        ctx.analysis_notes.append("Exact spectral expression; evaluate or bound the eigenvalue.")
        return lines+["L="+val]
    ctx.analysis_notes.append("No certified finite global gradient Lipschitz bound found.")
    return lines

def optimization_lines(payload,ctx,pr):
    f,targets,constraints=optimization_problem(payload,ctx)
    mode=payload["op"]; maximize=payload.get("direction")=="max"
    if mode=="opt_conditions":return condition_lines(f,targets,constraints,maximize,ctx,pr)
    if mode in ("opt_curvature","opt_smoothness"):return analytical_properties(f,targets,mode,ctx,pr)
    if mode=="opt_prepare":
        symbols=set().union(f.free_symbols,*(g.free_symbols for g,_ in constraints))
        def info(x):
            shape=list(map(int,x.shape)) if isinstance(x,MatrixSymbol) and all(d.is_Integer for d in x.shape) else None
            if isinstance(x,MatrixSymbol) and (shape is None or math.prod(shape)>100):
                raise InputError("Numerical optimization needs concrete matrix dimensions, at most 100 entries per symbol.")
            return {"name":x.name,"latex":pr.doprint(x),"shape":shape}
        params=sorted(symbols-set(targets),key=str)
        return [json.dumps({"targets":[info(x) for x in targets],"parameters":[info(x) for x in params]})]
    if mode=="opt_numeric":return numerical_optimize(f,targets,constraints,payload,ctx,pr)
    if mode=="opt_stationary" and constraints:raise InputError("Use KKT for constrained problems.")
    nonsmooth=(sp.Abs,NotebookNorm,sp.Min,sp.Max,sp.sign,sp.Piecewise)
    def nonsmooth_in(v,x):return any(a.has(x) for a in v.atoms(*nonsmooth))
    def zero(x):return pr.doprint(zero_like(x))
    if mode=="opt_subgradient":
        if maximize:raise InputError("Subgradient stationarity is for minimization. Negate a concave objective first.")
        if constraints:raise InputError("Use KKT for smooth constrained objectives; nonsmooth constrained calculus is not implemented.")
        lines=[]
        for x in targets:
            smooth=[];rough=[]
            for term in sp.Add.make_args(f):
                (rough if nonsmooth_in(term,x) else smooth).append(term)
            grad=optimization_gradient(sp.Add(*smooth),x,pr,ctx)
            parts=[] if is_zero(grad) else [pr.doprint(grad)]
            for term in rough:
                coefficient,rest=term.as_independent(x,as_Add=False)
                # Positive scaling of a subdifferential is valid; otherwise
                # leave the entire nonsmooth term inside the formal operator.
                if coefficient.is_nonnegative is not True:coefficient,rest=sp.S.One,term
                sub=r"\svsubgradop_{"+pr.doprint(x)+r"}\left("+pr.doprint(rest)+r"\right)"
                parts.append(("" if coefficient==1 else pr.doprint(coefficient)+r"\cdot ")+sub)
            # Multiple nonsmooth terms can require a sum-rule qualification.
            # Keep their sum as a single formal subdifferential, without assuming convexity.
            if len(rough)>1:
                parts=([] if is_zero(grad) else [pr.doprint(grad)])+[r"\svsubgradop_{"+pr.doprint(x)+r"}\left("+pr.doprint(sp.Add(*rough))+r"\right)"]
            lines.append(zero(x)+(r"\in " if rough else "=")+("+".join(parts) if parts else zero(x)))
        return lines
    if mode not in ("opt_stationary","opt_kkt"):raise InputError("Unknown optimization mode.")
    if any(nonsmooth_in(v,x) for v in [f,*[g for g,_ in constraints]] for x in targets):
        raise InputError("Nonsmooth objective or constraint. Use Subgradient (unconstrained) or Numerical.")
    lag=-f if maximize else f
    multiplier_rows=[]
    if mode=="opt_kkt":
        if not constraints:raise InputError("Select at least one constraint line for KKT.")
        used=set(f.free_symbols).union(*(g.free_symbols for g,_ in constraints))
        names={str(x) for x in used}|{str(x) for x in ctx.by_name}
        for i,(g,equality) in enumerate(constraints,1):
            while "mu_"+str(i) in names:i+=1
            name="mu_"+str(i);names.add(name);mu=sp.Symbol(name,real=True)
            lag+=mu*g
            multiplier_rows.append((mu,g,equality))
    lines=[zero(x)+"="+pr.doprint(optimization_gradient(lag,x,pr,ctx)) for x in targets]
    for mu,g,equality in multiplier_rows:
        lines.append(pr.doprint(g)+("=" if equality else r"\le ")+"0")
        if not equality:lines.extend([pr.doprint(mu)+r"\ge 0",pr.doprint(mu*g)+"=0"])
    return lines

def numerical_optimize(f,targets,constraints,payload,ctx,pr):
    import numpy as np
    from scipy.optimize import minimize
    symbols=set().union(f.free_symbols,*(g.free_symbols for g,_ in constraints))
    parameters=sorted(symbols-set(targets),key=str)
    values=payload.get("values",{})
    substitutions={};unknowns=[];initial=[];ranges=[]
    def numbers(x,count,default=None):
        entries=values.get(x.name,default)
        if not isinstance(entries,list) or len(entries)!=count:raise InputError("Supply "+str(count)+" numeric value(s) for "+x.name+".")
        try:result=[float(v) for v in entries]
        except (ValueError,TypeError):raise InputError("Use finite numerical entries.")
        if not all(math.isfinite(v) for v in result):raise InputError("Use finite numerical entries.")
        return result
    for x in [*targets,*parameters]:
        shape=None
        if isinstance(x,MatrixSymbol):
            if not all(d.is_Integer for d in x.shape):raise InputError("Declare numerical matrix sizes first.")
            shape=tuple(map(int,x.shape))
        count=math.prod(shape) if shape else 1
        if count>100:raise InputError("Use at most 100 entries per numerical symbol.")
        if x in targets:
            start=len(unknowns);arr=[sp.Dummy(real=True) for _ in range(count)];unknowns+=arr
            initial+=numbers(x,count,[0]*count);ranges.append((x,start,start+count,shape))
        else:
            supplied=numbers(x,count)
            flags=ctx.metadata.get(x,{}).get("assumptions",{}) or {}
            for v in supplied:
                if ((flags.get("positive") and v<=0) or (flags.get("negative") and v>=0)
                    or (flags.get("nonnegative") and v<0) or (flags.get("nonpositive") and v>0)
                    or (flags.get("nonzero") and v==0) or (flags.get("integer") and not v.is_integer())):
                    raise InputError("Numerical parameter values must respect declared assumptions.")
            arr=list(map(sp.Float,supplied))
        substitutions[x]=sp.ImmutableMatrix(*shape,arr) if shape else arr[0]
    if len(unknowns)>100:raise InputError("Use at most 100 numerical unknowns.")
    def explicit(v):
        v=v.xreplace(substitutions).doit()
        if isinstance(v,sp.MatrixBase) and v.shape==(1,1):v=v[0,0]
        if v.free_symbols-set(unknowns):raise InputError("Provide values for every parameter.")
        return v
    f=explicit(f)
    if payload.get("direction")=="max":f=-f
    conditions=[(explicit(g),eq) for g,eq in constraints]
    # Epigraph reformulation for positive weighted absolute-value terms,
    # including vector L1 penalties. SLSQP then solves a smooth constrained problem.
    f=sp.expand(f)
    for term in sp.Add.make_args(f):
        coefficient,rest=term.as_coeff_Mul()
        if coefficient.is_positive and isinstance(rest,sp.Abs):
            a=rest.args[0];aux=sp.Dummy(real=True)
            fn=sp.lambdify(unknowns,a,"numpy")
            initial.append(abs(float(fn(*initial)))+0.001)
            unknowns.append(aux);f=f-term+coefficient*aux
            conditions.extend([(a-aux,False),(-a-aux,False)])
    def fun(v):
        fn=sp.lambdify(unknowns,v,"numpy")
        def evaluate(z):
            with np.errstate(all="ignore"):result=float(fn(*z))
            return result
        return evaluate
    objective=fun(f)
    scipy_constraints=[{"type":"eq" if eq else "ineq","fun":fun(g) if eq else (lambda z,fn=fun(g):-fn(z))} for g,eq in conditions]
    result=minimize(objective,np.array(initial,dtype=float),method="SLSQP" if conditions else "Powell",constraints=scipy_constraints,options={"maxiter":1000,"ftol":1e-10} if conditions else {"maxiter":1000,"ftol":1e-10,"xtol":1e-9})
    if not result.success or not np.all(np.isfinite(result.x)) or not math.isfinite(result.fun):
        raise InputError("Numerical optimization did not converge: "+str(result.message))
    if any(abs(fun(g)(result.x))>1e-6 if eq else fun(g)(result.x)>1e-6 for g,eq in conditions):raise InputError("Numerical result did not satisfy the constraints.")
    def decimal(v):return format(float(v),".9g") if abs(v)>=1e-10 else "0"
    def fmt(v):
        s=decimal(v)
        if "e" in s:
            a,b=s.split("e");return a+r"\cdot 10^{"+str(int(b))+"}"
        return s
    lines=[]
    for x,start,end,shape in ranges:
        vals=[fmt(v) for v in result.x[start:end]]
        rhs=(r"\begin{bmatrix}"+r"\\".join("&".join(vals[j:j+shape[1]]) for j in range(0,len(vals),shape[1]))+r"\end{bmatrix}") if shape else vals[0]
        lines.append(pr.doprint(x)+r"\approx "+rhs)
    return lines

def scalar_objective(f,ctx):
    if is_inner_product(f,ctx):return Trace(f)
    if isinstance(f,(MatrixExpr,sp.MatrixBase)):raise InputError("Gradient, Hessian and proximal operators require a scalar objective.")
    return f

def calculus_order(f,targets,order,ctx,pr):
    f=scalar_objective(f,ctx)
    if not targets or len(set(targets))!=len(targets) or any(not isinstance(x,(sp.Symbol,MatrixSymbol)) for x in targets):
        raise InputError("Choose distinct differentiation variables.")
    if any(a.has(x) for x in targets for a in f.atoms(sp.Abs,NotebookNorm,sp.Min,sp.Max,sp.sign,sp.Piecewise,MatrixSoftThreshold)):
        raise InputError("A classical gradient or Hessian is not available at nonsmooth points. Use Optimize > Subgradient.")
    if len(targets)==1:
        x=targets[0];g=optimization_gradient(f,x,pr,ctx)
        if order==1:return g
        if isinstance(x,MatrixExpr) and x.cols!=1:raise InputError("Matrix Hessians are higher-order tensors; choose a column vector or scalar.")
        # Differentiate the vector gradient to obtain its Jacobian, even for
        # a length-one column vector, where SymPy may require explicit entries.
        if isinstance(x,MatrixExpr):
            if is_zero(g):return ZeroMatrix(x.rows,x.rows)
            if x.rows==1:
                result=sp.diff(g[0,0],x[0,0])
                return sp.ImmutableMatrix([[result]])
            result=differentiate(g,x,pr,ctx)
            if not isinstance(result,MatrixExpr) or result.shape!=(x.rows,x.rows) or result.has(MatrixDifferential,sp.Derivative):
                raise InputError("An explicit symbolic Hessian is not available for this objective.")
            return matrix_factor(sp.expand(result))
        return optimization_gradient(g,x,pr,ctx)
    if any(isinstance(x,MatrixExpr) for x in targets):raise InputError("Choose either a single vector or several scalar variables.")
    gradient=[optimization_gradient(f,x,pr,ctx) for x in targets]
    if order==1:return sp.ImmutableMatrix(gradient)
    return sp.ImmutableMatrix([[optimization_gradient(g,x,pr,ctx) for x in targets] for g in gradient])

def affine_parts(value,x):
    if isinstance(x,MatrixExpr):
        base=value.xreplace({x:ZeroMatrix(*x.shape)}).doit()
        rest=matrix_factor(sp.expand(value-base))
        if rest==x:return sp.S.One,base
        if is_zero(rest):return sp.S.Zero,base
        if isinstance(rest,MatMul):
            a,factors=rest.as_coeff_matrices()
            if factors==[x] and not a.has(x):return a,base
        raise InputError("The vector coefficient is not a scalar multiple of the identity.")
    base=sp.simplify(value.subs(x,0));a=sp.simplify(sp.diff(value,x))
    if a.has(x) or sp.simplify(value-a*x-base)!=0:raise InputError("This requires an affine expression in the selected variable.")
    return a,base

def l1_term(f,x):
    # Return the nonnegative weight for exactly c |x| or c ||x||_1,
    # optionally plus a term independent of x.
    dependent=f.as_independent(x,as_Add=True)[1]
    weight,part=dependent.as_independent(x,as_Add=False)
    direct=NotebookNorm(x,sp.S.One) if isinstance(x,MatrixExpr) else sp.Abs(x)
    return weight if part==direct and weight.is_nonnegative is True else None

def proximal(f,x,z,ctx,pr):
    f=scalar_objective(f,ctx)
    if isinstance(x,MatrixExpr)!=isinstance(z,(MatrixExpr,sp.MatrixBase)) or isinstance(x,MatrixExpr) and x.shape!=z.shape:
        raise InputError("The proximal input and decision variable must have the same shape.")
    if isinstance(x,sp.Symbol) and (x.is_integer is True or x.is_real is False or any(ctx.metadata.get(x,{}).get("assumptions",{}).get(a) for a in ("positive","negative","nonnegative","nonpositive","nonzero","complex"))):
        raise InputError("Use an unrestricted real variable for the proximal objective.")
    if not f.has(x):return z
    weight=l1_term(f,x)
    if weight is not None:return soft_threshold(z,weight)
    if any(a.has(x) for a in f.atoms(sp.Abs,NotebookNorm,sp.Min,sp.Max,sp.sign,sp.Piecewise)):
        raise InputError("This proximal operator is not implemented. Supported: nonnegative L1 penalties and convex quadratic objectives with scalar curvature.")
    try:a,b=affine_parts(optimization_gradient(f,x,pr,ctx),x)
    except InputError:raise InputError("This proximal operator is not implemented. Use an L1 penalty or a convex quadratic with scalar curvature.")
    if a.is_nonnegative is not True:raise InputError("The quadratic curvature must be provably nonnegative.")
    return (z-b)/(1+a)

def top_split(raw,commands):
    depth=0;hits=[]
    for m in TOKEN.finditer(raw):
        t=m[0]
        if t in ("{","(","["):depth+=1
        elif t in ("}",")","]"):depth-=1
        elif not depth and t in commands:hits.append(m)
    if len(hits)!=1:return None
    m=hits[0];return raw[:m.start()],raw[m.end():]

def split_list(raw):
    depth=0;start=0;parts=[]
    for m in TOKEN.finditer(raw):
        t=m[0]
        if t in ("{","(","["):depth+=1
        elif t in ("}",")","]"):depth-=1
        elif t=="," and not depth:parts.append(raw[start:m.start()]);start=m.end()
    return parts+[raw[start:]]

def unrestricted_real(x,ctx):
    if not isinstance(x,sp.Symbol):return
    flags=ctx.metadata.get(x,{}).get("assumptions",{}) or {}
    if x.is_integer is True or x.is_real is False or any(flags.get(a) for a in ("positive","negative","nonnegative","nonpositive","nonzero","complex")):
        raise InputError("Use an unrestricted real decision variable and express domain restrictions explicitly.")

def proximal_definition(raw,ctx,pr):
    p=Parser(raw,ctx);p.expect(r"\svproxop");p.expect("_");x=p.arg()
    p.expect("(");f=scalar_objective(p.expr(),ctx);p.expect(",");z=p.expr();p.expect(")")
    if p.peek() is not None or not isinstance(x,(sp.Symbol,MatrixSymbol)):raise InputError("Select one complete proximal expression.")
    unrestricted_real(x,ctx)
    if z.has(x):raise InputError("For an explicit argmin expansion, use a distinct input symbol to avoid capturing the bound variable.")
    if isinstance(x,MatrixExpr)!=isinstance(z,MatrixExpr) or isinstance(x,MatrixExpr) and x.shape!=z.shape:raise InputError("The proximal input and decision variable must have the same shape.")
    if isinstance(x,MatrixExpr):
        delta=x-z
        penalty=Trace(delta.T*delta)/2
    else:penalty=(x-z)**2/2
    return [r"\svargminop_{"+pr.doprint(x)+r"}\left("+pr.doprint(f+penalty)+r"\right)"]

def inclusion_lines(payload,ctx,pr,parts):
    op=payload["op"];left,right=parts
    transforms={"simplify":sp.simplify,"expand":sp.expand,"factor":lambda v:matrix_factor(v) if isinstance(v,MatrixExpr) else sp.factor(v),"evaluate":lambda v:v.doit()}
    lhs=Parser(left,ctx).parse()
    # Closed intervals and explicit finite sets (scalar elements only).
    clean=re.sub(r"\\(?:left|right)\b","",right).strip()
    if clean.startswith("[") and clean.endswith("]") or clean.startswith(r"\{") and clean.endswith(r"\}"):
        interval=clean.startswith("[");items=split_list(clean[1:-1] if interval else clean[2:-2])
        vals=[Parser(v,ctx).parse() for v in items]
        if any(isinstance(v,MatrixExpr) for v in [lhs,*vals]) or interval and len(vals)!=2:
            raise InputError("Use a scalar closed interval or finite set.")
        if op=="solve":
            x=ctx.symbol(payload.get("target"))
            if not isinstance(x,sp.Symbol) or any(v.has(x) for v in vals):raise InputError("Choose a scalar variable not used in the set bounds.")
            unrestricted_real(x,ctx)
            a,b=affine_parts(lhs,x)
            if (interval and a.is_positive is not True and a.is_negative is not True) or (not interval and a.is_nonzero is not True):raise InputError("The affine coefficient must have a known nonzero sign.")
            vals=[sp.simplify((v-b)/a) for v in vals]
            if interval and a.is_negative:vals.reverse()
            lhs=x
        elif op in transforms:
            lhs=ctx.refine(transforms[op](lhs));vals=[ctx.refine(transforms[op](v)) for v in vals]
        else:raise InputError("Use Solve or Simplify for supported set inclusions.")
        return [pr.doprint(lhs)+r"\in "+(r"\left["+ ", ".join(map(pr.doprint,vals))+r"\right]" if interval else r"\left\{"+", ".join(map(pr.doprint,vals))+r"\right\}")]
    if op!="solve" and op not in transforms:raise InputError("Use Solve or Simplify for subgradient inclusions.")
    if TOKEN.findall(right).count(r"\svsubgradop")!=1:
        raise InputError("Only one formal subgradient term or an explicit set is supported in this membership condition.")
    ctx.allow_subgradient=True
    rhs=Parser(right,ctx).parse()
    atoms=rhs.atoms(ScalarSubgradient,MatrixSubgradient)
    if len(atoms)!=1:raise InputError("Supported inclusion: an affine expression plus one scaled L1 subgradient.")
    sub=next(iter(atoms));x,f=sub.args
    if isinstance(x,MatrixExpr):
        terms=MatAdd.make_args(rhs) if isinstance(rhs,MatAdd) else (rhs,)
        weighted=[term for term in terms if term.has(sub)]
        if len(weighted)!=1:raise InputError("Use one scaled L1 subgradient term.")
        term=weighted[0]
        if term==sub:c=sp.S.One
        elif isinstance(term,MatMul):
            c,factors=term.as_coeff_matrices()
            if factors!=[sub]:raise InputError("Only scalar scaling of the subgradient is supported.")
        else:raise InputError("Only scalar scaling of the subgradient is supported.")
        smooth=MatAdd(*[term for term in terms if not term.has(sub)]).doit() if len(terms)>1 else ZeroMatrix(*x.shape)
        if lhs==0:lhs=ZeroMatrix(*x.shape)
    else:
        c=sp.expand(rhs).coeff(sub);smooth=sp.expand(rhs-c*sub)
    if smooth.has(sub) or lhs.has(sub):raise InputError("Only a sum of a formula and a scalar-scaled subgradient is supported.")
    if isinstance(x,MatrixExpr):
        if lhs==0:lhs=ZeroMatrix(*x.shape)
        if not isinstance(lhs,MatrixExpr) or lhs.shape!=rhs.shape:raise InputError("Both sides of the inclusion must have matching shapes.")
    elif isinstance(lhs,MatrixExpr):raise InputError("Both sides of the inclusion must have matching shapes.")
    if op in transforms:
        # Simplify ordinary algebra only. Keep the subdifferential formal;
        # do not require convexity or a nonnegative weight just to rewrite it.
        transform=transforms[op]
        value=ctx.refine(transform(smooth))
        scale=ctx.refine(transform(c))
        coefficient=pr.doprint(scale)
        if isinstance(scale,sp.Add):coefficient=r"\left("+coefficient+r"\right)"
        term=pr.doprint(sub) if scale==1 else coefficient+r"\cdot "+pr.doprint(sub)
        return [pr.doprint(ctx.refine(transform(lhs)))+r"\in "+("" if is_zero(value) else pr.doprint(value)+"+")+term]
    if c.is_nonnegative is not True:raise InputError("An explicit L1 solution requires a known nonnegative penalty weight.")
    if c.has(x):raise InputError("The subgradient weight must be independent of the decision variable.")
    weight=l1_term(f,x)
    if weight is None:raise InputError("An explicit solution requires a direct L1 penalty with known nonnegative weight. For LASSO, declare the penalty parameter nonnegative and use the original objective for further analysis.")
    if ctx.symbol(payload.get("target"))!=x:raise InputError("Choose the variable in the subgradient subscript.")
    unrestricted_real(x,ctx)
    try:a,b=affine_parts(smooth-lhs,x)
    except InputError:raise InputError("No supported closed form: general LASSO needs an iterative method. Analyze the original objective with Optimize, or use Numerical.")
    if a.is_positive is not True:raise InputError("A closed form needs positive scalar curvature. Analyze the original objective with Optimize, or use Numerical.")
    result=soft_threshold(-b/a,c*weight/a)
    return [pr.doprint(x)+"="+pr.doprint(result)]

def iteration_problem(payload,ctx,pr):
    lhs=payload.get("lhs","");rhs=payload.get("rhs","")
    ts=[t for t in TOKEN.findall(lhs) if t not in SKIP]
    if len(ts)!=7 or ts[1:3]!=["_","{"] or ts[4:]!=["+","1","}"]:
        raise InputError("Use a first-order recurrence such as x_{k+1}:=F(x_k).")
    base,index=ts[0],ts[3]
    x=Parser(base,ctx).parse();k=Parser(index,ctx).parse()
    if not isinstance(x,(sp.Symbol,MatrixSymbol)) or not isinstance(k,sp.Symbol) or x==k:
        raise InputError("Use a scalar or shaped state and a distinct scalar iteration index.")
    # Replace occurrences of the previous state as whole tokens; do not
    # consume a different subscript or silently accept higher-order recurrences.
    ts=TOKEN.findall(rhs);out=[];i=0
    while i<len(ts):
        if ts[i]==base and i+1<len(ts) and ts[i+1]=="_":
            if ts[i+2:i+5]==["{",index,"}"]:i+=5
            elif ts[i+2:i+3]==[index]:i+=3
            else:raise InputError("Only the immediately previous state x_k is supported.")
            out.append(base)
        else:out.append(ts[i]);i+=1
    # Token joining preserves command boundaries and the original decimal tokens.
    value=Parser(" ".join(out),ctx).parse()
    value=expand_assignments(value,payload.get("assignments",[]),ctx,hold=[x,k])
    if isinstance(x,MatrixExpr)!=isinstance(value,MatrixExpr) or isinstance(x,MatrixExpr) and x.shape!=value.shape:
        raise InputError("The recurrence must preserve the state shape.")
    if payload["op"]=="iteration_validate":return []
    params=sorted(value.free_symbols-{x,k},key=str)
    def info(v):
        shape=None
        if isinstance(v,MatrixSymbol):
            if not all(d.is_Integer for d in v.shape) or math.prod(map(int,v.shape))>100:
                raise InputError("Iteration needs concrete dimensions, at most 100 entries per symbol.")
            shape=list(map(int,v.shape))
        return {"name":v.name,"latex":pr.doprint(v),"shape":shape}
    meta={"targets":[info(x)],"parameters":[info(v) for v in params]}
    if payload["op"]=="iteration_prepare":return [json.dumps(meta)]
    steps=payload.get("steps");start=payload.get("start",0)
    if not isinstance(steps,int) or not 1<=steps<=1000 or not isinstance(start,int) or abs(start)>1000000:
        raise InputError("Choose 1–1000 iterations and a whole starting index.")
    values=payload.get("values",{})
    def validate_flags(v,entries):
        flags=ctx.metadata.get(v,{}).get("assumptions",{}) or {}
        for t in entries:
            if flags.get("positive") and t<=0 or flags.get("negative") and t>=0 or flags.get("nonnegative") and t<0 or flags.get("nonpositive") and t>0 or flags.get("nonzero") and t==0 or flags.get("integer") and not float(t).is_integer():
                raise InputError("Numerical values must respect declared assumptions.")
    def numeric(v):
        shape=info(v)["shape"];count=math.prod(shape) if shape else 1
        entries=values.get(v.name,[])
        if not isinstance(entries,list) or len(entries)!=count:raise InputError("Supply all numerical values.")
        try:entries=[float(t) for t in entries]
        except (ValueError,TypeError):raise InputError("Use finite real numbers.")
        if not all(math.isfinite(t) for t in entries):raise InputError("Use finite real numbers.")
        validate_flags(v,entries)
        return sp.ImmutableMatrix(*shape,list(map(sp.Float,entries))) if shape else sp.Float(entries[0])
    state=numeric(x);fixed={v:numeric(v) for v in params}
    for n in range(start,start+steps):
        validate_flags(k,[n])
        state=value.xreplace({**fixed,x:state,k:sp.Integer(n)}).doit()
        if isinstance(state,MatrixExpr):state=state.as_explicit()
        state=state.evalf(15)
        entries=list(state) if isinstance(state,sp.MatrixBase) else [state]
        if any(v.is_real is not True or v.is_finite is not True for v in entries):
            raise InputError("The recurrence produced a non-finite or non-real value at step "+str(n+1)+".")
        validate_flags(x,[float(v) for v in entries])
    return [pr.doprint(x)+"_{"+str(start+steps)+r"}\approx "+pr.doprint(state.evalf(9))]

def calculate(payload,notes=None):
    op=payload["op"]; raw=payload["latex"]; defs=payload.get("variables",[])
    if len(raw)>12000:raise InputError("Expression is too long.")
    ctx=Context(defs,payload.get("dependent") if op=="ode" else None,payload.get("independent") if op=="ode" else None)
    pr=NotebookPrinter(ctx)
    ctx.assignments=payload.get("assignments",[])
    ctx.analysis_notes=notes if notes is not None else []
    if op=="validate_variables":return []
    if op.startswith("opt_"):return optimization_lines(payload,ctx,pr)
    if op in ("iteration_validate","iteration_prepare","iterate"):return iteration_problem(payload,ctx,pr)
    if op=="prox_definition":return proximal_definition(raw,ctx,pr)
    inclusion=top_split(raw,{r"\in","∈"})
    if inclusion:return inclusion_lines(payload,ctx,pr,inclusion)
    sides,relation=parse_relation(raw,ctx)
    sides=[ctx.refine(side) for side in sides]
    if op=="infer_shape":
        if relation:raise InputError("An assignment needs an expression on the right side.")
        value=sides[0]
        if isinstance(value,MatrixExpr):
            rows,cols=map(str,value.shape)
            # Check that the inferred dimensions can be reconstructed later.
            dimension(rows);dimension(cols)
            shape={"kind":"vector" if cols=="1" and rows!="1" else "matrix","rows":rows,"cols":cols}
        else:shape={"kind":"scalar"}
        return [json.dumps(shape)]
    if op in ("validate_rule","substitute","transform","collect","system"):
        return derivation(op,payload,ctx,pr,sides,relation)
    if relation not in ("","="):raise InputError("Use Transform for inequality rules.")
    if op=="ode":
        if ctx.function is None:raise InputError("Choose dependent and independent variables.")
        y=ctx.function(ctx.independent)
        eq=differential_equation(sides[0]-(sides[1] if len(sides)>1 else 0),ctx)
        if not eq.has(sp.Derivative):raise InputError("Enter a differential equation using a derivative or d notation.")
        sol=sp.dsolve(eq,y)
        return [pr.doprint(explicit_value_equation(s,y,ctx)) for s in (sol if isinstance(sol,list) else [sol])]
    if op in ("solve","diff","integrate","evaluate","total_diff") and any(v.has(FormalDifferential,MatrixDifferential) for v in sides):raise InputError("Use Solve ODE or the formal derivation tools for differential forms.")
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
        if len(sides)==2:equation=explicit_value_equation(equation,ctx=ctx)
        eq=equation.lhs-equation.rhs
        if not eq.has(x):raise InputError("Selected variable is absent after simplification.")
        sol=sp.solve(eq,x)
        if not sol:raise InputError("No explicit solution found.")
        return [pr.doprint(sp.Eq(x,s,evaluate=False)) for s in sol]
    if op in ("gradient","hessian"):
        if relation:raise InputError("Select a scalar objective without an equals sign.")
        targets=[ctx.symbol(name) for name in payload.get("targets",[])]
        f=expand_assignments(sides[0],payload.get("assignments",[]),ctx,hold=targets)
        return [pr.doprint(calculus_order(f,targets,2 if op=="hessian" else 1,ctx,pr))]
    if op=="total_diff":
        values=[expand_assignments(s,payload.get("assignments",[]),ctx) for s in sides]
        result=[pr.doprint(ctx.refine(first_variation(value))) for value in values]
        for item in result:Parser(item,ctx).parse()
        return ["=".join(result)]
    if op in ("diff","integrate"):
        if len(sides)!=1:raise InputError("Select an expression without an equals sign.")
        x=ctx.symbol(payload.get("target"))
        if x is None:raise InputError("Choose a variable.")
        if op=="diff":
            value=expand_assignments(sides[0],payload.get("assignments",[]),ctx,hold=x)
            result=pr.doprint(ctx.refine(differentiate(value,x,pr,ctx)))
            if isinstance(x,MatrixExpr) or value.has(MatrixExpr):Parser(result,ctx).parse()
            return [result]
        if isinstance(x,MatrixExpr) or isinstance(sides[0],MatrixExpr):raise InputError("Matrix integration is not implemented.")
        return [pr.doprint(sp.integrate(sides[0],x))]
    transform={"simplify":lambda x:sp.simplify(x.doit()),"expand":sp.expand,"factor":lambda x:matrix_factor(x) if isinstance(x,MatrixExpr) else sp.factor(x),"evaluate":lambda x:x.doit()}.get(op)
    if transform is None:raise InputError("Unknown operation.")
    return ["=".join(pr.doprint(ctx.refine(transform(s))) for s in sides)]

def calculate_json(request):
    try:
        notes=[]
        lines=calculate(json.loads(request),notes)
        return json.dumps({"lines":lines,**({"notes":notes} if notes else {})})
    except ShapeError:return json.dumps({"error":"Incompatible matrix dimensions for this operation."})
    except Exception as e:return json.dumps({"error":str(e) or type(e).__name__})




