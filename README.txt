Symbolic Notebook
A static, installable iPhone math notebook. No build process or backend.

Open the GitHub Pages HTTPS URL in Safari and use Share > Add to Home Screen.
MathLive 0.101.0 provides the editor. Pyodide 0.27.7 loads SymPy 1.13.3 in a Web Worker on the first calculation, so the interface remains responsive. Initial loading needs an internet connection; offline caching is best effort. Cancel calculation resets the worker.

Define variables directly on a notebook line and reuse them as atomic symbols. The ABC keyboard contains Latin/Greek letters, notation modifiers and a Types subtab. There is no variable management dialog. Reset is in the header. Existing notebook data is stored in localStorage. A registered symbol is usable only while at least one of its declaration lines exists. Removing or editing the last declaration disables its keyboard button and CAS access; previous expressions retain their notation.

In Advanced, d□ inserts an upright differential, d/d inserts a derivative fraction, and d²/d² inserts a second derivative. Fill the placeholders with saved variables (use the next-field arrow to move between them). Choose Solve ODE, then the dependent and independent variables. General symbolic ODE solutions are returned on new lines. For example dy/dx = -ky or dy = -ky dx. Initial/boundary-condition input and general PDE solving are not implemented. Unsupported notation produces an error; verify symbolic results.

The local files are index.html, cas-worker.js, cas.py, manifest.json, sw.js and icon.png. Python is delivered in the browser; no separate server or installation is required.

Symbolic matrix algebra: declare a scalar, column vector or matrix directly on a line (e.g. K ∈ ℝ^{n×n}) and press Define. Previously defined variables retain their types. Use the Matrix keyboard for transpose, inverse, adjoint, determinant, trace, Kronecker product, shaped identity and zero matrices, rank, diagonal matrix and diagonal extraction. diag of a vector creates a square diagonal matrix; diag of a matrix keeps its diagonal entries, and diag↓ returns its diagonal as a vector. Rank of an arbitrary matrix remains symbolic. Matrix multiplication preserves order; use matching dimension names and never use scalar division by a matrix. Solve supports linear equations that can be isolated by left/right inverses (including K u = F and A X B = C), assuming those inverses exist. General coupled nonlinear/Sylvester equations and matrix calculus are not supported.


Derivations (no new runtime):
- Save rule: write an equality or inequality on a line and tap Save rule. Keep placeholders unchecked for an exact definition, or select symbols on the left as pattern placeholders. Define instead registers ordinary relationships directly without a dialog. Optionally select a separate notebook relation as a condition; it must simplify to true for the matched values. Inequality rules are allowed only on a complete expression, not inside equations or larger expressions. Rules are user-supplied mathematical statements, not automatically verified theorems.
- Substitute: select exact definitions and apply them once in saved order. Transform: select one exact or pattern rule. Results are inserted below the source; rules persist with their defining lines and are removed if those lines are deleted or edited. Rules also lists the currently saved relationships. No automatic recursive rewriting or global change of earlier lines.
- Advanced f(□): insert an explicit function call; fill the name with a saved scalar variable and then the argument(s), using commas for multiple arguments. This is intentionally distinct from implicit multiplication. To define f(x,y)=x+y as a pattern, mark x and y as placeholders, not f.
- Collect: choose a scalar term from a separate notebook line (e.g. dt or dW) to collect the current expression by that term. Solve system: select scalar equations and scalar unknowns; unique explicit algebraic solutions are inserted on separate lines. Multiple solution branches, underdetermined systems and coupled matrix/ODE systems are not supported.
- Formal differential calculus: use the Advanced d□ key and explicit parentheses, e.g. d(uv), (dW)^2, (dt)^2. Use Save rule for d(uv)=u dv+v du+du dv with u,v as placeholders; apply Transform to d(GY). Save dY and dG equations as exact definitions, Substitute them, Expand, then Substitute (dt)^2=0, dt dW=0, (dW)^2=dt (for one standard Brownian motion in Itô calculus). Collect by dW. The app does not infer probabilistic assumptions or enforce Itô rules automatically. Rewrite within integrals/sums is intentionally rejected to avoid variable capture.



Inline declarations: write a line, then press Define. No separate variable editor is needed.
- x (or any complete decorated notation): register an atomic symbol. x,y ∈ ℝ declares several real scalars; ℤ declares integers, ℕ nonnegative integers (including zero), ℂ complex scalars.
- σ > 0, σ ≥ 0, σ < 0, σ ≤ 0, σ ≠ 0, or σ ∈ ℝ_{>0}: register scalar assumptions. These properties affect SymPy simplifications and pattern matching. Contradictory sign declarations are rejected.
- X ∈ ℝ^n or A ∈ ℝ^{m×n}: register vector or matrix, with positive integer or identifier dimensions. A square matrix may be declared symmetric using A = Aᵀ (Matrix keyboard transpose).
- f: ℝ^n → ℝ or X: [0,T] → ℝ^n: register function signature, including shaped vector/matrix output. Declared names followed by parentheses are function calls; undeclared symbols followed by parentheses still mean multiplication. The input domain is saved as metadata; full domain checking and matrix-function calculus are not implemented.
- θ := (b-r)/σ: define an exact relationship. f(x,y) := x+y: define a function rule with the distinct scalar arguments as placeholders. Use Substitute or Transform to apply definitions; they are not automatically substituted into every calculation.
- An ordinary equation or inequality can be saved with Define; general user-supplied relations are explicit rules, not global assumptions. Save rule still supports custom placeholders and optional conditions.
- Reset in the header requires a separate confirmation and then permanently clears all local notebook lines, variables, rules, assumptions, theme preference and the old recovery copy. Cancelling leaves everything unchanged. The application itself remains installed.


Line-owned definitions: press Define on the line containing the declaration, assignment or symbolic name. A highlighted line number marks a registered line. The keyboard contains only symbols with live declaring lines, including any independently declared assumptions. Editing a registered line unregisters its previous declaration; press Define (or Save rule) again to register the new content. Deleting a line unregisters it immediately, including any rule stored on that line. If another declaration still names the same variable, that variable remains usable, with only the properties that still have a source. Historical private IDs retain notation but cannot be used in a calculation until the variable is redefined. Choose-variable dialogs show active declarations and ordinary unregistered scalar letters actually present in the expression, not a free-entry variable list.

Migration from older versions: matching declaration lines and saved relationship lines are recovered when identifiable. Old library-only variables and relationships without a matching source line are no longer active; the expressions themselves are preserved. Redefine a missing symbol directly on a notebook line. The migration keeps a one-time local recovery snapshot, which Reset also removes.


The Types keyboard inserts ℝ, ℕ, ℤ and ℂ as atomic domain symbols. Older MathLive expressions with a superscript/subscript inside the blackboard-bold formatting group are normalized when Define is pressed, including italic dimension letters.
