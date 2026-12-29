Symbolic Notebook
A static, installable iPhone math notebook. No build process or backend.

Open the GitHub Pages HTTPS URL in Safari and use Share > Add to Home Screen.
MathLive 0.101.0 provides the editor. Pyodide 0.27.7 loads SymPy 1.13.3 in a Web Worker on the first calculation, so the interface remains responsive. Initial loading needs an internet connection; offline caching is best effort. Cancel calculation resets the worker.

Define variables visually and reuse them as atomic symbols. Existing notebook data is stored in localStorage. Deleting a variable from the library preserves references in earlier equations.

In Advanced, d□ inserts an upright differential, d/d inserts a derivative fraction, and d²/d² inserts a second derivative. Fill the placeholders with saved variables (use the next-field arrow to move between them). Choose Solve ODE, then the dependent and independent variables. General symbolic ODE solutions are returned on new lines. For example dy/dx = -ky or dy = -ky dx. Initial/boundary-condition input and general PDE solving are not implemented. Unsupported notation produces an error; verify symbolic results.

The local files are index.html, cas-worker.js, cas.py, manifest.json, sw.js and icon.png. Python is delivered in the browser; no separate server or installation is required.

Symbolic matrix algebra: in Variables choose Scalar (default), Vector (column vector), or Matrix and set symbolic or positive integer dimensions. Previously defined variables remain scalars. Use the Matrix keyboard for transpose, inverse, adjoint, determinant, trace, Kronecker product, shaped identity and zero matrices, rank, diagonal matrix and diagonal extraction. diag of a vector creates a square diagonal matrix; diag of a matrix keeps its diagonal entries, and diag↓ returns its diagonal as a vector. Rank of an arbitrary matrix remains symbolic. Matrix multiplication preserves order; use matching dimension names and never use scalar division by a matrix. Solve supports linear equations that can be isolated by left/right inverses (including K u = F and A X B = C), assuming those inverses exist. General coupled nonlinear/Sylvester equations and matrix calculus are not supported.


Derivations (no new runtime):
- Define: write an equality on a line and tap Define. Keep placeholders unchecked for an exact definition, or select symbols on the left as pattern placeholders. Optionally select a separate notebook relation as a condition; it must simplify to true for the matched values. Inequality rules are allowed only on a complete expression, not inside equations or larger expressions. Rules are user-supplied mathematical statements, not automatically verified theorems.
- Substitute: select exact definitions and apply them once in saved order. Transform: select one exact or pattern rule. Results are inserted below the source; rules persist locally and can be deleted in Rules. No automatic recursive rewriting or global change of earlier lines.
- Advanced f(□): insert an explicit function call; fill the name with a saved scalar variable and then the argument(s), using commas for multiple arguments. This is intentionally distinct from implicit multiplication. To define f(x,y)=x+y as a pattern, mark x and y as placeholders, not f.
- Collect: choose a scalar term from a separate notebook line (e.g. dt or dW) to collect the current expression by that term. Solve system: select scalar equations and scalar unknowns; unique explicit algebraic solutions are inserted on separate lines. Multiple solution branches, underdetermined systems and coupled matrix/ODE systems are not supported.
- Formal differential calculus: use the Advanced d□ key and explicit parentheses, e.g. d(uv), (dW)^2, (dt)^2. Define d(uv)=u dv+v du+du dv with u,v as placeholders; apply Transform to d(GY). Save dY and dG equations as exact definitions, Substitute them, Expand, then Substitute (dt)^2=0, dt dW=0, (dW)^2=dt (for one standard Brownian motion in Itô calculus). Collect by dW. The app does not infer probabilistic assumptions or enforce Itô rules automatically. Rewrite within integrals/sums is intentionally rejected to avoid variable capture.
