Symbolic Notebook
A static, installable iPhone math notebook. No build process or backend.

Open the GitHub Pages HTTPS URL in Safari and use Share > Add to Home Screen.
MathLive 0.101.0 provides the editor. Pyodide 0.27.7 loads SymPy 1.13.3 in a Web Worker on the first calculation, so the interface remains responsive. Initial loading needs an internet connection; offline caching is best effort. Cancel calculation resets the worker.

Define variables visually and reuse them as atomic symbols. Existing notebook data is stored in localStorage. Deleting a variable from the library preserves references in earlier equations.

In Advanced, d□ inserts an upright differential, d/d inserts a derivative fraction, and d²/d² inserts a second derivative. Fill the placeholders with saved variables (use the next-field arrow to move between them). Choose Solve ODE, then the dependent and independent variables. General symbolic ODE solutions are returned on new lines. For example dy/dx = -ky or dy = -ky dx. Initial/boundary-condition input and general PDE solving are not implemented. Unsupported notation produces an error; verify symbolic results.

The local files are index.html, cas-worker.js, cas.py, manifest.json, sw.js and icon.png. Python is delivered in the browser; no separate server or installation is required.

Symbolic matrix algebra: in Variables choose Scalar (default), Vector (column vector), or Matrix and set symbolic or positive integer dimensions. Previously defined variables remain scalars. Use the Matrix keyboard for transpose, inverse, adjoint, determinant, trace, Kronecker product, shaped identity and zero matrices, rank, diagonal matrix and diagonal extraction. diag of a vector creates a square diagonal matrix; diag of a matrix keeps its diagonal entries, and diag↓ returns its diagonal as a vector. Rank of an arbitrary matrix remains symbolic. Matrix multiplication preserves order; use matching dimension names and never use scalar division by a matrix. Solve supports linear equations that can be isolated by left/right inverses (including K u = F and A X B = C), assuming those inverses exist. General coupled nonlinear/Sylvester equations and matrix calculus are not supported.
