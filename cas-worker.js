const CDN = 'https://cdn.jsdelivr.net/pyodide/v0.27.7/full/';
let ready;
async function initialize() {
  postMessage({type:'status', message:'Loading Python runtime…'});
  const {loadPyodide} = await import(CDN + 'pyodide.mjs');
  const pyodide = await loadPyodide({indexURL:CDN});
  postMessage({type:'status', message:'Loading SymPy…'});
  await pyodide.loadPackage('sympy');
  const response = await fetch(new URL('./cas.py', import.meta.url));
  if (!response.ok) throw new Error('Could not load symbolic adapter');
  await pyodide.runPythonAsync(await response.text());
  return {pyodide,calculate:pyodide.globals.get('calculate_json')};
}
self.onmessage = async ({data}) => {
  try {
    ready ||= initialize();
    const {pyodide,calculate} = await ready;
    if(data.request.op==='opt_numeric'){
      postMessage({type:'status', message:'Loading numerical optimizer…'});
      await pyodide.loadPackage('scipy');
    }
    postMessage({type:'status', message:'Calculating…'});
    const result = JSON.parse(calculate(JSON.stringify(data.request)));
    postMessage({type:'result', id:data.id, ...result});
  } catch (error) {
    ready = undefined;
    postMessage({type:'result', id:data.id, error:error.message || String(error)});
  }
};

