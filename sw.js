const CACHE='symbolic-v19';
self.addEventListener('install',event=>{
  event.waitUntil(caches.open(CACHE).then(cache=>cache.addAll(
    ['./','./index.html','./manifest.json','./icon.png','./cas-worker.js','./cas.py'].map(url=>new Request(url,{cache:'reload'}))
  )).then(()=>self.skipWaiting()));
});
self.addEventListener('activate',event=>{
  event.waitUntil(caches.keys().then(keys=>Promise.all(
    keys.filter(key=>/^symbolic-v(?:[1-9]|1[012345678])$/.test(key)).map(key=>caches.delete(key))
  )).then(()=>self.clients.claim()));
});
self.addEventListener('fetch',event=>{
  if(event.request.method!=='GET')return;
  const request=event.request;
  async function network(){
    const response=await fetch(request);
    if(response.ok||response.type==='opaque'){
      const cache=await caches.open(CACHE);
      await cache.put(request,response.clone()).catch(()=>{});
    }
    return response;
  }
  event.respondWith((async()=>{
    const cache=await caches.open(CACHE);
    if(request.mode==='navigate'){
      try{return await network()}catch{return await cache.match(request)||await cache.match('./index.html')||Response.error()}
    }
    return await cache.match(request)||await network();
  })());
});





