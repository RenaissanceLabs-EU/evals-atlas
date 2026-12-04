import {buildIndex,encode,searchRecords,recipeSuggestions} from './search-core.mjs';
let manifest,records,index,recipes,semantic=null,loadingSemantic=null;
const details=new Map();
const dbReady=new Promise(resolve=>{const request=indexedDB.open('renaissance-benchmarks',1);request.onupgradeneeded=()=>request.result.createObjectStore('assets');request.onsuccess=()=>resolve(request.result);request.onerror=()=>resolve(null);});
async function cacheGet(key){const db=await dbReady;if(!db)return null;return new Promise(resolve=>{const r=db.transaction('assets').objectStore('assets').get(key);r.onsuccess=()=>resolve(r.result||null);r.onerror=()=>resolve(null);});}
async function cachePut(key,value){const db=await dbReady;if(!db)return;return new Promise(resolve=>{const tx=db.transaction('assets','readwrite');tx.objectStore('assets').put(value,key);tx.oncomplete=resolve;tx.onerror=resolve;tx.onabort=resolve;});}
async function unpack(buffer){const bytes=new Uint8Array(buffer);if(bytes[0]===31&&bytes[1]===139){if(!self.DecompressionStream)throw new Error('This browser needs gzip decompression support. Try a current browser.');return new Response(new Blob([buffer]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();}return buffer;}
async function asset(name,json=false){
  const key=manifest.version+'/'+name;let buffer=await cacheGet(key);
  if(!buffer){const response=await fetch('data/'+name+'?v='+manifest.version);if(!response.ok)throw new Error(`Could not load ${name} (${response.status}).`);buffer=await response.arrayBuffer();
    if(manifest.assets[name]){const hash=[...new Uint8Array(await crypto.subtle.digest('SHA-256',buffer))].map(x=>x.toString(16).padStart(2,'0')).join('');if(hash!==manifest.assets[name].sha256)throw new Error('The search files changed while loading. Reload to get the matching index.');}
    await cachePut(key,buffer);
  }
  const raw=await unpack(buffer);return json?JSON.parse(new TextDecoder().decode(raw)):raw;
}
async function loadSemantic(){
  if(semantic)return semantic;if(loadingSemantic)return loadingSemantic;
  loadingSemantic=(async()=>{
    const names=['encoder.i8','encoder-scales.f32','tokenizer.json.gz','vectors.i8','vector-norms.f32'],loaded=[];
    for(let i=0;i<names.length;i++){postMessage({type:'progress',stage:'semantic',progress:i/names.length,message:`Loading local semantic search · ${i+1}/${names.length}`});loaded.push(await asset(names[i],names[i].endsWith('json.gz')));}
    semantic={encoder:new Int8Array(loaded[0]),scales:new Float32Array(loaded[1]),tokenizer:loaded[2],vectors:new Int8Array(loaded[3]),norms:new Float32Array(loaded[4])};
    if(semantic.vectors.length!==manifest.vectorRows*manifest.dimensions)throw new Error('The vector index dimensions do not match this catalog.');
    postMessage({type:'semantic-ready'});return semantic;
  })().catch(error=>{loadingSemantic=null;postMessage({type:'semantic-error',message:error.message});return null;});return loadingSemantic;
}
async function ready(){
  const response=await fetch('data/manifest.json',{cache:'no-cache'});if(!response.ok)throw new Error('The catalog manifest could not be loaded.');manifest=await response.json();
  postMessage({type:'progress',stage:'catalog',message:'Opening the benchmark catalog'});
  [records,recipes]=await Promise.all([asset('catalog.json.gz',true),asset('recipes.json',true)]);
  index=buildIndex(records);postMessage({type:'ready',manifest,recipes});
}
const initialized=ready().catch(error=>postMessage({type:'fatal',message:error.message}));
onmessage=async({data})=>{
  try{
    await initialized;if(!records)return;
    if(data.type==='semantic'){await loadSemantic();return;}
    if(data.type==='search'){
      const sem=semantic&&data.semantic?{query:encode(data.query,semantic.encoder,semantic.scales,semantic.tokenizer,manifest.dimensions),vectors:semantic.vectors,norms:semantic.norms}:null;
      const result=searchRecords(records,index,data.query,data.filters||{},manifest,sem,data.page||0,25);
      postMessage({type:'results',request:data.request,...result,records:result.indices.map(i=>({...records[i],index:i,variants:result.variantCounts?.[i]||0,explanation:result.explanations?.[i]})),suggestions:data.query?recipeSuggestions(recipes,records,data.query,manifest,sem):[]});return;
    }
    if(data.type==='compact'){postMessage({type:'compact',request:data.request,records:(data.indices||data.ids.map(id=>records.findIndex(r=>r.id===id))).filter(i=>i>=0&&records[i]).map(i=>({...records[i],index:i}))});return;}
    if(data.type==='detail'){
      let record=records[data.index];if(!record)throw new Error('This benchmark is not in the current snapshot.');
      if(!details.has(record.shard)){const rows=await asset('details/'+record.shard+'.json.gz',true);details.set(record.shard,new Map(rows.map(r=>[r.id,r])));}
      postMessage({type:'detail',request:data.request,index:data.index,record:details.get(record.shard).get(record.id)});return;
    }
  }catch(error){postMessage({type:'error',request:data.request,message:error.message});}
};
