/* Local retrieval primitives. No network, DOM, model APIs or external dependencies. */
export const nameKey = s => String(s || '').toLocaleLowerCase().replace(/[^\p{L}\p{N}]/gu, '');
const STOP = new Set('a an the and or for of to in on with how what which best benchmark benchmarks evaluate evaluation evaluating test tests model models llm llms find me can i my we our use using need want suitable should do does is it that whether'.split(' '));
export const words = s => (String(s || '').normalize('NFD').replace(/\p{M}/gu, '').toLowerCase().match(/[\p{L}\p{N}]+/gu) || []);
const EXPAND = {swedish:['sv','swe','svenska'],sv:['swedish','swe','svenska'],svenska:['swedish','sv'],math:['mathematics','mathematical','arithmetic'],coding:['code','programming','software'],code:['coding','programming'],agents:['agent','agentic','tools'],retrieval:['embedding','embeddings','reranking'],embeddings:['embedding','retrieval'],medical:['clinical','biomedical'],audio:['speech','asr'],vision:['visual','image'],reasoning:['logic','logical'],hallucinations:['hallucination','factuality'],hallucination:['hallucinations','factuality']};

export function wordpiece(text, tokenizer) {
  const vocab = tokenizer.model.vocab, prefix = tokenizer.model.continuing_subword_prefix || '##';
  let normalized = '';
  for (const ch of String(text)) {
    const cp = ch.codePointAt(0);
    if (cp === 0 || cp === 0xfffd || (/\p{C}/u.test(ch) && !/[\t\n\r]/.test(ch))) continue;
    if (/\s/u.test(ch)) { normalized += ' '; continue; }
    const cjk = (cp >= 0x4e00 && cp <= 0x9fff) || (cp >= 0x3400 && cp <= 0x4dbf) || (cp >= 0x20000 && cp <= 0x2a6df) || (cp >= 0xf900 && cp <= 0xfaff);
    normalized += cjk ? ` ${ch} ` : ch;
  }
  if (tokenizer.normalizer?.lowercase) normalized = normalized.toLowerCase();
  if (tokenizer.normalizer?.strip_accents !== false && tokenizer.normalizer?.lowercase) normalized = normalized.normalize('NFD').replace(/\p{Mn}/gu, '');
  const basic = []; let token = '';
  for (const ch of normalized) {
    const cp = ch.codePointAt(0), punctuation = (cp >= 33 && cp <= 47) || (cp >= 58 && cp <= 64) || (cp >= 91 && cp <= 96) || (cp >= 123 && cp <= 126) || /\p{P}/u.test(ch);
    if (/\s/u.test(ch) || punctuation) { if (token) basic.push(token); token = ''; if (punctuation) basic.push(ch); }
    else token += ch;
  }
  if (token) basic.push(token);
  const ids = [], unknown = vocab[tokenizer.model.unk_token] ?? 1;
  for (const word of basic) {
    const chars = Array.from(word);
    if (chars.length > (tokenizer.model.max_input_chars_per_word || 100)) { ids.push(unknown); continue; }
    let start = 0, pieces = [], failed = false;
    while (start < chars.length) {
      let end = chars.length, found;
      while (start < end) {
        const piece = (start ? prefix : '') + chars.slice(start, end).join('');
        if (Object.hasOwn(vocab, piece)) { found = vocab[piece]; break; }
        end--;
      }
      if (found === undefined) { failed = true; break; }
      pieces.push(found); start = end;
    }
    ids.push(...(failed ? [unknown] : pieces));
  }
  return ids.slice(0, 512);
}

export function encode(text, encoder, scales, tokenizer, dim) {
  const ids = wordpiece(text, tokenizer), out = new Float32Array(dim);
  const unk = tokenizer.model.vocab[tokenizer.model.unk_token] ?? 1;
  for (const id of ids) {
    if (id === unk) continue;
    const base = id * dim, scale = scales[id];
    for (let d = 0; d < dim; d++) out[d] += encoder[base + d] * scale;
  }
  const norm = Math.hypot(...out);
  if (norm) for (let d = 0; d < dim; d++) out[d] /= norm;
  return out;
}

const SRC_SCORE = {'renaissance-curated':40,inspect:24,helm:20,'benchmarks-ml':16,mteb:12,opencompass:10,'lm-eval':6,'lmms-eval':6,'papers-with-code':4};
export function recordRank(r) {
  let s = SRC_SCORE[r.source] || 4;
  if ((r.description || '').trim().length >= 30) s += 22;
  if ((r.papers || []).length) s += 10;
  if (r.runner) s += 10;
  if (['benchmark','suite','arena','environment','leaderboard'].includes(r.kind)) s += 8;
  if ((r.metrics || []).length) s += 6;
  if ((r.purposeBasis || '').startsWith('editorial')) s += 15;
  const yr = Number(r.year) || 0;
  if (yr >= 2024) s += 8; else if (yr >= 2022) s += 4;
  return s;
}

export function buildIndex(records) {
  const posting = new Map();
  const ranks = new Float32Array(records.length);
  records.forEach((r, i) => {
    ranks[i] = recordRank(r);
    const terms = new Map();
    for (const [text, weight] of [[r.name,8],[r.description,1],[(r.tasks||[]).join(' '),3],[(r.domains||[]).join(' '),2],[(r.capabilities||[]).join(' '),7],[(r.uses||[]).join(' '),3],[(r.languages||[]).join(' '),3]]) {
      for (const token of words(text)) if (!STOP.has(token) && token.length > 1) terms.set(token, Math.min(20, (terms.get(token)||0) + weight));
    }
    for (const [token, weight] of terms) { if (!posting.has(token)) posting.set(token, []); posting.get(token).push(i, weight); }
  });
  for (const [token, list] of posting) posting.set(token, new Float32Array(list));
  const all = records.map((_,i)=>i);
  const alphabetic = [...all].sort((a,b)=>records[a].name.localeCompare(records[b].name)||records[a].id.localeCompare(records[b].id));
  const recommended = [...all].sort((a,b)=>ranks[b]-ranks[a]||records[a].name.localeCompare(records[b].name));
  const newest = [...all].sort((a,b)=>(Number(records[b].year)||0)-(Number(records[a].year)||0)||ranks[b]-ranks[a]);
  return {posting, ranks, alphabetic, recommended, newest};
}

export function interpret(query, manifest) {
  const text = query.toLowerCase().replaceAll('’',"'");
  if (/\bface hallucination\b|\bsuper[ -]resolution\b|\bupscaling\b/.test(text)) return {capabilities:[],target:null};
  const capabilities = Object.entries(manifest.patterns).filter(([,p])=>new RegExp(p,'i').test(text)).map(([key])=>key);
  if (capabilities.length && !capabilities.includes('factuality')) capabilities.push('factuality');
  const roleText = text.replace(/\b(?:not|without|rather than)\s+(?:a |an |the )?(?:hallucination )?(?:detectors?|judges?)\b/g,'');
  const detector = /\bdetectors?\b|\bdetect(?:ion|ing)?\b|\bjudges?\b|\brecogn(?:iz|is|ition)\w*\b|\bclassif\w*\b|\blocaliz\w*\b/.test(roleText);
  return {capabilities,target:capabilities.length?(detector?'detector':'generator'):null,targetBasis:capabilities.length?(detector?'Detection or judge evaluation requested':'Generator evaluation assumed; choose a target to change it'):null};
}

function permitted(r, f) {
  return (!f.domain || r.domains.includes(f.domain)) && (!f.kind || r.kind===f.kind) && (!f.language || r.languages.includes(f.language)) && (!f.modality || r.modalities.includes(f.modality)) && (!f.target || r.target===f.target) && (!f.source || r.source===f.source) && (!f.catalog || r.catalogs.some(s=>s.includes(`://${f.catalog}/`))) && (!f.runnable || r.runner);
}

export function cosineAt(query, vectors, norms, row, dim) {
  let dot=0, start=row*dim;
  for (let d=0;d<dim;d++) dot += query[d]*vectors[start+d];
  return dot*norms[row];
}

function dedupByFamily(indices, records) {
  const seen = new Map();
  const out = [];
  for (const i of indices) {
    const raw = (records[i].family || records[i].name || '').replace(/\.v\d+$/i, '');
    const key = nameKey(raw) || records[i].id;
    if (!seen.has(key)) {
      seen.set(key, {idx: i, count: 1});
      out.push(i);
    } else {
      seen.get(key).count++;
    }
  }
  const variantCounts = {};
  for (const {idx, count} of seen.values()) if (count > 1) variantCounts[idx] = count - 1;
  return {indices: out, variantCounts};
}

export function searchRecords(records, index, query, filters, manifest, semantic=null, page=0, pageSize=25) {
  const started=performance.now(), intent=interpret(query,manifest);
  const sortMode = filters.sort || 'recommended';
  const baseOrder = sortMode==='az' ? index.alphabetic : (sortMode==='newest' ? index.newest : index.recommended);
  const filtered=baseOrder.filter(i=>permitted(records[i],filters));
  if (!query.trim()) {
    const res = filters.dedup !== false ? dedupByFamily(filtered, records) : {indices: filtered, variantCounts: {}};
    return {indices:res.indices.slice(page*pageSize,(page+1)*pageSize),total:res.indices.length,variantCounts:res.variantCounts,intent,method:sortMode==='recommended'?'Ranked by signal & completeness':'Catalog ('+sortMode+')',ms:performance.now()-started};
  }
  const eligible=new Set(filtered), scores=new Float32Array(records.length);
  const terms=new Set(words(query).filter(t=>!STOP.has(t)));
  for (const term of [...terms]) for (const expanded of EXPAND[term]||[]) terms.add(expanded);
  for (const cap of intent.capabilities) for (const token of words(cap)) terms.add(token);
  for (const term of terms) {
    const list=index.posting.get(term); if (!list) continue;
    const idf=Math.log(1+(records.length-list.length/2+.5)/(list.length/2+.5));
    for (let p=0;p<list.length;p+=2) if (eligible.has(list[p])) scores[list[p]] += idf*(list[p+1]/(list[p+1]+2.5));
  }
  const lexical=filtered.filter(i=>scores[i]>0).sort((a,b)=>scores[b]-scores[a]||a-b).slice(0,1000);
  const fused=new Map(), similarities=new Map();
  lexical.forEach((i,k)=>fused.set(i,1/(61+k)));
  if (semantic) {
    const dense=[];
    for (const i of filtered) { const cosine=cosineAt(semantic.query,semantic.vectors,semantic.norms,i,manifest.dimensions); if(cosine>=.15)dense.push([i,cosine]); }
    dense.sort((a,b)=>b[1]-a[1]||a[0]-b[0]);
    dense.slice(0,1000).forEach(([i,cosine],k)=>{fused.set(i,(fused.get(i)||0)+1/(61+k));similarities.set(i,cosine);});
  }
  const maximum=Math.max(1e-12,...fused.values()), qkey=nameKey(query), queryDomains=new Set(words(query));
  const candidates=[];
  const explanations=new Map();
  for (const [i,raw] of fused) {
    const r=records[i], matched=intent.capabilities.filter(c=>r.capabilities.includes(c));
    const editorial=(r.purposeBasis||'').startsWith('editorial');
    const target=filters.target||intent.target, mismatch=!!(r.target&&target&&r.target!==target);
    const support=matched.reduce((n,c)=>n+(manifest.weights[c]||2),0)*(editorial?1:.45);
    const domainSupport=r.domains.filter(d=>queryDomains.has(d)).length*3;
    const textContext=intent.capabilities.some(c=>['factuality','summarization','long-form','short-form','rag'].includes(c));
    const modalityMismatch=textContext&&!/\b(image|visual|vision|video|multimodal)\b/i.test(query)&&(r.capabilities.includes('vision-grounding') || r.domains.some(d=>['vision','video','audio'].includes(d)) || r.modalities.some(d=>['image','video','audio'].includes(d)) || /\b(images?|visual|vision|video|multimodal)\b/i.test(r.description));
    const score=raw/maximum+support+domainSupport-(mismatch?10:0)-(modalityMismatch?5:0)-(r.secondary ? .5 : 0)+(nameKey(r.name)===qkey?100:0);
    candidates.push({i,score,family:nameKey(r.family),rank:raw});
    explanations.set(i,{matched,targetMismatch:mismatch,cosine:similarities.get(i)??null,lexical:scores[i]>0,purposeBasis:r.purposeBasis});
  }
  candidates.sort((a,b)=>b.score-a.score||b.rank-a.rank||a.i-b.i);
  const ranked=[], seen=new Map(), wanted=Math.min(candidates.length,(page+1)*pageSize);
  while(candidates.length&&ranked.length<wanted){
    let best=0,bestScore=-Infinity;
    for(let i=0;i<candidates.length;i++){const c=candidates[i],v=c.score-3*(seen.get(c.family)||0);if(v>bestScore){best=i;bestScore=v;}}
    const [chosen]=candidates.splice(best,1);seen.set(chosen.family,(seen.get(chosen.family)||0)+1);ranked.push(chosen.i);
  }
  // Keep exact-name lookups ahead of near-name variants even without intent cues.
  ranked.sort((a,b)=>(nameKey(records[b].name)===qkey)-(nameKey(records[a].name)===qkey));
  return {indices:ranked.slice(page*pageSize,(page+1)*pageSize),total:fused.size,intent,explanations:Object.fromEntries(explanations),method:semantic?'hybrid':'keyword',ms:performance.now()-started};
}

export function recipeSuggestions(recipes, records, query, manifest, semantic=null) {
  const intent=interpret(query,manifest), tokens=words(query).filter(t=>!STOP.has(t));
  return recipes.map((recipe,i)=>{
    const hay=words([recipe.title,recipe.question,recipe.summary,...recipe.keywords].join(' '));
    const lexical=tokens.filter(t=>hay.includes(t)).length/Math.max(1,tokens.length);
    const overlap=intent.capabilities.filter(c=>recipe.capabilities.includes(c)).reduce((n,c)=>n+(manifest.weights[c]||2),0);
    const cosine=semantic?cosineAt(semantic.query,semantic.vectors,semantic.norms,records.length+i,manifest.dimensions):0;
    return {id:recipe.id,score:cosine+lexical*.5+overlap*.2,matched:intent.capabilities.filter(c=>recipe.capabilities.includes(c))};
  }).filter(x=>x.score>=.28).sort((a,b)=>b.score-a.score).slice(0,3);
}
