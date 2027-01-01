// Same features as training/train3.py: character 2-4-grams, FNV-1a hash, log counts, L2 norm
function placeFeatures(name, tag, spec, extra, dim){
  // must match text_of() in training/train3.py: " name | tag | speciality | website, description... "
  const t = (" " + name + " | " + (tag||"") + " | " + (spec||"") + " | " + (extra||"") + " ").toLowerCase();
  const counts = new Map();
  for (const n of [2,3,4]) for (let i=0;i+n<=t.length;i++){
    let h = 0x811c9dc5;
    for (let j=i;j<i+n;j++){ h ^= t.charCodeAt(j); h = Math.imul(h, 0x01000193) >>> 0; }
    const k = h % dim; counts.set(k, (counts.get(k)||0)+1);
  }
  const x = new Float32Array(dim); let s = 0;
  for (const [k,c] of counts){ const v = 1+Math.log(c); x[k]=v; s+=v*v; }
  s = Math.sqrt(s); if (s>0) for (const [k] of counts) x[k]/=s;
  return x;
}
if (typeof module!=="undefined") module.exports={placeFeatures};
