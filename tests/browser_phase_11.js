const frame=document.querySelector('iframe'),out=document.querySelector('#status');
const log=[],network=[];
function check(ok,why){if(!ok)throw Error(why)}
function load(src,width){
 frame.width=width;
 return new Promise(resolve=>{frame.onload=()=>requestAnimationFrame(()=>resolve(frame.contentWindow));frame.srcdoc=src});
}
function parse(text){
 return text.trim().split(/\r?\n/).map(line=>{
 const cells=[];let value='',quoted=false;
 for(let i=0;i<line.length;i++){
 const c=line[i];
 if(c==='"'){if(quoted&&line[i+1]==='"'){value+=c;i++}else quoted=!quoted}
 else if(c===','&&!quoted){cells.push(value);value=''}else value+=c;
 }
 check(!quoted,'CSV quotes');cells.push(value);return cells;
 });
}
async function run(){
 for(const width of [375,1440]){
 let w=await load(html,width),doc=w.document;
 const el=id=>doc.getElementById(id);
 const set=(id,v)=>{el(id).value=v;el(id).dispatchEvent(new w.Event('change'))};
 check(w.innerWidth===width,'iframe width');
 check(!el('app').hidden,'not rendered');
 const focusIDs=['run','group','budget','download','scenario'];
 for(const id of focusIDs){el(id).focus();check(doc.activeElement===el(id),'focus '+id)}
 const resources=()=>network.push(...w.performance.getEntriesByType('resource').map(e=>e.name));
 resources();
 let file;
 const create=w.URL.createObjectURL.bind(w.URL);
 w.URL.createObjectURL=b=>{file=b;return create(b)};
 w.HTMLAnchorElement.prototype.click=function(){check(this.download.endsWith('.csv'),'download name')};
 for(const node of doc.querySelectorAll('details'))node.open=true;
 let checked=0;
 const layout=()=>check(doc.documentElement.scrollWidth<=w.innerWidth,'page overflow '+doc.documentElement.scrollWidth+' at '+width);
 for(const variant of ['Original','Distinct','Frozen']){
 set('group',variant);
 for(const k of [10,25,50]){
 set('budget',k);
 const match=r=>r.variant===variant&&Number(r.budget)===k;
 const totals=truth.summary.filter(match),d=totals.find(r=>r.policy==='Disagreement'),b=totals.find(r=>r.policy==='Risk');
 const values=Array.from(doc.querySelectorAll('.metric strong'),n=>Number(n.textContent));
 check(values.join()===[d.hits,b.hits,d.extra,d.lost,d.extra-d.lost].join(),'totals '+variant+k);
 const lines=doc.querySelectorAll('polyline');
 check(lines.length===2&&lines[0].dataset.end===d.hits&&lines[1].dataset.end===b.hits,'chart endpoint');
 const max=Math.ceil(Math.max(+d.hits,+b.hits,1)/20)*20;
 for(const [i,r] of [d,b].entries()){
 const pts=lines[i].points, bottom=width===375?187:201;
 check(pts.length===25&&Math.abs(pts.getItem(24).y-(bottom-r.hits/max*(bottom-17)))<0.001,'SVG endpoint');
 }
 file=null;el('download').click();check(file,'download blob');
 const rows=parse(await file.text()),header=rows.shift();
 check(rows.length===24&&header.length===15,'CSV size');
 let left=0,right=0;
 rows.forEach((row,h)=>{
 const src=truth.hourly.filter(r=>match(r)&&+r.hour===h),a=src.find(r=>r.policy==='Risk'),c=src.find(r=>r.policy==='Disagreement');
 left+=+a.hits;right+=+c.hits;
 check(row.slice(4).join()===[h,c.pool,c.frauds,c.reviews,a.hits,c.hits,c.extra,c.lost,c.extra-c.lost,left,right].join(),'CSV row '+h);
 check(+row[2]===k&&row[0].startsWith(variant+'-'),'CSV selection');
 });
 if(k===10&&variant==='Original')check(el('finding').textContent.includes('different cases'),'tie');
 layout();checked++;
 }}
 set('run','exp');
 for(const g of ['Adaptive','Logistic']){
 set('group',g);
 for(const option of Array.from(el('delay').options)){
 set('delay',option.value);
 for(const k of [10,25,50]){
 set('budget',k);set('scenario','S011');
 check(el('money').textContent.includes('Modeled difference'),'economics');
 check(el('memo').textContent.includes('No verified'),'memo availability');
 layout();checked++;
 }}}
 check(w.csvCell('=1+1')==='"\'=1+1"','formula guard');
 check(w.csvCell('a,"b')==='"a,""b"','quote guard');
 resources();
 const fresh=await load(html,width);
 check(fresh.document.querySelector('#budget').value==='50'&&!fresh.document.querySelector('#app').hidden,'fresh load');
 const empty=await load(html.replace(/<script type="application\/json" id="bundle">.*?<\/script>/s,'<script type="application/json" id="bundle">{"version":1,"panels":[]}<\/script>'),width);
 check(!empty.document.querySelector('#empty').hidden&&empty.document.querySelector('#app').hidden,'empty');
 log.push(width+' px: '+checked+' views, 9 paired references, 216 CSV rows, chart endpoints, overflow, fresh load and empty state passed');
 }
 check(network.length===0,'resource requests '+network.join());
 log.push('Resource Timing log: '+network.length+' subresources. CSV downloads intercepted as Blob objects.');
 out.textContent=log.join('\n');document.title='PASS · BlindSpot AI';
 await load(html,375);
}
run().catch(err=>{out.textContent=log.join('\n')+'\nFAIL '+err.stack;document.title='FAIL · BlindSpot AI'});
