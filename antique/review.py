"""Build a local, blind, offline assessment form. No text is sent to a server."""
import hashlib
import json
import random
from dataset import CACHE, SEED


def make_form(docs, queries, pool):
    items = [(q, d, queries[q], docs[d]) for q, ids in pool.items() for d in ids]
    random.Random(SEED).shuffle(items)
    items.sort(key=lambda item: item[0])
    payload = json.dumps(items, ensure_ascii=False).replace("<", "\\u003c")
    key = hashlib.sha256(payload.encode()).hexdigest()[:16]
    path = CACHE / "review.html"
    path.write_text(PAGE.replace("PAYLOAD", payload).replace("STORAGE", key), encoding="utf8")
    return path


PAGE = """<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ANTIQUE · Оценка ответов</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;padding:32px 20px;max-width:810px;background:#f4f4ee;
color:#132e35;font:17px/1.53 system-ui}header,nav{display:flex;align-items:center;
gap:10px;justify-content:space-between;flex-wrap:wrap}progress{width:100%;accent-color:#087965}
article{background:white;border:1px solid #c8d6d3;border-radius:12px;padding:24px;
white-space:pre-wrap;overflow-wrap:anywhere;max-height:42vh;overflow:auto}
button{color:inherit;background:white;font:inherit;border:1px solid #8da49e;
padding:9px 14px;border-radius:8px;cursor:pointer}button:hover,button.active,#save{background:#005e50;color:white}
nav{margin:18px 0}small{color:#465f60}h2{font-size:23px}#msg{color:#985a1b}
</style><header><b>ANTIQUE · Разметка</b><span id="counter"></span>
<button id="save">Скачать JSON</button></header><progress></progress>
<p>Оценивайте полезность ответа для конкретного вопроса. <b>0</b> — ответа нет или он явно ошибочен.
<b>1</b> — есть полезная часть, но пропущено условие или объяснение.
<b>2</b> — прямой, убедительный ответ с учётом условий.</p>
<small>Оригинальные сообщения форума могут содержать ошибки и грубые выражения. Ссылки неактивны.</small>
<h2></h2><article></article>
<nav><button data-v="0">0 · Не отвечает</button><button data-v="1">1 · Частично</button>
<button data-v="2">2 · Полностью</button></nav>
<nav><button id="prev">← Назад</button><small id="pos"></small><button id="next">Пропустить →</button>
<button id="miss">К пропуску</button></nav><p id="msg"></p>
<small>Клавиши 0, 1, 2 ставят оценку. Используйте стрелки для навигации. Сохраните JSON перед закрытием.
Скопируйте готовый файл в antique/data/human.json и запустите python project.py evaluate.</small>
<script>
const data=PAYLOAD, key='antique-STORAGE', $=s=>document.querySelector(s);
let scores={}, i=0;
try{scores=JSON.parse(localStorage.getItem(key)||'{}')}catch{}
const done=([q,d])=>Number.isInteger(scores[q]?.[d]);
function render(){
 const [q,d,t,a]=data[i], n=data.filter(done).length;
 $('h2').textContent=t; $('article').textContent=a; $('article').scrollTop=0;
 $('progress').value=n/data.length;
 $('#counter').textContent='Оценено '+n+' из '+data.length;
 $('#pos').textContent='Пара '+(i+1)+' / '+data.length;
 document.querySelectorAll('[data-v]').forEach(b=>b.classList.toggle('active',scores[q]?.[d]===+b.dataset.v));
 if(n===data.length)$('#msg').textContent='Все пары оценены. Скачайте JSON.';
}
function skip(step){i=(i+step+data.length)%data.length;render()}
function grade(v){
 const [q,d]=data[i];(scores[q]??={})[d]=v;
 try{localStorage.setItem(key,JSON.stringify(scores))}catch{$('#msg').textContent='Автосохранение недоступно. Скачайте JSON.'}
 if(data.every(done))render();else skip(1)
}
function missing(){const j=data.findIndex(x=>!done(x));if(j>=0)i=j;render()}
$('#miss').onclick=missing;$('#prev').onclick=()=>skip(-1);$('#next').onclick=()=>skip(1);
document.querySelectorAll('[data-v]').forEach(b=>b.onclick=()=>grade(+b.dataset.v));
document.onkeydown=e=>{if(/^[012]$/.test(e.key))grade(+e.key);if(e.key==='ArrowLeft')skip(-1);if(e.key==='ArrowRight')skip(1)};
$('#save').onclick=()=>{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(scores,null,2)],{type:'application/json'}));a.download='human.json';a.click();URL.revokeObjectURL(a.href)};
missing();
</script></html>"""
