"""Small HTML components rendered with st.components (count-up readouts)."""
from __future__ import annotations

import html as _h
import json

_TEMPLATE = """<!doctype html><html><head><meta charset="utf-8"><style>
@import url('https://fonts.googleapis.com/css2?family=Figtree:wght@400;500;600&family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&display=swap');
*{box-sizing:border-box;margin:0;padding:0}
body{background:transparent;color:#e8f1f2;font-family:'Figtree',system-ui,sans-serif}
.row{display:grid;grid-template-columns:repeat(%(n)d,1fr);gap:0}
.item{padding:4px 22px 6px 0;margin-right:22px;border-right:1px solid rgba(232,241,242,.14)}
.item:last-child{border-right:0;margin-right:0}
.val{font-family:'Bricolage Grotesque','Trebuchet MS',sans-serif;font-weight:700;font-size:clamp(26px,3.6vw,42px);letter-spacing:-.035em;line-height:1.05;white-space:nowrap}
.val small{font-size:.5em;letter-spacing:0;margin-left:4px;color:#93acb0;font-weight:400}
.lab{margin-top:8px;font-size:14.5px;line-height:1.35}
.note{margin-top:4px;font-size:12.5px;color:#93acb0;line-height:1.4}
.good .val{color:#6be3a1}.warn .val{color:#ffc857}.bad .val{color:#ff8a7e}
@media (max-width:520px){.row{grid-template-columns:1fr 1fr;row-gap:14px}.item{border-right:0;margin-right:0}}
</style></head><body><div class="row" id="r"></div>
<script>
var items=%(items)s, animate=%(animate)s;
var reduce=window.matchMedia&&window.matchMedia('(prefers-reduced-motion: reduce)').matches;
var r=document.getElementById('r');
function fmt(v,d){return v.toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d});}
items.forEach(function(it){
  var d=document.createElement('div');d.className='item '+(it.tone||'');
  d.innerHTML='<div class="val"><span>'+fmt(0,it.decimals)+'</span><small>'+(it.unit||'')+'</small></div><div class="lab">'+it.label+'</div>'+(it.note?'<div class="note">'+it.note+'</div>':'');
  r.appendChild(d);it.el=d.querySelector('.val span');
});
function run(){
  if(!animate||reduce){items.forEach(function(it){it.el.textContent=fmt(it.value,it.decimals);});return;}
  var t0=null,dur=1300;
  function step(ts){
    if(t0===null)t0=ts;var p=Math.min(1,(ts-t0)/dur),e=1-Math.pow(1-p,3);
    items.forEach(function(it){it.el.textContent=fmt(it.value*e,it.decimals);});
    if(p<1)requestAnimationFrame(step);
  }
  requestAnimationFrame(step);
}
run();
</script></body></html>"""


def readouts_html(items: list[dict], animate: bool = True) -> str:
    safe = []
    for it in items:
        safe.append(dict(
            value=float(it["value"]), decimals=int(it.get("decimals", 0)), unit=_h.escape(it.get("unit", "")),
            label=_h.escape(it["label"]), note=_h.escape(it.get("note", "")), tone=it.get("tone", ""),
        ))
    return _TEMPLATE % dict(n=len(safe), items=json.dumps(safe).replace("</", "<\\/"), animate="true" if animate else "false")
