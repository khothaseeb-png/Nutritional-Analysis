# =====================================================================
#  NutriScope — Nutrition Intake & Food Composition Analysis
#  Single-file Streamlit application. Run:  streamlit run app.py
#
#  Optional extras (all degrade gracefully if absent):
#     pip install streamlit-lottie        # then drop assets/*.json (LottieFiles)
#     animate.css + countUp.js load from CDN; built-in fallbacks if offline
# =====================================================================
from __future__ import annotations

import inspect
import json
import re
import uuid
from pathlib import Path
from string import Template

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
import streamlit.components.v1 as components
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

st.set_page_config(
    page_title="NutriScope · Food Composition & Intake Analysis",
    page_icon="🥗",
    layout="wide",
    initial_sidebar_state="auto",
)

BASE_DIR = Path(__file__).parent
ASSETS = BASE_DIR / "assets"


# =====================================================================
#  0 · VERSION-PROOF HELPERS
# =====================================================================
def _wide(fn) -> dict:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return {}
    if "use_container_width" in params:
        return {"use_container_width": True}
    if "width" in params:
        return {"width": "stretch"}
    return {}


W_PLOT, W_DF, W_BTN = _wide(st.plotly_chart), _wide(st.dataframe), _wide(st.download_button)


def toggle(label, value, key, help=None):
    if hasattr(st, "toggle"):
        return st.toggle(label, value=value, key=key, help=help)
    return st.checkbox(label, value=value, key=key, help=help)


def bordered():
    try:
        return st.container(border=True)
    except TypeError:
        return st.container()


def rerun():
    if hasattr(st, "rerun"):
        st.rerun()
    else:
        st.experimental_rerun()


def toast(msg, icon="✅"):
    if hasattr(st, "toast"):
        try:
            st.toast(msg, icon=icon)
        except Exception:
            pass


def qp_all() -> dict:
    try:
        return {k: v for k, v in st.query_params.items()}
    except Exception:
        try:
            return {k: (v[0] if isinstance(v, list) and v else v)
                    for k, v in st.experimental_get_query_params().items()}
        except Exception:
            return {}


def qp_set(key, value):
    try:
        st.query_params[key] = value
    except Exception:
        try:
            cur = qp_all()
            cur[key] = value
            st.experimental_set_query_params(**cur)
        except Exception:
            pass


def qp_del(key):
    try:
        if key in st.query_params:
            del st.query_params[key]
    except Exception:
        try:
            cur = qp_all()
            cur.pop(key, None)
            st.experimental_set_query_params(**cur)
        except Exception:
            pass


@st.cache_resource(show_spinner=False)
def _store() -> dict:
    """Server-side workspace store: survives the reload a drag-sync performs."""
    return {}


SID = qp_all().get("sid") or uuid.uuid4().hex[:12]
qp_set("sid", SID)
WS = _store().setdefault(SID, {})
WS.setdefault("plate", [])
WS.setdefault("views", {})
WS.setdefault("undo", [])
WS.setdefault("picked", [])
WS.setdefault("ver", 0)
WS.setdefault("seeded", False)
WS.setdefault("ctl", {})


def ctl(name, default):
    return WS["ctl"].get(name, default)


def bump():
    WS["ver"] += 1


def snapshot(label):
    WS["undo"].append((label, json.loads(json.dumps(WS["plate"]))))
    if len(WS["undo"]) > 25:
        WS["undo"].pop(0)


# =====================================================================
#  1 · PALETTE  (produce-market hues: chlorophyll, carrot, tomato, beet…)
# =====================================================================
PALETTES = {
    "Chlorophyll": dict(bg="#08120E", bg2="#0C1A14", surf="#11201A", surf2="#182C23",
                        line="#254034", text="#E9F5EC", muted="#8CA99A",
                        pri="#3BE08C", teal="#2DD4BF", amber="#FFB020", tomato="#FF5A52",
                        berry="#F0479C", blue="#38BDF8", carrot="#FF8A3D", violet="#A78BFA"),
    "Turmeric": dict(bg="#140E06", bg2="#1C150B", surf="#241B0E", surf2="#302314",
                     line="#43331C", text="#FCF4E6", muted="#B69D79",
                     pri="#FFC24B", teal="#5BE0B4", amber="#FF9F1C", tomato="#FF5A47",
                     berry="#FF4FA3", blue="#4CC9F0", carrot="#FF7A2F", violet="#C08BFF"),
    "Beetroot": dict(bg="#110812", bg2="#180E1A", surf="#201523", surf2="#2B1D30",
                     line="#3D2A44", text="#F5ECF6", muted="#A794B0",
                     pri="#F0479C", teal="#3FE0C8", amber="#FFC14D", tomato="#FF5C6E",
                     berry="#C77DFF", blue="#4EA8FF", carrot="#FF9457", violet="#8B7BFF"),
}
ALPHAS = (6, 8, 10, 12, 13, 14, 16, 18, 20, 26, 30, 42, 50, 55, 60, 70, 80, 88, 90)


def rgba(hex_color, alpha):
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2],16)},{int(h[2:4],16)},{int(h[4:6],16)},{alpha})"


def tokens(p, extra=None):
    t = dict(p)
    for k in ("pri", "teal", "amber", "tomato", "berry", "blue", "carrot", "violet",
              "line", "bg", "bg2", "surf", "surf2", "text", "muted"):
        for a in ALPHAS:
            t[f"{k}{a:02d}"] = rgba(p[k], a / 100)
    t.update(extra or {})
    return t


CSS = Template("""
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@500&display=swap');
:root{
  --bg:$bg; --bg2:$bg2; --surf:$surf; --surf2:$surf2; --line:$line;
  --text:$text; --muted:$muted; --pri:$pri; --teal:$teal; --amber:$amber;
  --tomato:$tomato; --berry:$berry; --blue:$blue; --carrot:$carrot; --violet:$violet;
}
html,body,[class*="st-"],.stApp{font-family:'Inter',system-ui,'Segoe UI',sans-serif;color:var(--text);}
[data-testid="stAppViewContainer"]{
  background:
    radial-gradient(1100px 640px at 6% -10%, $pri18, transparent 62%),
    radial-gradient(920px 560px at 98% 2%, $amber13, transparent 60%),
    radial-gradient(1000px 720px at 50% 110%, $berry12, transparent 62%),
    linear-gradient(168deg, var(--bg) 0%, var(--bg2) 54%, var(--bg) 100%);
  background-attachment:fixed;
}
[data-testid="stAppViewContainer"]::before{
  content:"";position:fixed;inset:-25%;pointer-events:none;z-index:0;opacity:$motion;
  background:
    radial-gradient(430px 430px at 22% 30%, $teal13, transparent 66%),
    radial-gradient(540px 540px at 76% 64%, $violet12, transparent 66%);
  filter:blur(32px);animation:nsDrift 28s ease-in-out infinite alternate;
}
[data-testid="stAppViewContainer"]::after{
  content:"";position:fixed;inset:0;pointer-events:none;z-index:0;opacity:.055;mix-blend-mode:overlay;
  background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='160' height='160'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.85' numOctaves='3'/%3E%3C/filter%3E%3Crect width='160' height='160' filter='url(%23n)'/%3E%3C/svg%3E");
}
@keyframes nsDrift{0%{transform:translate3d(-3%,-2%,0) scale(1)}50%{transform:translate3d(4%,3%,0) scale(1.08)}100%{transform:translate3d(-2%,4%,0) scale(1.03)}}
[data-testid="stMainBlockContainer"]{position:relative;z-index:1;padding-top:.9rem;max-width:1560px;}
[data-testid="stHeader"]{background:transparent;height:2rem;}
#MainMenu,footer{visibility:hidden;}
*{scrollbar-width:thin;scrollbar-color:$pri55 $surf70;}
::-webkit-scrollbar{width:11px;height:11px;}
::-webkit-scrollbar-track{background:$surf70;border-radius:99px;}
::-webkit-scrollbar-thumb{background:linear-gradient(180deg,var(--pri),var(--teal));border-radius:99px;border:2px solid var(--bg);}
::-webkit-scrollbar-thumb:hover{background:linear-gradient(180deg,var(--amber),var(--carrot));}
::-webkit-scrollbar-corner{background:transparent;}
[data-testid="stSidebar"]{background:linear-gradient(180deg,$surf90,$bg2);border-right:1px solid var(--line);}
[data-testid="stSidebar"] h3{font-family:'Space Grotesk',sans-serif;font-size:.7rem!important;letter-spacing:.16em;
  text-transform:uppercase;color:var(--pri);margin:1rem 0 .35rem;padding-bottom:.3rem;border-bottom:1px dashed $pri26;}
[data-testid="stSidebar"] label{font-size:.77rem!important;color:var(--muted)!important;}
.ns-hero{position:relative;overflow:hidden;border-radius:22px;padding:1.45rem 1.7rem 1.3rem;
  border:1px solid $pri26;background:linear-gradient(115deg,$pri14 0%,$blue10 38%,$berry12 72%,$amber12 100%),var(--surf);
  box-shadow:0 22px 60px -34px $pri55, inset 0 1px 0 $text06;}
.ns-hero::after{content:"";position:absolute;right:-70px;top:-95px;width:290px;height:290px;border-radius:50%;
  background:radial-gradient(circle,$amber30,transparent 68%);filter:blur(14px);}
.ns-brandline{display:flex;align-items:center;gap:.7rem;margin-bottom:.5rem;flex-wrap:wrap;}
.ns-mark{width:38px;height:38px;border-radius:12px;display:grid;place-items:center;flex:0 0 auto;
  background:linear-gradient(140deg,var(--pri),var(--teal));color:#07120D;box-shadow:0 8px 22px -8px $pri80;}
.ns-word{font-family:'Space Grotesk',sans-serif;font-weight:700;letter-spacing:-.02em;font-size:1.02rem;}
.ns-word span{color:var(--pri);}
.ns-kicker{font-size:.62rem;letter-spacing:.24em;text-transform:uppercase;color:var(--muted);
  border-left:1px solid var(--line);padding-left:.7rem;}
.ns-title{font-family:'Space Grotesk',sans-serif;font-weight:700;letter-spacing:-.035em;
  font-size:clamp(1.6rem,3.4vw,2.55rem);line-height:1.06;margin:.15rem 0 .45rem;
  background:linear-gradient(96deg,var(--text) 8%,var(--pri) 46%,var(--amber) 78%,var(--berry) 100%);
  -webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent;}
.ns-sub{color:var(--muted);font-size:.92rem;max-width:78ch;line-height:1.55;}
.ns-chips{display:flex;flex-wrap:wrap;gap:.45rem;margin-top:.9rem;}
.ns-chip{font-family:'JetBrains Mono',monospace;font-size:.7rem;padding:.3rem .62rem;border-radius:99px;
  border:1px solid var(--line);background:$bg55;color:var(--muted);}
.ns-chip b{color:var(--text);font-weight:600;}
.ns-chip.ok{border-color:$pri50;color:var(--pri);}
.ns-chip.warn{border-color:$amber50;color:var(--amber);}
.ns-ribbon{display:flex;height:5px;border-radius:99px;overflow:hidden;margin-top:1rem;}
.ns-ribbon i{flex:1;}
.ns-grid{display:grid;gap:.75rem;grid-template-columns:repeat(auto-fit,minmax(176px,1fr));margin:.2rem 0 .3rem;}
.ns-card{position:relative;overflow:hidden;border-radius:16px;padding:$pad;border:1px solid var(--line);
  background:linear-gradient(160deg,var(--surf2),var(--surf));transition:transform .22s cubic-bezier(.2,.8,.2,1),border-color .22s,box-shadow .22s;}
.ns-card:hover{transform:translateY(-4px);border-color:$pri50;box-shadow:0 18px 40px -26px $pri80;}
.ns-card::before{content:"";position:absolute;left:0;top:0;bottom:0;width:3px;background:var(--tone,var(--pri));}
.ns-card .k{font-size:.63rem;letter-spacing:.15em;text-transform:uppercase;color:var(--muted);}
.ns-card .v{font-family:'Space Grotesk',sans-serif;font-size:1.58rem;font-weight:700;letter-spacing:-.03em;
  margin:.16rem 0 .05rem;color:var(--tone,var(--text));}
.ns-card .s{font-size:.71rem;color:var(--muted);}
.ns-card .ico{position:absolute;right:.6rem;top:.5rem;font-size:1.05rem;opacity:.5;}
.ns-rise{animation:nsRise .5s cubic-bezier(.2,.8,.2,1) both;animation-delay:var(--d,0ms);}
@keyframes nsRise{from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:none}}
.ns-sec{display:flex;align-items:center;gap:.6rem;margin:1.3rem 0 .5rem;flex-wrap:wrap;}
.ns-sec .bar{width:4px;height:19px;border-radius:99px;background:linear-gradient(180deg,var(--pri),var(--blue));}
.ns-sec h4{font-family:'Space Grotesk',sans-serif;font-size:1.02rem;font-weight:600;margin:0;letter-spacing:-.01em;}
.ns-sec .tag{font-size:.63rem;letter-spacing:.13em;text-transform:uppercase;color:var(--muted);
  border:1px solid var(--line);padding:.16rem .5rem;border-radius:99px;}
.ns-note{font-size:.79rem;color:var(--muted);line-height:1.55;margin:.15rem 0 .5rem;}
.ns-desk{border:1px solid $pri26;border-radius:18px;padding:.2rem .9rem .6rem;
  background:linear-gradient(120deg,$surf90,$bg88);box-shadow:0 18px 44px -34px $pri50;}
[data-testid="stTabs"] [data-baseweb="tab-list"]{position:sticky;top:0;z-index:45;gap:.3rem;padding:.4rem;
  background:$bg88;backdrop-filter:blur(16px);border:1px solid var(--line);border-radius:15px;margin-bottom:.9rem;
  overflow-x:auto;scrollbar-width:none;}
[data-testid="stTabs"] [data-baseweb="tab-list"]::-webkit-scrollbar{height:0;}
[data-testid="stTabs"] button[data-baseweb="tab"]{border-radius:11px;padding:.5rem .85rem;font-size:.83rem;
  font-weight:600;color:var(--muted);background:transparent;white-space:nowrap;transition:all .2s;}
[data-testid="stTabs"] button[data-baseweb="tab"]:hover{color:var(--text);background:$pri10;}
[data-testid="stTabs"] button[aria-selected="true"]{color:#08130E!important;
  background:linear-gradient(120deg,var(--pri),var(--teal))!important;box-shadow:0 10px 24px -14px $pri90;}
[data-testid="stTabs"] [data-baseweb="tab-highlight"],[data-testid="stTabs"] [data-baseweb="tab-border"]{display:none;}
.stButton>button,.stDownloadButton>button{border-radius:11px;border:1px solid $pri42;font-weight:600;font-size:.82rem;
  background:linear-gradient(120deg,$pri18,$blue14);color:var(--text);padding:.42rem .9rem;transition:all .2s;}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:var(--pri);transform:translateY(-2px);
  box-shadow:0 14px 30px -18px $pri90;background:linear-gradient(120deg,$pri30,$teal20);}
.stButton>button:active{transform:translateY(0) scale(.985);}
div[data-baseweb="select"]>div,div[data-baseweb="input"],.stTextInput input,.stNumberInput input{
  background:$bg60!important;border-color:var(--line)!important;border-radius:11px!important;color:var(--text)!important;}
div[data-baseweb="select"]>div:hover{border-color:$pri55!important;}
[data-testid="stSlider"] [role="slider"]{background:var(--pri)!important;border-color:var(--pri)!important;}
[data-testid="stCheckbox"] svg{color:var(--pri);}
[data-testid="stMultiSelect"] span[data-baseweb="tag"]{background:$pri20!important;border:1px solid $pri42;border-radius:8px;}
[data-testid="stMultiSelect"] span[data-baseweb="tag"] span{color:var(--text)!important;}
[data-testid="stDataFrame"],[data-testid="stDataEditor"]{border:1px solid var(--line);border-radius:14px;overflow:hidden;}
[data-testid="stNotification"]{border-radius:13px;border:1px solid var(--line);background:$surf2_90;}
[data-testid="stExpander"]{border:1px solid var(--line);border-radius:14px;background:$surf55;}
[data-testid="stVerticalBlockBorderWrapper"]{border-color:var(--line)!important;border-radius:18px!important;
  background:$surf55;}
hr{border-color:var(--line);}
.ns-plate{border:1px solid var(--line);border-radius:14px;background:var(--surf);padding:.6rem .8rem;margin-bottom:.45rem;}
.ns-plate .nm{font-weight:600;font-size:.86rem;line-height:1.3;}
.ns-plate .mt{font-family:'JetBrains Mono',monospace;font-size:.69rem;color:var(--muted);margin-top:.18rem;}
.ns-dv{margin:.4rem 0;}
.ns-dv .row{display:flex;justify-content:space-between;gap:.6rem;font-size:.76rem;margin-bottom:.2rem;}
.ns-dv .row b{font-family:'JetBrains Mono',monospace;font-weight:500;}
.ns-track{height:9px;border-radius:99px;background:$bg80;border:1px solid var(--line);overflow:hidden;}
.ns-fill{height:100%;border-radius:99px;transition:width .5s cubic-bezier(.2,.8,.2,1);}
.ns-empty{text-align:center;padding:1.6rem 1rem;border:1px dashed var(--line);border-radius:16px;color:var(--muted);}
.ns-legend{display:flex;flex-wrap:wrap;gap:.55rem;font-size:.72rem;color:var(--muted);margin:.3rem 0 .1rem;}
.ns-legend i{width:9px;height:9px;border-radius:3px;display:inline-block;margin-right:.3rem;}
.ns-drawer{border:1px solid $pri26;border-radius:18px;padding:.9rem 1rem;background:linear-gradient(160deg,$surf2_90,$surf90);}
.ns-drawer h5{font-family:'Space Grotesk',sans-serif;margin:.1rem 0 .3rem;font-size:1.05rem;line-height:1.25;}
.ns-kv{display:flex;justify-content:space-between;font-size:.78rem;padding:.22rem 0;border-bottom:1px dashed $line80;}
.ns-kv b{font-family:'JetBrains Mono',monospace;font-weight:500;}
[data-testid="column"]:has(.ns-drawer){position:sticky;top:86px;align-self:flex-start;}
.ns-foot{margin-top:2.2rem;padding:1rem 0;border-top:1px solid var(--line);display:flex;flex-wrap:wrap;gap:.6rem;
  justify-content:space-between;font-size:.72rem;color:var(--muted);}
@media (max-width:820px){
  [data-testid="stMainBlockContainer"]{padding-left:.8rem;padding-right:.8rem;}
  .ns-hero{padding:1.05rem 1rem;border-radius:18px;}
  .ns-grid{grid-template-columns:repeat(auto-fit,minmax(138px,1fr));gap:.55rem;}
  .ns-card .v{font-size:1.28rem;}
  [data-testid="column"]:has(.ns-drawer){position:static;}
  [data-testid="stHorizontalBlock"]{flex-wrap:wrap;}
  [data-testid="stHorizontalBlock"]>[data-testid="column"]{min-width:min(100%,220px);}
}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important;}}
""")


CALM = """
[data-testid="stIconMaterial"]{font-family:'Material Symbols Rounded'!important;}
[data-testid="stAppViewContainer"]{background:var(--bg);}
[data-testid="stAppViewContainer"]::before,[data-testid="stAppViewContainer"]::after{display:none;}
[data-testid="stMainBlockContainer"]{max-width:1200px;padding-top:2.5rem;}
.ns-hero{background:none;border:0;border-bottom:1px solid var(--line);border-radius:0;box-shadow:none;padding:0 0 1rem;}
.ns-hero::after{display:none;}
.ns-title{font-size:2rem;background:none;-webkit-text-fill-color:var(--text);margin:0 0 .25rem;}
.ns-chips{margin-top:.7rem;}
.ns-chip{font-family:'Inter',sans-serif;font-size:.76rem;}
.ns-sec .bar,.ns-card .ico{display:none;}
.ns-sec h4{font-size:1.15rem;}
.ns-card{background:var(--surf);}
.ns-card:hover{transform:none;box-shadow:none;}
.ns-card .k{text-transform:none;letter-spacing:0;font-size:.8rem;}
.ns-note{font-size:.86rem;max-width:80ch;}
button:focus-visible{outline:2px solid var(--pri)!important;outline-offset:2px;}
"""


def inject_css(p, motion, compact):
    st.markdown("<style>" + CSS.safe_substitute(tokens(
        p, dict(pad=".55rem .8rem" if compact else ".9rem 1.1rem",
                motion="1" if motion else "0"))) + CALM + "</style>", unsafe_allow_html=True)
    st.markdown('<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/'
                'animate.css/4.1.1/animate.min.css">', unsafe_allow_html=True)


def section(title, tag=""):
    tag_html = ""  # tags hidden: they were course-day labels and decoration
    st.markdown(f'<div class="ns-sec"><span class="bar"></span><h4>{title}</h4>{tag_html}</div>',
                unsafe_allow_html=True)


def note(txt):
    st.markdown(f'<div class="ns-note">{txt}</div>', unsafe_allow_html=True)


def cards(items, rise=True):
    html = ['<div class="ns-grid">']
    for i, it in enumerate(items):
        cls = "ns-card ns-rise" if rise else "ns-card"
        html.append(
            f'<div class="{cls}" style="--tone:{it.get("tone","var(--text)")};--d:{i*55}ms">'
            f'<span class="ico">{it.get("icon","")}</span><div class="k">{it["k"]}</div>'
            f'<div class="v">{it["v"]}</div><div class="s">{it.get("s","")}</div></div>')
    html.append("</div>")
    st.markdown("".join(html), unsafe_allow_html=True)


# =====================================================================
#  2 · ANIMATED IFRADE BITS  (countUp.js · Lottie · drag-to-reorder)
# =====================================================================
IFRAME_CSS = Template("""
*{box-sizing:border-box;margin:0;padding:0;scrollbar-width:thin;scrollbar-color:$pri55 $surf70;}
::-webkit-scrollbar{width:9px;height:9px}
::-webkit-scrollbar-track{background:$surf70;border-radius:99px}
::-webkit-scrollbar-thumb{background:linear-gradient(180deg,$pri,$teal);border-radius:99px;border:2px solid $bg}
::-webkit-scrollbar-thumb:hover{background:linear-gradient(180deg,$amber,$carrot)}
body{background:transparent;font-family:'Inter',system-ui,'Segoe UI',sans-serif;color:$text;}
""")


def counters(p, items, height=112):
    data = json.dumps(items)
    html = Template("""
<style>$css
.wrap{display:flex;gap:10px;flex-wrap:wrap}
.c{position:relative;flex:1 1 150px;min-width:132px;border:1px solid $line;border-radius:16px;padding:11px 14px;
   background:linear-gradient(160deg,$surf2,$surf);overflow:hidden;opacity:0;
   animation:up .5s cubic-bezier(.2,.8,.2,1) forwards}
.c:before{content:'';position:absolute;left:0;top:0;bottom:0;width:3px;background:var(--t)}
.c .k{font-size:9.5px;letter-spacing:.15em;text-transform:uppercase;color:$muted}
.c .v{font-size:25px;font-weight:700;letter-spacing:-.03em;color:var(--t);margin:3px 0 1px;
   font-family:'Space Grotesk','Inter',sans-serif}
.c .s{font-size:10.5px;color:$muted}
.c .i{display:none}
@keyframes up{to{opacity:1}}
@media (prefers-reduced-motion:reduce){.c{animation:none;opacity:1;transform:none}}
</style>
<div class="wrap" id="w"></div>
<script src="https://cdn.jsdelivr.net/npm/vanilla-tilt@1.8.1/dist/vanilla-tilt.min.js"></script>
<script>
window.addEventListener('load',function(){if(window.VanillaTilt&&!matchMedia('(prefers-reduced-motion: reduce)').matches)
  VanillaTilt.init(document.querySelectorAll('.c'),{max:8,speed:400});});
</script>
<script>
var DATA=$data, started=false;
var w=document.getElementById('w');
DATA.forEach(function(d,i){
  var el=document.createElement('div');
  el.className='c'; el.style.setProperty('--t', d.tone);
  el.style.animationDelay=(i*70)+'ms';
  el.innerHTML='<span class="i">'+d.icon+'</span><div class="k">'+d.k+'</div>'+
               '<div class="v" id="n'+i+'">0</div><div class="s">'+d.s+'</div>';
  w.appendChild(el);
});
function fmt(v,dec){ return Number(v).toLocaleString(undefined,{minimumFractionDigits:dec,maximumFractionDigits:dec}); }
function fallback(){
  if(started) return; started=true;
  DATA.forEach(function(d,i){
    var el=document.getElementById('n'+i), t0=null, dur=1100;
    function step(ts){
      if(!t0) t0=ts;
      var k=Math.min((ts-t0)/dur,1), e=1-Math.pow(1-k,3);
      el.textContent=(d.prefix||'')+fmt(d.value*e,d.dec)+(d.suffix||'');
      if(k<1) requestAnimationFrame(step);
    }
    requestAnimationFrame(step);
  });
}
function boot(){
  if(started) return;
  try{
    if(!window.countUp||!window.countUp.CountUp){ fallback(); return; }
    started=true;
    DATA.forEach(function(d,i){
      var c=new window.countUp.CountUp('n'+i, d.value,
        {duration:1.4, decimalPlaces:d.dec, separator:',', prefix:d.prefix||'', suffix:d.suffix||''});
      if(!c.error) c.start(); else document.getElementById('n'+i).textContent=fmt(d.value,d.dec);
    });
  }catch(e){ started=false; fallback(); }
}
var s=document.createElement('script');
s.src='https://cdn.jsdelivr.net/npm/countup.js@2.8.0/dist/countUp.umd.js';
s.onload=boot; s.onerror=fallback;
document.head.appendChild(s);
setTimeout(fallback,1600);
</script>
""").safe_substitute(tokens(p, dict(css=IFRAME_CSS.safe_substitute(tokens(p)), data=data)))
    components.html(html, height=height, scrolling=False)


def ornament(p, height=190, key="orn"):
    """Lottie when available (streamlit-lottie + assets/*.json), else animated SVG."""
    files = sorted(ASSETS.glob("*.json")) if ASSETS.exists() else []
    if files:
        try:
            payload = json.loads(files[0].read_text(encoding="utf-8"))
            try:
                from streamlit_lottie import st_lottie
                st_lottie(payload, height=height, key=key)
                return
            except Exception:
                html = Template("""
<style>$css body{display:grid;place-items:center}</style><div id="l" style="width:100%;height:$hpx"></div>
<script src="https://cdn.jsdelivr.net/npm/lottie-web@5.12.2/build/player/lottie.min.js"></script>
<script>try{lottie.loadAnimation({container:document.getElementById('l'),renderer:'svg',loop:true,autoplay:true,animationData:$json});}catch(e){}</script>
""").safe_substitute(tokens(p, dict(css=IFRAME_CSS.safe_substitute(tokens(p)),
                                   hpx=f"{height}px", json=json.dumps(payload))))
                components.html(html, height=height, scrolling=False)
                return
        except Exception:
            pass
    html = Template("""
<style>$css body{display:grid;place-items:center;overflow:hidden}
svg{filter:drop-shadow(0 14px 26px $pri42)}
.spin{transform-origin:100px 100px;animation:spin 14s linear infinite}
.orb{transform-origin:100px 100px;animation:spin 9s linear infinite reverse}
.pulse{animation:pulse 2.6s ease-in-out infinite}
.steam{animation:steam 3.2s ease-in-out infinite}
.steam2{animation:steam 3.2s ease-in-out .6s infinite}
.steam3{animation:steam 3.2s ease-in-out 1.2s infinite}
@keyframes spin{to{transform:rotate(360deg)}}
@keyframes pulse{0%,100%{opacity:.55;transform:scale(1)}50%{opacity:1;transform:scale(1.04)}}
@keyframes steam{0%{opacity:0;transform:translateY(6px) scaleX(.8)}40%{opacity:.75}100%{opacity:0;transform:translateY(-22px) scaleX(1.25)}}
@media (prefers-reduced-motion:reduce){.spin,.orb,.pulse,.steam,.steam2,.steam3{animation:none}}
</style>
<svg width="188" height="188" viewBox="0 0 200 200">
  <defs>
    <linearGradient id="g1" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="$pri"/><stop offset="1" stop-color="$teal"/></linearGradient>
    <linearGradient id="g2" x1="0" y1="1" x2="1" y2="0">
      <stop offset="0" stop-color="$amber"/><stop offset="1" stop-color="$tomato"/></linearGradient>
  </defs>
  <circle cx="100" cy="100" r="74" fill="none" stroke="$line" stroke-width="1.5"/>
  <circle class="pulse" cx="100" cy="100" r="58" fill="$pri12" stroke="url(#g1)" stroke-width="2.5"/>
  <circle cx="100" cy="100" r="42" fill="none" stroke="$pri42" stroke-width="1" stroke-dasharray="4 7"/>
  <g class="steam" opacity=".7"><path d="M92 62 C86 52 98 48 92 38" stroke="$teal" stroke-width="3" fill="none" stroke-linecap="round"/></g>
  <g class="steam2" opacity=".7"><path d="M100 58 C94 48 106 44 100 34" stroke="$pri" stroke-width="3" fill="none" stroke-linecap="round"/></g>
  <g class="steam3" opacity=".7"><path d="M108 62 C102 52 114 48 108 38" stroke="$amber" stroke-width="3" fill="none" stroke-linecap="round"/></g>
  <path d="M62 104 h76 a38 38 0 0 1 -76 0 z" fill="url(#g1)" opacity=".92"/>
  <rect x="56" y="100" width="88" height="7" rx="3.5" fill="url(#g2)"/>
  <g class="orb">
    <circle cx="100" cy="26" r="7" fill="$tomato"/><circle cx="164" cy="132" r="6" fill="$amber"/>
    <circle cx="36" cy="132" r="6" fill="$blue"/><circle cx="100" cy="174" r="5" fill="$berry"/>
  </g>
  <g class="spin"><circle cx="100" cy="100" r="86" fill="none" stroke="$pri26" stroke-width="1" stroke-dasharray="2 12"/></g>
</svg>
""").safe_substitute(tokens(p, dict(css=IFRAME_CSS.safe_substitute(tokens(p)))))
    components.html(html, height=height, scrolling=False)


def drag_reorder(p, plate, sid):
    rows = json.dumps([{"id": it["uid"], "name": it["name"][:58],
                        "g": it["grams"], "group": it["group"]} for it in plate])
    html = Template("""
<style>$css
body{padding:2px 2px 6px}
.hint{font-size:11px;color:$muted;margin:0 0 7px;display:flex;justify-content:space-between;gap:8px;align-items:center}
.row{display:flex;align-items:center;gap:9px;border:1px solid $line;border-radius:12px;padding:8px 10px;margin-bottom:6px;
  background:linear-gradient(120deg,$surf2,$surf);cursor:grab;transition:border-color .18s,transform .18s,box-shadow .18s}
.row:hover{border-color:$pri50;transform:translateX(2px)}
.row.drag{opacity:.45;border-style:dashed}
.row.over{border-color:$amber;box-shadow:0 0 0 1px $amber50}
.h{color:$pri;font-size:14px;letter-spacing:-2px}
.n{flex:1;font-size:12.5px;font-weight:600;line-height:1.25}
.m{font-size:10px;color:$muted;font-family:'JetBrains Mono',monospace}
.pos{width:20px;height:20px;border-radius:7px;display:grid;place-items:center;font-size:10.5px;font-weight:700;
  background:$pri20;color:$pri;border:1px solid $pri42}
button{border-radius:10px;border:1px solid $pri42;background:linear-gradient(120deg,$pri18,$blue14);color:$text;
  font-weight:600;font-size:11.5px;padding:5px 11px;cursor:pointer;font-family:inherit}
button:disabled{opacity:.4;cursor:not-allowed}
button:not(:disabled):hover{border-color:$pri}
#st{font-size:10.5px;color:$muted}
</style>
<div class="hint"><span>↕ drag rows to reorder, then apply</span>
  <span><button id="ap" disabled>Apply order</button></span></div>
<div id="list"></div><div id="st"></div>
<script>
var ROWS=$rows, SID=$sidjson, order=ROWS.map(function(r){return r.id;}), list=document.getElementById('list');
var ap=document.getElementById('ap'), stx=document.getElementById('st'), dragId=null;
function render(){
  list.innerHTML='';
  order.forEach(function(id,i){
    var r=ROWS.filter(function(x){return x.id===id;})[0];
    var el=document.createElement('div');
    el.className='row'; el.draggable=true; el.dataset.id=id;
    el.innerHTML='<span class="h">⋮⋮</span><span class="pos">'+(i+1)+'</span>'+
      '<span class="n">'+r.name+'<div class="m">'+r.group+' · '+r.g+' g</div></span>';
    el.addEventListener('dragstart',function(e){dragId=id;el.classList.add('drag');
      try{e.dataTransfer.setData('text/plain',id);e.dataTransfer.effectAllowed='move';}catch(err){}});
    el.addEventListener('dragend',function(){el.classList.remove('drag');
      Array.prototype.forEach.call(list.children,function(c){c.classList.remove('over');});});
    el.addEventListener('dragover',function(e){e.preventDefault();el.classList.add('over');});
    el.addEventListener('dragleave',function(){el.classList.remove('over');});
    el.addEventListener('drop',function(e){
      e.preventDefault(); el.classList.remove('over');
      if(!dragId||dragId===id) return;
      var from=order.indexOf(dragId), to=order.indexOf(id);
      order.splice(from,1); order.splice(to,0,dragId);
      render(); ap.disabled=false; stx.textContent='Order changed — press Apply order.';
    });
    list.appendChild(el);
  });
}
ap.addEventListener('click',function(){
  try{
    var u=new URL(window.parent.location.href);
    u.searchParams.set('sid',SID); u.searchParams.set('reorder',order.join(','));
    window.parent.location.href=u.toString();
  }catch(err){
    stx.textContent='Drag sync unavailable here — use the ↑ ↓ buttons below.';
    ap.disabled=true;
  }
});
render();
</script>
""").safe_substitute(tokens(p, dict(css=IFRAME_CSS.safe_substitute(tokens(p)),
                                   rows=rows, sidjson=json.dumps(sid))))
    components.html(html, height=min(74 + len(plate) * 56, 430), scrolling=True)


# =====================================================================
#  3 · NUTRIENT REGISTRY  (canonical units · FDA daily values · kcal/g)
# =====================================================================
def N(label, unit, dv=None, group="Micro", factor=None, icon=""):
    return dict(label=label, unit=unit, dv=dv, group=group, factor=factor, icon=icon)


NUTRIENTS = {
    "calories": N("Energy", "kcal", 2000, "Energy", None, "🔥"),
    "protein": N("Protein", "g", 50, "Macro", 4, "🥩"),
    "carbohydrate": N("Carbohydrate", "g", 275, "Macro", 4, "🌾"),
    "total_fat": N("Total fat", "g", 78, "Macro", 9, "🥑"),
    "fiber": N("Dietary fiber", "g", 28, "Macro", 2, "🌿"),
    "sugars": N("Total sugars", "g", 50, "Macro", 4, "🍬"),
    "alcohol": N("Alcohol", "g", None, "Macro", 7, "🍷"),
    "starch": N("Starch", "g", None, "Sugar detail", 4),
    "fructose": N("Fructose", "g", None, "Sugar detail", 4),
    "glucose": N("Glucose", "g", None, "Sugar detail", 4),
    "sucrose": N("Sucrose", "g", None, "Sugar detail", 4),
    "lactose": N("Lactose", "g", None, "Sugar detail", 4),
    "maltose": N("Maltose", "g", None, "Sugar detail", 4),
    "galactose": N("Galactose", "g", None, "Sugar detail", 4),
    "saturated_fat": N("Saturated fat", "g", 20, "Fat detail", 9),
    "monounsaturated_fat": N("Monounsaturated fat", "g", None, "Fat detail", 9),
    "polyunsaturated_fat": N("Polyunsaturated fat", "g", None, "Fat detail", 9),
    "cholesterol": N("Cholesterol", "mg", 300, "Fat detail"),
    "water": N("Water", "g", None, "Proximate", None, "💧"),
    "ash": N("Ash", "g", None, "Proximate"),
    "sodium": N("Sodium", "mg", 2300, "Mineral", None, "🧂"),
    "potassium": N("Potassium", "mg", 4700, "Mineral"),
    "calcium": N("Calcium", "mg", 1300, "Mineral", None, "🦴"),
    "iron": N("Iron", "mg", 18, "Mineral"),
    "magnesium": N("Magnesium", "mg", 420, "Mineral"),
    "zinc": N("Zinc", "mg", 11, "Mineral"),
    "phosphorus": N("Phosphorus", "mg", 1250, "Mineral"),
    "copper": N("Copper", "mg", 0.9, "Mineral"),
    "manganese": N("Manganese", "mg", 2.3, "Mineral"),
    "selenium": N("Selenium", "mcg", 55, "Mineral"),
    "vitamin_a": N("Vitamin A", "IU", 5000, "Vitamin"),
    "vitamin_a_rae": N("Vitamin A (RAE)", "mcg", 900, "Vitamin"),
    "vitamin_c": N("Vitamin C", "mg", 90, "Vitamin", None, "🍊"),
    "vitamin_d": N("Vitamin D", "IU", 800, "Vitamin"),
    "vitamin_e": N("Vitamin E", "mg", 15, "Vitamin"),
    "vitamin_k": N("Vitamin K", "mcg", 120, "Vitamin"),
    "vitamin_b6": N("Vitamin B6", "mg", 1.7, "Vitamin"),
    "vitamin_b12": N("Vitamin B12", "mcg", 2.4, "Vitamin"),
    "thiamin": N("Thiamin (B1)", "mg", 1.2, "Vitamin"),
    "riboflavin": N("Riboflavin (B2)", "mg", 1.3, "Vitamin"),
    "niacin": N("Niacin (B3)", "mg", 16, "Vitamin"),
    "folate": N("Folate", "mcg", 400, "Vitamin"),
    "pantothenic_acid": N("Pantothenic acid", "mg", 5, "Vitamin"),
    "choline": N("Choline", "mg", 550, "Vitamin"),
    "carotene_beta": N("Beta-carotene", "mcg", None, "Carotenoid"),
    "carotene_alpha": N("Alpha-carotene", "mcg", None, "Carotenoid"),
    "cryptoxanthin": N("Cryptoxanthin", "mcg", None, "Carotenoid"),
    "lycopene": N("Lycopene", "mcg", None, "Carotenoid", None, "🍅"),
    "lutein_zeaxanthin": N("Lutein + zeaxanthin", "mcg", None, "Carotenoid"),
    "caffeine": N("Caffeine", "mg", None, "Other"),
    "theobromine": N("Theobromine", "mg", None, "Other"),
    "total_fat_label": N("Total fat (label)", "g", None, "Label"),
    "saturated_fat_label": N("Saturated fat (label)", "g", None, "Label"),
    "cholesterol_label": N("Cholesterol (label)", "mg", None, "Label"),
}
META = {"name", "serving_size", "record_id", "food_group"}
ALIASES = {
    "name": ["name", "food", "food_item", "item", "description", "product", "shrt_desc"],
    "serving_size": ["serving_size", "serving", "portion", "measure"],
    "record_id": ["id", "record_id", "fdc_id", "ndb_no", "index", "unnamed_0"],
    "food_group": ["food_group", "group", "category", "class", "type"],
    "calories": ["calories", "calorie", "energy", "energy_kcal", "kcal"],
    "protein": ["protein"], "carbohydrate": ["carbohydrate", "carbs", "total_carbohydrate"],
    "total_fat": ["total_fat", "fat", "total_lipid_fat"], "fiber": ["fiber", "dietary_fiber", "fibre"],
    "sugars": ["sugars", "sugar", "total_sugars"], "sodium": ["sodium"],
    "cholesterol": ["cholesterol"], "saturated_fat": ["saturated_fat", "saturated_fatty_acids"],
    "potassium": ["potassium"], "calcium": ["calcium"], "iron": ["iron"],
    "vitamin_c": ["vitamin_c", "ascorbic_acid"], "vitamin_a": ["vitamin_a"],
    "vitamin_d": ["vitamin_d"], "vitamin_e": ["vitamin_e"], "vitamin_k": ["vitamin_k"],
    "vitamin_b12": ["vitamin_b12"], "vitamin_b6": ["vitamin_b6"], "water": ["water"], "ash": ["ash"],
    "alcohol": ["alcohol", "alcohol_ethyl"], "caffeine": ["caffeine"], "theobromine": ["theobromine"],
    "magnesium": ["magnesium"], "zinc": ["zinc"], "phosphorus": ["phosphorus"], "copper": ["copper"],
    "manganese": ["manganese"], "selenium": ["selenium"], "folate": ["folate"], "choline": ["choline"],
    "niacin": ["niacin"], "thiamin": ["thiamin"], "riboflavin": ["riboflavin"],
    "monounsaturated_fat": ["monounsaturated_fat"], "polyunsaturated_fat": ["polyunsaturated_fat"],
}
# 0-based positional schema for the headerless 78-column USDA-derived export.
# "high" entries are confirmed at runtime by the Atwater and mass-balance checks.
USDA78 = {
    0: ("record_id", "high"), 1: ("name", "high"), 2: ("serving_size", "high"),
    3: ("calories", "high"), 4: ("total_fat_label", "high"), 5: ("saturated_fat_label", "high"),
    6: ("cholesterol_label", "high"), 7: ("sodium", "high"), 8: ("choline", "medium"),
    9: ("folate", "medium"), 10: ("vitamin_b12", "medium"), 11: ("niacin", "medium"),
    12: ("pantothenic_acid", "medium"), 13: ("riboflavin", "medium"), 14: ("thiamin", "medium"),
    15: ("vitamin_a", "high"), 16: ("vitamin_a_rae", "medium"),
    18: ("carotene_beta", "medium"), 19: ("carotene_alpha", "medium"),
    20: ("cryptoxanthin", "medium"), 21: ("lycopene", "medium"),
    22: ("lutein_zeaxanthin", "medium"), 23: ("vitamin_b6", "medium"),
    24: ("vitamin_c", "high"), 25: ("vitamin_d", "medium"), 26: ("vitamin_e", "medium"),
    28: ("vitamin_k", "medium"), 29: ("calcium", "high"), 30: ("copper", "medium"),
    31: ("iron", "high"), 32: ("magnesium", "medium"), 33: ("manganese", "medium"),
    34: ("phosphorus", "medium"), 35: ("potassium", "high"), 36: ("selenium", "medium"),
    37: ("zinc", "medium"), 38: ("protein", "high"),
    58: ("carbohydrate", "high"), 59: ("fiber", "high"), 60: ("sugars", "high"),
    61: ("fructose", "medium"), 62: ("galactose", "medium"), 63: ("glucose", "medium"),
    64: ("lactose", "medium"), 65: ("maltose", "medium"), 66: ("sucrose", "medium"),
    67: ("starch", "medium"), 68: ("total_fat", "high"), 69: ("saturated_fat", "high"),
    70: ("monounsaturated_fat", "high"), 71: ("polyunsaturated_fat", "high"),
    72: ("cholesterol", "high"), 73: ("alcohol", "high"), 74: ("ash", "high"),
    75: ("caffeine", "medium"), 76: ("theobromine", "medium"), 77: ("water", "high"),
}
UNIT_MAP = {"g": "g", "mg": "mg", "mcg": "mcg", "µg": "mcg", "μg": "mcg", "ug": "mcg",
            "kg": "kg", "iu": "IU", "kcal": "kcal", "kj": "kJ", "ml": "mL", "l": "L",
            "oz": "oz", "%": "%"}
TO_G = {"g": 1.0, "mg": 1e-3, "mcg": 1e-6, "kg": 1e3}
TO_MG = {"g": 1e3, "mg": 1.0, "mcg": 1e-3, "kg": 1e6}
TO_MCG = {"g": 1e6, "mg": 1e3, "mcg": 1.0, "kg": 1e9}
GROUP_RULES = [
    ("Fast Food", r"^(mcdonald|burger king|wendy|kfc|pizza hut|domino|denny|taco bell|subway|arby|chick-fil-a|papa john|little caesar|panda express|olive garden|white castle|jack in the box)|^fast food"),
    ("Restaurant", r"^restaurant"),
    ("Soups & Sauces", r"soup|broth|bouillon|gravy|sauce|salsa|ketchup|mayonnaise|marinade|chowder|bisque|dressing|\bdip\b"),
    ("Sweets & Snacks", r"candy|chocolate|cookie|cake|donut|doughnut|pastry|\bpie\b|dessert|pudding|brownie|fudge|caramel|toffee|marshmallow|frosting|snack|chips|popcorn|pretzel|syrup|\bjam\b|jelly|honey|\bsugar\b|macaroon"),
    ("Legumes & Nuts", r"bean|lentil|chickpea|\bpea\b|\bpeas\b|soy|tofu|tempeh|edamame|peanut|almond|cashew|walnut|pistachio|pecan|hazelnut|macadamia|\bnuts?\b|seed|hummus"),
    ("Dairy & Eggs", r"milk|cheese|yogurt|yoghurt|butter|cream|\begg\b|eggs|paneer|curd|ghee|whey|kefir|custard|ricotta|mozzarella"),
    ("Fish & Seafood", r"\bfish\b|salmon|tuna|\bcod\b|tilapia|sardine|mackerel|shrimp|prawn|crab|lobster|oyster|mussel|clam|scallop|anchovy|halibut|trout|catfish|squid|octopus|sturgeon"),
    ("Meat & Poultry", r"beef|pork|lamb|chicken|turkey|duck|veal|bacon|\bham\b|sausage|salami|pepperoni|meatball|steak|brisket|mutton|goat|liver|bologna|pastrami|\bmeat\b|capons"),
    ("Fruits", r"apple|banana|orange|mango|grape|berr|melon|pineapple|papaya|peach|\bpear\b|pears|plum|cherry|apricot|kiwi|lemon|lime|\bfig\b|\bdate\b|raisin|cranberr|pomegranate|guava|avocado|fruit|citrus|tangerine|grapefruit|quince|prickly|oheloberr"),
    ("Vegetables", r"spinach|broccoli|carrot|potato|tomato|onion|cucumber|cabbage|cauliflower|lettuce|kale|pepper|eggplant|zucchini|squash|beet|radish|celery|mushroom|\bcorn\b|asparagus|artichoke|okra|turnip|pumpkin|vegetable|greens|sprout|leek|\byam\b|taro|pickle"),
    ("Grains & Bakery", r"rice|wheat|bread|\boat\b|oats|barley|quinoa|pasta|noodle|flour|cereal|millet|\brye\b|bagel|muffin|tortilla|cracker|biscuit|croissant|waffle|pancake|cornmeal|semolina|couscous|granola|dough|chapati|roti"),
    ("Fats & Oils", r"\boil\b|lard|shortening|margarine|tallow|drippings|\bfat\b"),
    ("Beverages", r"juice|soda|cola|drink|beverage|coffee|\btea\b|water|beer|wine|\bale\b|liquor|liqueur|spirits|smoothie|shake|lemonade|cider|kombucha|cocktail|espresso|latte"),
    ("Spices & Herbs", r"spice|\bsalt\b|herb|basil|oregano|cinnamon|turmeric|cumin|coriander|paprika|vanilla|yeast|seasoning|vinegar|ginger|baking|savory"),
]
GROUP_RX = [(g, re.compile(p)) for g, p in GROUP_RULES]
GROUP_ICONS = {"Fast Food": "🍔", "Restaurant": "🍽️", "Soups & Sauces": "🍲", "Sweets & Snacks": "🍫",
               "Legumes & Nuts": "🥜", "Dairy & Eggs": "🥛", "Fish & Seafood": "🐟", "Meat & Poultry": "🍗",
               "Fruits": "🍎", "Vegetables": "🥦", "Grains & Bakery": "🍞", "Fats & Oils": "🫒",
               "Beverages": "🥤", "Spices & Herbs": "🌶️", "Prepared & Mixed": "🍱", "Other": "🍽️"}
KNOWN_BRANDS = ["MCDONALD'S", "BURGER KING", "WENDY'S", "KFC", "PIZZA HUT", "TACO BELL", "DENNY'S",
                "PREGO", "PACE", "CLASSICO", "KRAFT", "ENSURE", "DIGIORNO", "MOTHER'S", "OPEN PIT",
                "BULL'S-EYE", "KC MASTERPIECE", "CAMPBELL'S", "ABBOTT", "SUBWAY", "ARBY'S"]


# =====================================================================
#  4 · DATA LAYER  (Day 5 load · Day 6 clean)
# =====================================================================
def slug(t):
    s = re.sub(r"[^a-z0-9]+", "_", str(t).strip().lower())
    return re.sub(r"_+", "_", s).strip("_") or "col"


def dedupe(names):
    seen, out = {}, []
    for n in names:
        if n in seen:
            seen[n] += 1
            out.append(f"{n}_{seen[n]}")
        else:
            seen[n] = 0
            out.append(n)
    return out


NUM_RX = r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*([A-Za-zµμ%]*)"


@st.cache_data(show_spinner=False)
def read_raw(path_str, mtime):
    df = pd.read_csv(path_str, header=None, dtype=str, keep_default_na=False,
                     na_values=[""], engine="python", on_bad_lines="skip")
    row = df.iloc[0].fillna("").astype(str)
    numeric_like = sum(bool(re.fullmatch(r"\s*[-+]?\d[\d,]*\.?\d*\s*[A-Za-zµμ%]{0,4}\s*", v)) for v in row)
    return df, bool(numeric_like < max(2, int(0.15 * len(row))))


def parse_measure(s):
    txt = s.astype("string").str.strip().str.replace(",", "", regex=False)
    ext = txt.str.extract(NUM_RX, expand=True)
    num = pd.to_numeric(ext[0], errors="coerce")
    unit = ext[1].astype("string").str.lower().map(UNIT_MAP)
    return num, unit


def to_canonical(values, units, canonical):
    if canonical not in ("g", "mg", "mcg"):
        return values
    table = {"g": TO_G, "mg": TO_MG, "mcg": TO_MCG}[canonical]
    return values * units.map(table).astype("float").fillna(1.0)


def alias_map(cols):
    out = {}
    for col in cols:
        c = slug(col)
        hit = None
        for key, names in ALIASES.items():
            if c in [slug(n) for n in names]:
                hit = key
                break
        if hit is None:
            for key, names in ALIASES.items():
                if key in NUTRIENTS and any(slug(n) in c for n in names):
                    hit = key
                    break
        out[col] = hit
    return out


def classify_group(name):
    low = str(name).lower()
    for label, rx in GROUP_RX:
        if rx.search(low):
            return label
    return "Prepared & Mixed" if re.match(r"^[A-Z0-9'&\.\s]{3,},", str(name)) else "Other"


def detect_brand(name):
    up = str(name).upper()
    for b in KNOWN_BRANDS:
        if up.startswith(b) or (", " + b) in up:
            return b.title()
    head = str(name).split(",")[0]
    words = head.split()
    if words and len(words[0]) >= 3 and words[0].isupper():
        return head if all(w.isupper() for w in words) else words[0]
    return "—"


def serving_grams(text):
    m = re.search(NUM_RX, str(text))
    if not m:
        return 100.0
    try:
        val = float(m.group(1))
    except (TypeError, ValueError):
        return 100.0
    unit = UNIT_MAP.get((m.group(2) or "g").lower(), "g")
    if unit == "kg":
        return val * 1000
    if unit == "oz":
        return val * 28.3495
    if unit in ("mL", "L"):
        return val * (1000 if unit == "L" else 1)
    if unit in ("mg", "mcg"):
        return val / (1000 if unit == "mg" else 1e6)
    return val if val > 0 else 100.0


@st.cache_data(show_spinner="Parsing food composition table…")
def build_dataset(path_str, mtime, overrides_json, opts_json):
    overrides, opts = json.loads(overrides_json), json.loads(opts_json)
    raw, has_header = read_raw(path_str, mtime)
    df = raw.copy()
    if has_header:
        cols = dedupe([slug(c) for c in df.iloc[0].tolist()])
        df = df.iloc[1:].reset_index(drop=True)
        df.columns = cols
        mapping = alias_map(cols)
        # Explicit fixes: prefer measured fat columns over rounded label ones,
        # and accept the source file's misspellings.
        fixes = {"fat": "total_fat", "saturated_fatty_acids": "saturated_fat",
                 "monounsaturated_fatty_acids": "monounsaturated_fat",
                 "polyunsaturated_fatty_acids": "polyunsaturated_fat",
                 "fatty_acids_total_trans": None, "irom": "iron", "zink": "zinc",
                 "phosphorous": "phosphorus", "lucopene": "lycopene",
                 "cryptoxanthin_beta": "cryptoxanthin"}
        fixes.update({k: k for k in ("vitamin_a_rae", "carotene_alpha", "carotene_beta",
                                     "lutein_zeaxanthin", "pantothenic_acid")})
        if "fat" in cols:
            fixes["total_fat"] = None
        if "saturated_fatty_acids" in cols:
            fixes["saturated_fat"] = None
        mapping.update({k: v for k, v in fixes.items() if k in cols})
        conf = {c: ("high" if mapping[c] else "none") for c in cols}
    else:
        cols = [f"c{i:02d}" for i in range(df.shape[1])]
        df.columns = cols
        mapping, conf = {}, {}
        for i, c in enumerate(cols):
            if len(cols) == 78 and i in USDA78:
                mapping[c], conf[c] = USDA78[i]
            else:
                mapping[c], conf[c] = None, "none"
        if len(cols) >= 3 and not mapping.get(cols[1]):
            mapping[cols[1]], conf[cols[1]] = "name", "medium"
    for c, ident in overrides.items():
        if c in df.columns:
            mapping[c] = ident or None
            conf[c] = "manual" if ident else "none"

    parsed, units, taken = {}, {}, set()
    for c in df.columns:
        num, unit = parse_measure(df[c])
        parsed[c], units[c] = num, unit
        ident = mapping.get(c)
        if ident and ident in taken:
            mapping[c], conf[c] = None, "duplicate"
        elif ident:
            taken.add(ident)
    num_df = pd.DataFrame(parsed)

    name_col = next((c for c in df.columns if mapping.get(c) == "name"), None)
    if name_col is None:
        name_col = df.columns[1] if df.shape[1] > 1 else df.columns[0]
        mapping[name_col] = "name"
    foods = pd.DataFrame(index=df.index)
    foods["name"] = (df[name_col].astype(str).str.strip()
                     .str.replace(r"\s+", " ", regex=True).replace({"nan": "Unknown", "": "Unknown"}))
    srv = next((c for c in df.columns if mapping.get(c) == "serving_size"), None)
    foods["serving_size"] = df[srv].astype(str) if srv else "100 g"
    foods["serving_g"] = foods["serving_size"].map(serving_grams).clip(lower=1.0)
    rid = next((c for c in df.columns if mapping.get(c) == "record_id"), None)
    foods["record_id"] = num_df[rid] if rid else np.arange(len(df), dtype=float)

    nutrient_cols = []
    for c in df.columns:
        ident = mapping.get(c)
        if not ident or ident in META or ident not in NUTRIENTS:
            continue
        foods[ident] = to_canonical(num_df[c], units[c], NUTRIENTS[ident]["unit"])
        nutrient_cols.append(ident)
    if not nutrient_cols:
        return None

    foods = foods.replace([np.inf, -np.inf], np.nan)
    foods = foods[foods["name"].str.len() > 0].reset_index(drop=True)
    raw_rows = int(raw.shape[0] - (1 if has_header else 0))
    missing_before = int(foods[nutrient_cols].isna().sum().sum())

    dupes = 0
    if opts["dupes"]:
        before = len(foods)
        foods = foods.drop_duplicates(subset=["name"] + nutrient_cols, keep="first")
        dupes = before - len(foods)

    core = [c for c in ("calories", "protein", "carbohydrate", "total_fat") if c in nutrient_cols]
    dropped_core = 0
    if core:
        before = len(foods)
        foods = foods.dropna(subset=core)
        dropped_core = before - len(foods)

    strategy = opts["strategy"]
    if strategy != "leave":
        for c in nutrient_cols:
            if not foods[c].isna().any():
                continue
            if strategy == "zero" or not foods[c].notna().any():
                fill = 0.0
            elif strategy == "median":
                fill = float(foods[c].median())
            else:
                fill = float(foods[c].mean())
            foods[c] = foods[c].fillna(fill)
    foods = foods.reset_index(drop=True)
    for c in nutrient_cols:
        foods[c] = pd.to_numeric(foods[c], errors="coerce").clip(lower=0)

    grp = next((c for c in df.columns if mapping.get(c) == "food_group"), None)
    if grp:
        foods["food_group"] = df[grp].astype(str).str.strip().str.title().reindex(foods.index).fillna("Other")
    else:
        foods["food_group"] = foods["name"].map(classify_group)
    foods["brand"] = foods["name"].map(detect_brand)
    foods["is_branded"] = foods["brand"].ne("—")

    if all(c in foods for c in ("protein", "carbohydrate", "total_fat", "calories")):
        alc = foods["alcohol"] if "alcohol" in foods else pd.Series(0.0, index=foods.index)
        foods["atwater_kcal"] = (4 * foods["protein"] + 4 * foods["carbohydrate"]
                                 + 9 * foods["total_fat"] + 7 * alc.fillna(0))
        foods["atwater_delta"] = foods["calories"] - foods["atwater_kcal"]
    prox = [c for c in ("total_fat", "carbohydrate", "protein", "water", "ash") if c in foods]
    if len(prox) >= 4 and "water" in prox:
        extra = foods["alcohol"].fillna(0) if "alcohol" in foods else 0
        total = foods[prox].sum(axis=1) + extra
        foods["mass_sum"] = total.where(foods[prox].notna().all(axis=1))
    else:
        foods["mass_sum"] = np.nan

    flag = pd.Series(False, index=foods.index)
    if "calories" in foods and len(foods) > 8:
        q1, q3 = foods["calories"].quantile([.25, .75])
        iqr = float(q3 - q1)
        k = float(opts["iqr"])
        flag = (foods["calories"] < q1 - k * iqr) | (foods["calories"] > q3 + k * iqr)
    foods["is_outlier"] = flag
    if opts["drop_outliers"]:
        foods = foods[~foods["is_outlier"]].reset_index(drop=True)

    rows = []
    for c in df.columns:
        ident = mapping.get(c)
        rows.append({
            "column": c,
            "identify_as": ident or "— unlabelled —",
            "nutrient": NUTRIENTS[ident]["label"] if ident in NUTRIENTS else ("metadata" if ident in META else "—"),
            "unit": NUTRIENTS[ident]["unit"] if ident in NUTRIENTS else "—",
            "confidence": conf.get(c, "none"),
            "missing_%": round(float(num_df[c].isna().mean() * 100), 1),
            "nonzero_%": round(float((num_df[c].fillna(0) != 0).mean() * 100), 1),
            "median": round(float(num_df[c].median()), 3) if num_df[c].notna().any() else np.nan,
            "sample": str(df[c].dropna().iloc[0])[:30] if df[c].notna().any() else "—",
        })
    report = dict(raw_rows=raw_rows, raw_cols=int(raw.shape[1]), has_header=has_header,
                  missing_before=missing_before,
                  missing_after=int(foods[nutrient_cols].isna().sum().sum()),
                  dupes=int(dupes), dropped_core=int(dropped_core), labelled=len(nutrient_cols),
                  unlabelled=sum(1 for r in rows if r["identify_as"] == "— unlabelled —"),
                  outliers=int(flag.sum()))
    return dict(foods=foods, nutrients=nutrient_cols, schema=pd.DataFrame(rows), report=report,
                unlabelled=[r["column"] for r in rows if r["identify_as"] == "— unlabelled —"],
                numeric_unlabelled=num_df)


# =====================================================================
#  5 · SIDEBAR: SOURCE
# =====================================================================
P_EARLY = PALETTES[ctl("palette", "Chlorophyll")]
with st.sidebar:
    st.markdown("""
<div class="ns-brandline" style="margin-bottom:.2rem">
  <div class="ns-mark"><svg width="20" height="20" viewBox="0 0 24 24" fill="none">
    <path d="M12 21c-4.5-2.2-7-6-7-10.2C5 6.5 8 3.6 12 3c4 .6 7 3.5 7 7.8C19 15 16.5 18.8 12 21Z" fill="currentColor" opacity=".9"/>
    <path d="M12 20V7.5M12 12l3.2-3.2M12 15l-3.2-3.2" stroke="#0A110E" stroke-width="1.5" stroke-linecap="round"/>
  </svg></div><div><div class="ns-word">Nutri<span>Scope</span></div>
  <div style="font-size:.58rem;letter-spacing:.18em;color:#8CA99A">WORKSPACE</div></div></div>
""", unsafe_allow_html=True)
    csv_files = sorted([p for p in BASE_DIR.rglob("*.csv") if p.is_file()],
                       key=lambda p: (-p.stat().st_size, p.name))
    if not csv_files:
        st.error("No CSV found. Place a nutrition CSV beside app.py, then reload.")
        st.stop()
    st.markdown("### Data source")
    src = st.selectbox("Dataset file", csv_files,
                       format_func=lambda p: f"{p.name} · {p.stat().st_size/1024:.0f} KB", key="src")
    st.caption(f"{len(csv_files)} CSV file(s) discovered automatically.")

# =====================================================================
#  6 · CONTROL DESK  (permanently visible, live)
# =====================================================================
hero_col, art_col = st.columns([4, 1])
hero_slot, art_slot = hero_col.empty(), art_col.empty()
with st.expander("Display and data settings", expanded=False):
    d1, d2, d3, d4, d5 = st.columns(5)
    with d1:
        basis = st.selectbox("Report values per", ["100 g", "labelled serving", "custom grams"],
                             index=["100 g", "labelled serving", "custom grams"].index(ctl("basis", "100 g")),
                             key="d_basis")
    with d2:
        custom_g = st.slider("Custom portion (g)", 10, 1000, int(ctl("custom_g", 150)), 5,
                             key="d_grams", disabled=(basis != "custom grams"))
    with d3:
        eunit = st.radio("Energy unit", ["kcal", "kJ"], horizontal=True,
                         index=0 if ctl("eunit", "kcal") == "kcal" else 1, key="d_eunit")
    with d4:
        palette_name = st.selectbox("Palette", list(PALETTES.keys()),
                                    index=list(PALETTES.keys()).index(ctl("palette", "Chlorophyll")),
                                    key="d_pal")
    with d5:
        compact = toggle("Compact", ctl("compact", False), key="d_compact")

    d6, d7, d8, d9, d10 = st.columns(5)
    with d6:
        chart_h = st.slider("Chart height", 260, 620, int(ctl("chart_h", 380)), 20, key="d_charth")
    with d7:
        motion = toggle("Motion", ctl("motion", True), key="d_motion")
    with d8:
        strategy = st.selectbox("Blank nutrient cells", ["zero", "median", "mean", "leave"],
                                index=["zero", "median", "mean", "leave"].index(ctl("strategy", "zero")),
                                key="d_strategy",
                                help="USDA blanks mean 'not measured'. Zero treats them as not detected; "
                                     "median/mean impute; leave keeps gaps. Energy and macros are never "
                                     "imputed — incomplete core records are dropped instead.")
    with d9:
        dupes = toggle("De-duplicate", ctl("dupes", True), key="d_dupes")
    with d10:
        iqr_k = st.slider("Energy fence · IQR ×", 1.0, 4.0, float(ctl("iqr", 1.5)), 0.1, key="d_iqr")

    d11, d12, d13 = st.columns(3)
    with d11:
        drop_out = toggle("Exclude energy extremes", ctl("drop_out", False), key="d_dropout")
    with d12:
        show_unlabelled = toggle("Expose unlabelled fields", ctl("show_un", False), key="d_showun")
    with d13:
        anim_style = st.selectbox("Entrance style", ["Rise", "Animate.css", "Off"],
                                  index=["Rise", "Animate.css", "Off"].index(ctl("entrance", "Rise")),
                                  key="d_entrance")
    b1, b2, b3 = st.columns(3)
    reset_btn = b1.button("↺ Reset", key="d_reset", help="Restore controls and re-seed the plate")
    rand_btn = b2.button("🎲 Random plate", key="d_rand")
    clear_btn = b3.button("🗑 Clear plate", key="d_clear")

WS["ctl"].update(dict(basis=basis, custom_g=custom_g, eunit=eunit, palette=palette_name,
                      compact=compact, chart_h=chart_h, motion=motion, strategy=strategy,
                      dupes=dupes, iqr=iqr_k, drop_out=drop_out, show_un=show_unlabelled,
                      entrance=anim_style))
if reset_btn:
    WS["ctl"] = {}
    WS["plate"], WS["views"], WS["undo"], WS["picked"] = [], {}, [], []
    WS["seeded"] = False
    bump()
    for k in list(st.session_state.keys()):
        if k.startswith("d_") or k.startswith("f_"):
            del st.session_state[k]
    toast("Workspace reset", "↺")
    rerun()

P = PALETTES[palette_name]
inject_css(P, motion, compact)
CHART = [P["pri"], P["amber"], P["tomato"], P["blue"], P["berry"], P["carrot"], P["teal"], P["violet"]]
pio.templates["nutriscope"] = go.layout.Template(layout=go.Layout(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color=P["text"], family="Inter, system-ui, sans-serif", size=12), colorway=CHART,
    title=dict(font=dict(size=15, color=P["text"]), x=.01, xanchor="left"),
    xaxis=dict(gridcolor=rgba(P["line"], .85), zerolinecolor=P["line"], linecolor=P["line"],
               title_font=dict(color=P["muted"]), tickfont=dict(color=P["muted"])),
    yaxis=dict(gridcolor=rgba(P["line"], .85), zerolinecolor=P["line"], linecolor=P["line"],
               title_font=dict(color=P["muted"]), tickfont=dict(color=P["muted"])),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=P["muted"])),
    margin=dict(l=12, r=16, t=52, b=12),
    hoverlabel=dict(bgcolor=P["surf2"], bordercolor=P["pri"], font=dict(color=P["text"])),
    coloraxis=dict(colorbar=dict(tickfont=dict(color=P["muted"]), outlinewidth=0))))
px.defaults.template = "nutriscope"
px.defaults.color_discrete_sequence = CHART

EFAC = 1.0 if eunit == "kcal" else 4.184
EU = eunit
EDV = 2000 * EFAC
opts = dict(dupes=dupes, strategy=strategy, drop_outliers=drop_out, iqr=iqr_k)
bundle = build_dataset(str(src), src.stat().st_mtime,
                       json.dumps(WS.get("overrides", {}), sort_keys=True),
                       json.dumps(opts, sort_keys=True))
if bundle is None:
    st.error("No nutrient columns could be identified. Open **Data & Schema** to map them.")
    st.stop()

FOODS = bundle["foods"].copy()
NCOLS = list(bundle["nutrients"])
REPORT, SCHEMA = bundle["report"], bundle["schema"]
if EFAC != 1.0:
    for c in ("calories", "atwater_kcal", "atwater_delta"):
        if c in FOODS:
            FOODS[c] = FOODS[c] * EFAC
CAL = "calories" if "calories" in FOODS else None
MACROS = [c for c in ("protein", "carbohydrate", "total_fat") if c in FOODS]
RISE = anim_style == "Rise" and motion
ANIM = anim_style == "Animate.css" and motion


def pretty(c):
    if c == "calories":
        return "Energy"
    return NUTRIENTS[c]["label"] if c in NUTRIENTS else c.replace("_", " ").title()


def unit_of(c):
    if c == "calories":
        return EU
    return NUTRIENTS[c]["unit"] if c in NUTRIENTS else ""


def dv_of(c):
    if c == "calories":
        return EDV
    return NUTRIENTS[c]["dv"] if c in NUTRIENTS else None


def efmt(v):
    return "—" if v is None or not np.isfinite(v) else f"{v:,.0f} {EU}"


def bounds(series):
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return 0.0, 1.0, 0.0
    lo, hi = float(s.min()), float(s.max())
    if hi <= lo:
        hi = lo + 1.0
    return lo, hi, min(max(float(s.median()), lo), hi)


def portion_factor(row):
    if basis == "100 g":
        return 1.0
    if basis == "labelled serving":
        return float(row["serving_g"]) / 100.0
    return custom_g / 100.0


PORTION_LABEL = {"100 g": "per 100 g", "labelled serving": "per labelled serving",
                 "custom grams": f"per {custom_g} g"}[basis]


def fx(cls):
    return f"{cls} animate__animated animate__fadeInUp" if ANIM else ("ns-card ns-rise" if RISE and cls == "ns-card" else cls)


# ---- plate helpers -------------------------------------------------
def add_food(row, grams, quiet=False):
    per100 = {c: (float(row[c]) / EFAC if c == "calories" else float(row[c]))
              if pd.notna(row[c]) else 0.0 for c in NCOLS}
    WS["plate"].append(dict(uid=uuid.uuid4().hex[:10], name=str(row["name"]),
                            group=str(row["food_group"]), grams=float(grams), per100=per100))
    bump()
    if not quiet:
        WS["celebrate"] = WS.get("celebrate", 0) + 1
        toast(f"Added {grams:.0f} g · {str(row['name'])[:34]}", "🍽️")


def seed_plate():
    slots = [(["Bananas, raw", "Banana"], 120), (["Egg, fresh, raw, whole", "Egg"], 100),
             (["Bread, commercially prepared, whole-wheat", "Bread"], 60),
             (["Milk, with added vitamin D, 3.25% milkfat, whole", "Milk"], 200),
             (["Yogurt, whole milk, plain, Greek", "Yogurt"], 150)]
    for queries, g in slots:
        hit = None
        for q in queries:
            m = FOODS[FOODS["name"].str.contains(q, case=False, regex=False, na=False)]
            if len(m):
                hit = m.iloc[0]
                break
        if hit is None and len(FOODS):
            hit = FOODS.iloc[len(WS["plate"]) % len(FOODS)]
        if hit is not None:
            add_food(hit, g, quiet=True)
    WS["seeded"] = True


if not WS["seeded"] and not WS["plate"]:
    seed_plate()

reorder_param = qp_all().get("reorder")
if reorder_param:
    want = [x for x in str(reorder_param).split(",") if x]
    have = [it["uid"] for it in WS["plate"]]
    if want and set(want) == set(have):
        snapshot("reorder")
        index = {it["uid"]: it for it in WS["plate"]}
        WS["plate"] = [index[u] for u in want]
        bump()
        toast("Plate order applied", "↕")
    qp_del("reorder")

if rand_btn:
    snapshot("randomise")
    WS["plate"] = []
    picks = [("Meat & Poultry", 120), ("Grains & Bakery", 90), ("Vegetables", 110), ("Fruits", 130)]
    rng = np.random.default_rng()
    for grp, g in picks:
        pool = FOODS[FOODS["food_group"] == grp]
        if pool.empty:
            pool = FOODS
        add_food(pool.iloc[int(rng.integers(len(pool)))], g, quiet=True)
    WS["picked"] = []
    bump()
    toast("Random balanced plate built", "🎲")
    rerun()

if clear_btn and WS["plate"]:
    snapshot("clear plate")
    WS["plate"], WS["picked"] = [], []
    bump()
    toast("Plate cleared — undo available", "🗑")
    rerun()


def plate_totals():
    out = {}
    for c in NCOLS:
        out[c] = sum(it["per100"].get(c, 0.0) * it["grams"] / 100 for it in WS["plate"])
    if "calories" in out:
        out["calories"] *= EFAC
    return out


# =====================================================================
#  7 · HERO
# =====================================================================
verified = ("atwater_delta" in FOODS) and float(FOODS["atwater_delta"].abs().median()) < 15 * EFAC
chip = ('<span class="ns-chip ok">● schema verified by Atwater</span>' if verified
        else '<span class="ns-chip warn">● schema unverified — see Data &amp; Schema</span>')
plate_g = sum(it["grams"] for it in WS["plate"])
hero_slot.markdown(f"""
<div class="ns-hero">
  <div class="ns-title">NutriScope</div>
  <div class="ns-sub">Search {len(FOODS):,} foods, build a plate and compare it with FDA Daily Values.</div>
  <div class="ns-chips">
    <span class="ns-chip"><b>{len(WS['plate'])}</b> items on your plate, {plate_g:,.0f} g</span>
    <span class="ns-chip">Values {PORTION_LABEL}</span>{chip}
  </div>
</div>""", unsafe_allow_html=True)

def confetti_burst():
    """Draws on the parent page so the burst is not clipped by the component frame."""
    n = WS.pop("celebrate", 0)
    if not (n and motion):
        return
    components.html("""
<script src="https://cdn.jsdelivr.net/npm/canvas-confetti@1.9.3/dist/confetti.browser.min.js"></script>
<script>
try {
  if (window.confetti && !matchMedia('(prefers-reduced-motion: reduce)').matches) {
    var d = window.parent.document, c = d.createElement('canvas');
    c.style.cssText = 'position:fixed;inset:0;width:100%;height:100%;pointer-events:none;z-index:999999';
    d.body.appendChild(c);
    confetti.create(c, {resize: true})({particleCount: 90, spread: 75, origin: {y: .7}})
      .then(function(){ c.remove(); });
  }
} catch (e) {}
</script><!-- """ + uuid.uuid4().hex + " -->", height=0)


if motion:
    with art_slot.container():
        ornament(P, height=150, key="hero_food")

tab_over, tab_food, tab_plate, tab_cmp, tab_ml, tab_data = st.tabs([
    "📊  Overview", "🔍  Food Explorer", "🍽️  My Plate",
    "📈  Compare & Rank", "🤖  Model Lab", "🧬  Data & Schema"])

# =====================================================================
#  8 · OVERVIEW
# =====================================================================
with tab_over:
    section("Live table metrics", "Day 5 · Day 6")
    counters(P, [
        dict(k="Foods analysed", value=len(FOODS), dec=0, icon="🍽️", tone=P["text"],
             s=f"{REPORT['raw_rows']:,} raw records"),
        dict(k="Nutrients mapped", value=len(NCOLS), dec=0, icon="🧪", tone=P["pri"],
             s=f"{REPORT['unlabelled']} fields unlabelled"),
        dict(k="Blank cells handled", value=REPORT["missing_before"], dec=0, icon="🩹", tone=P["amber"],
             s=f"strategy · {strategy}"),
        dict(k="Duplicates removed", value=REPORT["dupes"], dec=0, icon="♻️", tone=P["blue"],
             s="exact food + nutrient match"),
        dict(k="Energy extremes", value=REPORT["outliers"], dec=0, icon="⚠️", tone=P["tomato"],
             s=f"IQR × {iqr_k:g} fence"),
    ])
    if not motion:
        cards([dict(k="Foods", v=f"{len(FOODS):,}", s="records", tone=P["pri"])])

    c1, c2 = st.columns([1.15, 1], gap="medium")
    with c1:
        section("Energy density landscape", "Day 7 · distribution")
        if CAL:
            fig = px.histogram(FOODS, x=CAL, nbins=60, color_discrete_sequence=[P["pri"]])
            fig.update_traces(marker_line_width=0, opacity=.92,
                              hovertemplate="Energy %{x}<br>%{y} foods<extra></extra>")
            med = float(FOODS[CAL].median())
            fig.add_vline(x=med, line_dash="dash", line_color=P["amber"],
                          annotation_text=f"median {med:.0f} {EU}", annotation_font_color=P["amber"])
            fig.update_layout(height=chart_h, xaxis_title=f"Energy ({EU}) per 100 g",
                              yaxis_title="Foods", title="Calories across the whole table")
            st.plotly_chart(fig, **W_PLOT)
    with c2:
        section("Where the calories come from", "macro split")
        if len(MACROS) == 3:
            contrib = {"Protein": float((FOODS["protein"] * 4).sum()),
                       "Carbohydrate": float((FOODS["carbohydrate"] * 4).sum()),
                       "Fat": float((FOODS["total_fat"] * 9).sum())}
            if "alcohol" in FOODS:
                contrib["Alcohol"] = float((FOODS["alcohol"].fillna(0) * 7).sum())
            fig = go.Figure(go.Pie(labels=list(contrib), values=[v * EFAC for v in contrib.values()],
                                   hole=.62, marker=dict(colors=[P["tomato"], P["amber"], P["pri"], P["violet"]],
                                                         line=dict(color=P["bg"], width=2)),
                                   textinfo="label+percent", textfont=dict(size=12, color=P["bg"]),
                                   hovertemplate="%{label}<br>%{value:,.0f} " + EU + "<extra></extra>"))
            fig.update_layout(height=chart_h, title="Share of total food energy by macronutrient",
                              annotations=[dict(text=f"<b>{sum(contrib.values())*EFAC/1e6:.1f}M</b><br>{EU}",
                                                x=.5, y=.5, showarrow=False,
                                                font=dict(size=16, color=P["text"]))])
            st.plotly_chart(fig, **W_PLOT)

    section("Nutrient correlation structure", "Day 8 · EDA")
    corr_cols = [c for c in ["calories", "protein", "carbohydrate", "total_fat", "fiber", "sugars",
                             "saturated_fat", "sodium", "cholesterol", "water", "alcohol"] if c in FOODS]
    if len(corr_cols) >= 3:
        cm = FOODS[corr_cols].corr()
        fig = px.imshow(cm, text_auto=".2f", aspect="auto", zmin=-1, zmax=1,
                        color_continuous_scale=[P["blue"], P["bg2"], P["tomato"]],
                        labels=dict(color="Pearson r"))
        fig.update_xaxes(ticktext=[pretty(c) for c in corr_cols], tickvals=list(range(len(corr_cols))))
        fig.update_yaxes(ticktext=[pretty(c) for c in corr_cols], tickvals=list(range(len(corr_cols))))
        fig.update_layout(height=max(400, 34 * len(corr_cols) + 130),
                          title="Energy rises with fat and falls with water")
        st.plotly_chart(fig, **W_PLOT)

    c3, c4 = st.columns(2, gap="medium")
    with c3:
        section("Composition of the table", "inferred groups")
        gc = FOODS["food_group"].value_counts().reset_index()
        gc.columns = ["group", "n"]
        fig = px.bar(gc, x="n", y="group", orientation="h", color="group",
                     color_discrete_sequence=CHART, text="n")
        fig.update_traces(textposition="outside", textfont_color=P["muted"], marker_line_width=0)
        fig.update_layout(height=chart_h + 70, showlegend=False,
                          yaxis=dict(categoryorder="total ascending"),
                          xaxis_title="Foods", yaxis_title="", title="Food groups inferred from item names")
        st.plotly_chart(fig, **W_PLOT)
    with c4:
        section("Data quality ledger", "Day 6")
        st.dataframe(pd.DataFrame([
            ["Header row detected", "yes" if REPORT["has_header"] else "no — positional schema applied"],
            ["Raw shape", f"{REPORT['raw_rows']:,} × {REPORT['raw_cols']}"],
            ["Blank nutrient cells (before)", f"{REPORT['missing_before']:,}"],
            ["Blank nutrient cells (after)", f"{REPORT['missing_after']:,}"],
            ["Incomplete core records dropped", f"{REPORT['dropped_core']:,}"],
            ["Duplicate foods removed", f"{REPORT['dupes']:,}"],
            ["Branded / packaged items", f"{int(FOODS.is_branded.sum()):,}"],
            ["Median energy", efmt(float(FOODS[CAL].median())) if CAL else "—"],
            ["Schema verification", "passed (Atwater Δ small)" if verified else "not confirmed"],
        ], columns=["Check", "Result"]), hide_index=True, height=chart_h + 70, **W_DF)

    section("Most represented brands", "Day 5 · value_counts")
    bc = FOODS[FOODS["is_branded"]]["brand"].value_counts().head(12).reset_index()
    bc.columns = ["brand", "items"]
    if len(bc):
        fig = px.bar(bc, x="brand", y="items", color="brand", color_discrete_sequence=CHART, text="items")
        fig.update_traces(textposition="outside", textfont_color=P["muted"], marker_line_width=0)
        fig.update_layout(height=chart_h, showlegend=False, xaxis_tickangle=-24,
                          xaxis_title="", yaxis_title="Items", title="Packaged and restaurant brands in the table")
        st.plotly_chart(fig, **W_PLOT)
    else:
        st.info("No branded entries detected in this dataset.")

# =====================================================================
#  9 · FOOD EXPLORER  (search · filter · sort · detail drawer)
# =====================================================================
with tab_food:
    section("Find a food", "search · filter · sort")
    f1, f2, f3, f4 = st.columns([2, 1.4, 1.1, .9], gap="small")
    with f1:
        query = st.text_input("Search the composition table", placeholder="egg · salmon · paneer · bread …",
                              key="f_q")
    with f2:
        pick_groups = st.multiselect("Food groups", sorted(FOODS["food_group"].unique()),
                                     default=[], key="f_grps", placeholder="All groups")
    with f3:
        sort_by = st.selectbox("Sort by", ["name"] + NCOLS, index=0, key="f_sort",
                               format_func=lambda c: "Name" if c == "name" else pretty(c))
    with f4:
        asc = st.radio("Order", ["Asc", "Desc"], horizontal=True, key="f_asc")
    f5, f6, f7, f8 = st.columns([1.5, 1.1, 1.1, .9], gap="small")
    with f5:
        if CAL:
            lo, hi, _ = bounds(FOODS[CAL])
            cal_range = st.slider(f"Energy range ({EU} / 100 g)", lo, hi, (lo, hi), key="f_cal")
        else:
            cal_range = None
    with f6:
        if "protein" in FOODS:
            plo, phi, _ = bounds(FOODS["protein"])
            pmin = st.slider("Minimum protein (g)", plo, phi, plo, key="f_pmin")
        else:
            pmin = None
    with f7:
        if "sodium" in FOODS:
            slo, shi, _ = bounds(FOODS["sodium"])
            smax = st.slider("Maximum sodium (mg)", slo, shi, shi, key="f_smax")
        else:
            smax = None
    with f8:
        only_brand = toggle("Branded only", False, key="f_brand")
        page_size = st.selectbox("Rows", [15, 30, 60, 120], index=1, key="f_ps")

    res = FOODS
    if query.strip():
        res = res[res["name"].str.contains(query.strip(), case=False, regex=False, na=False)]
    if pick_groups:
        res = res[res["food_group"].isin(pick_groups)]
    if cal_range:
        res = res[res[CAL].between(*cal_range)]
    if pmin is not None:
        res = res[res["protein"] >= pmin]
    if smax is not None:
        res = res[res["sodium"].fillna(0) <= smax]
    if only_brand:
        res = res[res["is_branded"]]
    res = res.sort_values(sort_by, ascending=(asc == "Asc"), na_position="last")

    st.markdown(f'<div class="ns-legend"><span><b style="color:{P["pri"]}">{len(res):,}</b> foods match</span>'
                f'<span>values {PORTION_LABEL}</span><span>select a row to open the detail panel</span></div>',
                unsafe_allow_html=True)

    if res.empty:
        st.markdown('<div class="ns-empty">🔍<br>No food matches those filters.<br>'
                    'Widen the energy range or clear the search.</div>', unsafe_allow_html=True)
    else:
        pages = max(1, int(np.ceil(len(res) / page_size)))
        listcol, drawercol = st.columns([1.55, 1], gap="medium")
        with listcol:
            page = st.number_input(f"Page (1–{pages})", 1, pages, 1, key="f_page")
            view = res.iloc[(int(page) - 1) * page_size: int(page) * page_size].copy()
            show = ["name", "food_group"] + [c for c in ["calories", "protein", "carbohydrate",
                                                         "total_fat", "fiber", "sugars", "sodium"] if c in FOODS]
            disp = view[show].copy()
            fac = custom_g / 100.0 if basis == "custom grams" else 1.0
            for c in show[2:]:
                disp[c] = disp[c] * (view["serving_g"] / 100.0 if basis == "labelled serving" else fac)
            disp.columns = [pretty(c) if c in NUTRIENTS or c == "calories" else c.replace("_", " ").title()
                            for c in show]
            st.dataframe(disp.round(2), hide_index=True, height=340, **W_DF)
            chosen = st.selectbox("Open detail for", view["name"].tolist(), key="f_chosen")
        row = view[view["name"] == chosen].iloc[0]
        f = portion_factor(row)
        with drawercol:
            gicon = GROUP_ICONS.get(row["food_group"], "🍽️")
            kv = [("Food group", f"{gicon} {row['food_group']}"),
                  ("Label serving", str(row["serving_size"])),
                  ("Brand", row["brand"] if row["is_branded"] else "generic entry")]
            for c in ["calories", "protein", "carbohydrate", "total_fat", "fiber", "sugars", "sodium"]:
                if c in FOODS and pd.notna(row[c]):
                    v = float(row[c]) * f
                    kv.append((f"{pretty(c)} ({unit_of(c)})", f"{v:,.2f}"))
            rows_html = "".join(f'<div class="ns-kv"><span>{k}</span><b>{v}</b></div>' for k, v in kv)
            st.markdown(f'<div class="{fx("ns-drawer")}"><div class="ns-sec" style="margin:.1rem 0 .4rem">'
                        f'<span class="bar"></span><h4>Detail panel</h4><span class="tag">{PORTION_LABEL}</span></div>'
                        f'<h5>{row["name"]}</h5>{rows_html}</div>', unsafe_allow_html=True)
            a1, a2 = st.columns([1, 1], gap="small")
            with a1:
                add_g = st.number_input("Portion (g)", 5.0, 3000.0,
                                        float(min(max(row["serving_g"], 5.0), 3000.0)), 5.0, key="f_addg")
            with a2:
                st.write("")
                if st.button("＋ Add to plate", key="f_add"):
                    add_food(row, add_g)
                    rerun()
            if st.button("⇄ Swap into first plate slot", key="f_swap",
                         help="Replaces the first item, keeping its gram weight"):
                if WS["plate"]:
                    snapshot("swap")
                    g = WS["plate"][0]["grams"]
                    WS["plate"].pop(0)
                    add_food(row, g, quiet=True)
                    item = WS["plate"].pop()
                    WS["plate"].insert(0, item)
                    bump()
                    toast("Swapped into slot 1", "⇄")
                    rerun()
                else:
                    add_food(row, add_g)
                    rerun()

        d1, d2 = st.columns(2, gap="medium")
        with d1:
            if len(MACROS) == 3:
                p, cb, ft = (float(row[c]) for c in MACROS)
                kc = [p * 4 * EFAC, cb * 4 * EFAC, ft * 9 * EFAC]
                labels = ["Protein", "Carbohydrate", "Fat"]
                if "alcohol" in FOODS and float(row["alcohol"] or 0) > 0:
                    kc.append(float(row["alcohol"]) * 7 * EFAC)
                    labels.append("Alcohol")
                fig = go.Figure(go.Pie(labels=labels, values=kc, hole=.6,
                                       marker=dict(colors=[P["tomato"], P["amber"], P["pri"], P["violet"]],
                                                   line=dict(color=P["bg"], width=2)),
                                       textinfo="percent", textfont=dict(color=P["bg"], size=13),
                                       hovertemplate="%{label}: %{value:.1f} " + EU + "<extra></extra>"))
                fig.update_layout(height=330, title=f"Energy split · {str(row['name'])[:44]}",
                                  annotations=[dict(text=efmt(sum(kc) * f).replace(" ", "<br>"), x=.5, y=.5,
                                                    showarrow=False, font=dict(size=14, color=P["text"]))])
                st.plotly_chart(fig, **W_PLOT)
        with d2:
            micro = [c for c in NCOLS if c not in ("calories", "water", "ash") and float(row[c] or 0) > 0]
            micro = sorted(micro, key=lambda c: float(row[c]), reverse=True)[:9]
            if micro:
                vals = [float(row[c]) * f for c in micro]
                fig = go.Figure(go.Bar(x=vals, y=[f"{pretty(c)} ({unit_of(c)})" for c in micro],
                                       orientation="h", text=[f"{v:,.2f}" for v in vals],
                                       marker=dict(color=vals, colorscale=[[0, P["blue"]], [.5, P["pri"]], [1, P["amber"]]],
                                                   line=dict(width=0)),
                                       textposition="outside", textfont=dict(color=P["muted"]),
                                       hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
                fig.update_layout(height=330, title="Nutrients present, ranked",
                                  yaxis=dict(categoryorder="total ascending"), xaxis_title="Amount")
                st.plotly_chart(fig, **W_PLOT)

        section("Daily value contribution of this portion", "% DV")
        dv_items = [c for c in NCOLS if dv_of(c) and float(row[c] or 0) > 0]
        dv_items = sorted(dv_items, key=lambda c: -(float(row[c]) * f / dv_of(c)))[:8]
        if dv_items:
            html = ['<div class="ns-dv">']
            for c in dv_items:
                pct = float(row[c]) * f / dv_of(c) * 100
                tone = P["tomato"] if pct > 100 else (P["amber"] if pct > 50 else P["pri"])
                shown = efmt(float(row[c]) * f) if c == "calories" else f"{float(row[c])*f:,.2f} {unit_of(c)}"
                html.append(f'<div class="row"><span>{NUTRIENTS[c]["icon"]} {pretty(c)}</span>'
                            f'<b style="color:{tone}">{shown} · {pct:.0f}% DV</b></div>'
                            f'<div class="ns-track"><div class="ns-fill" style="width:{min(pct,100):.1f}%;'
                            f'background:linear-gradient(90deg,{tone},{rgba(P["amber"],.85)})"></div></div><br>')
            html.append("</div>")
            st.markdown("".join(html), unsafe_allow_html=True)
            note("Percent Daily Values use FDA adult reference intakes on a 2,000 kcal diet — population "
                 "reference points, not personal prescriptions.")

# =====================================================================
#  10 · MY PLATE  (create · edit · delete · reorder · bulk · views · undo)
# =====================================================================
with tab_plate:
    section("Build an intake record", "live workspace")
    t1, t2, t3, t4 = st.columns([1, 1, 1.25, 1.35], gap="small")
    with t1:
        if st.button("↶ Undo", key="p_undo", disabled=not WS["undo"]):
            label, snap = WS["undo"].pop()
            WS["plate"] = snap
            WS["picked"] = []
            bump()
            toast(f"Undone: {label}", "↶")
            rerun()
    with t2:
        if st.button("🗑 Clear plate", key="p_clear", disabled=not WS["plate"]):
            snapshot("clear plate")
            WS["plate"], WS["picked"] = [], []
            bump()
            toast("Plate cleared — undo available", "🗑")
            rerun()
    with t3:
        vname = st.text_input("Save view as", placeholder="Breakfast", key="p_vname",
                              label_visibility="collapsed")
        if st.button("💾 Save current view", key="p_save", disabled=not WS["plate"]):
            nm = vname.strip() or f"View {len(WS['views'])+1}"
            WS["views"][nm] = json.loads(json.dumps(WS["plate"]))
            toast(f"Saved “{nm}”", "💾")
            rerun()
    with t4:
        if WS["views"]:
            pick = st.selectbox("Saved views", list(WS["views"]), key="p_pick",
                                label_visibility="collapsed")
            v1, v2, v3 = st.columns(3, gap="small")
            if v1.button("Load", key="p_load"):
                snapshot("load view")
                WS["plate"] = json.loads(json.dumps(WS["views"][pick]))
                WS["picked"] = []
                bump()
                toast(f"Loaded “{pick}”", "📂")
                rerun()
            if v2.button("Overwrite", key="p_over"):
                WS["views"][pick] = json.loads(json.dumps(WS["plate"]))
                toast(f"Updated “{pick}”", "💾")
                rerun()
            if v3.button("Delete", key="p_del"):
                WS["views"].pop(pick, None)
                toast("View deleted", "🗑")
                rerun()
        else:
            st.caption("No saved views yet — build a plate and save it.")

    if not WS["plate"]:
        e1, e2 = st.columns([1, 1.3], gap="medium")
        with e1:
            ornament(P, height=200, key="plate_empty")
        with e2:
            st.markdown('<div class="ns-empty">🍽️<br><b>Your plate is empty.</b><br>'
                        'Open <b>Food Explorer</b> and press <b>＋ Add to plate</b>, '
                        'or hit <b>🎲 Random plate</b> on the control desk.</div>', unsafe_allow_html=True)
            if st.button("↺ Re-seed a sample breakfast", key="p_seed"):
                snapshot("re-seed")
                seed_plate()
                bump()
                toast("Sample plate restored", "🍽️")
                rerun()
    else:
        st.markdown(f'<div class="ns-legend"><span><b style="color:{P["pri"]}">{len(WS["plate"])}</b> items</span>'
                    f'<span><b>{plate_g:,.0f} g</b> total weight</span>'
                    '<span>drag below, or edit grams / order in the table</span></div>',
                    unsafe_allow_html=True)
        drag_reorder(P, WS["plate"], SID)

        b1, b2, b3, b4 = st.columns([1, 1, 1.15, 1.5], gap="small")
        with b1:
            if st.button("Pick all", key="p_pickall"):
                WS["picked"] = [it["uid"] for it in WS["plate"]]
                bump()
                rerun()
        with b2:
            if st.button("Pick none", key="p_picknone"):
                WS["picked"] = []
                bump()
                rerun()
        with b3:
            n_pick = len([u for u in WS["picked"] if u in [it["uid"] for it in WS["plate"]]])
            if st.button(f"🗑 Delete picked ({n_pick})", key="p_delpick", disabled=n_pick == 0):
                snapshot(f"delete {n_pick} item(s)")
                WS["plate"] = [it for it in WS["plate"] if it["uid"] not in WS["picked"]]
                WS["picked"] = []
                bump()
                toast(f"Deleted {n_pick} item(s) — undo available", "🗑")
                rerun()
        with b4:
            st.caption("Tick **Pick** for bulk delete · edit **Grams** or **Order** to mutate live.")

        pdf = pd.DataFrame([{
            "Pick": it["uid"] in WS["picked"], "Order": i + 1, "Food": it["name"],
            "Group": it["group"], "Grams": float(it["grams"]),
            f"Energy ({EU})": round(it["per100"].get("calories", 0) * it["grams"] / 100 * EFAC, 1),
            "Protein (g)": round(it["per100"].get("protein", 0) * it["grams"] / 100, 2),
        } for i, it in enumerate(WS["plate"])])
        cfg = None
        if hasattr(st, "column_config"):
            cfg = {"Grams": st.column_config.NumberColumn("Grams", min_value=1.0, max_value=3000.0, step=5.0),
                   "Order": st.column_config.NumberColumn("Order", min_value=1, max_value=len(pdf), step=1),
                   "Pick": st.column_config.CheckboxColumn("Pick")}
        edited = st.data_editor(pdf, key=f"p_editor_{WS['ver']}", hide_index=True,
                                disabled=["Food", "Group", f"Energy ({EU})", "Protein (g)"],
                                column_config=cfg, num_rows="fixed", height=min(360, 60 + 38 * len(pdf)),
                                **W_DF)
        changed = False
        structural = False
        new_picked = [WS["plate"][i]["uid"] for i in range(len(edited)) if bool(edited.iloc[i]["Pick"])]
        if set(new_picked) != set(WS["picked"]):
            WS["picked"] = new_picked
        for i in range(len(edited)):
            g = float(edited.iloc[i]["Grams"])
            if abs(g - WS["plate"][i]["grams"]) > 1e-9:
                WS["plate"][i]["grams"] = max(1.0, min(3000.0, g))
                changed = True
        orders = [int(edited.iloc[i]["Order"]) for i in range(len(edited))]
        if orders != list(range(1, len(orders) + 1)):
            snapshot("reorder")
            WS["plate"] = [WS["plate"][i] for i in np.argsort(orders, kind="stable")]
            structural = True
        if structural:
            bump()
            rerun()

        section("Reorder & remove single items", "optimistic updates")
        for i, item in enumerate(WS["plate"]):
            k = item["uid"]
            r1, r2, r3, r4, r5, r6 = st.columns([3.1, 1.1, 1.15, .45, .45, .45], gap="small")
            kcal = item["per100"].get("calories", 0) * item["grams"] / 100 * EFAC
            with r1:
                st.markdown(f'<div class="ns-plate"><div class="nm">{i+1}. {item["name"][:66]}</div>'
                            f'<div class="mt">{GROUP_ICONS.get(item["group"],"🍽️")} {item["group"]} · '
                            f'{efmt(kcal)}</div></div>', unsafe_allow_html=True)
            with r2:
                g = st.number_input("g", 1.0, 3000.0, float(item["grams"]), 5.0,
                                    key=f"pg_{k}", label_visibility="collapsed")
                if abs(g - item["grams"]) > 1e-9:
                    item["grams"] = float(g)
                    changed = True
            with r3:
                pr = item["per100"].get("protein", 0) * item["grams"] / 100
                cb = item["per100"].get("carbohydrate", 0) * item["grams"] / 100
                ft = item["per100"].get("total_fat", 0) * item["grams"] / 100
                st.markdown(f'<div class="ns-plate" style="text-align:center"><div class="mt" style="margin:0">'
                            f'P {pr:.1f} · C {cb:.1f} · F {ft:.1f}</div></div>', unsafe_allow_html=True)
            with r4:
                if st.button("↑", key=f"pu_{k}", disabled=(i == 0)):
                    snapshot("move up")
                    WS["plate"][i - 1], WS["plate"][i] = WS["plate"][i], WS["plate"][i - 1]
                    bump()
                    rerun()
            with r5:
                if st.button("↓", key=f"pd_{k}", disabled=(i == len(WS["plate"]) - 1)):
                    snapshot("move down")
                    WS["plate"][i + 1], WS["plate"][i] = WS["plate"][i], WS["plate"][i + 1]
                    bump()
                    rerun()
            with r6:
                if st.button("✕", key=f"px_{k}"):
                    snapshot("remove item")
                    WS["plate"].pop(i)
                    WS["picked"] = [u for u in WS["picked"] if u != k]
                    bump()
                    toast("Item removed — undo available", "✕")
                    rerun()

        totals = plate_totals()
        section("Intake totals", f"{plate_g:,.0f} g consumed")
        tc = [dict(k="Total energy", v=efmt(totals.get("calories", 0)),
                   s=f"{totals.get('calories',0)/EDV*100:.0f}% of {EDV:,.0f} {EU}", icon="🔥", tone=P["amber"])]
        for c, tone in [("protein", P["tomato"]), ("carbohydrate", P["blue"]), ("total_fat", P["pri"]),
                        ("fiber", P["teal"]), ("sodium", P["violet"])]:
            if c in totals:
                dv = dv_of(c)
                tc.append(dict(k=pretty(c), v=f"{totals[c]:,.1f} {unit_of(c)}",
                               s=(f"{totals[c]/dv*100:.0f}% DV" if dv else PORTION_LABEL),
                               icon=NUTRIENTS[c]["icon"], tone=tone))
        cards(tc, rise=RISE)

        p1, p2 = st.columns([1, 1.15], gap="medium")
        with p1:
            if len(MACROS) == 3:
                vals = [totals["protein"] * 4 * EFAC, totals["carbohydrate"] * 4 * EFAC,
                        totals["total_fat"] * 9 * EFAC]
                labels = ["Protein", "Carbohydrate", "Fat"]
                if totals.get("alcohol", 0) > 0:
                    vals.append(totals["alcohol"] * 7 * EFAC)
                    labels.append("Alcohol")
                fig = go.Figure(go.Pie(labels=labels, values=vals, hole=.6,
                                       marker=dict(colors=[P["tomato"], P["amber"], P["pri"], P["violet"]],
                                                   line=dict(color=P["bg"], width=2)),
                                       textinfo="label+percent", textfont=dict(color=P["bg"])))
                fig.update_layout(height=chart_h, title="Energy contribution of this plate",
                                  annotations=[dict(text=efmt(sum(vals)).replace(" ", "<br>"), x=.5, y=.5,
                                                    showarrow=False, font=dict(size=15, color=P["text"]))])
                st.plotly_chart(fig, **W_PLOT)
        with p2:
            contrib = pd.DataFrame([{"Food": it["name"][:38],
                                     "Energy": it["per100"].get("calories", 0) * it["grams"] / 100 * EFAC}
                                    for it in WS["plate"]]).sort_values("Energy")
            fig = px.bar(contrib, x="Energy", y="Food", orientation="h", color="Energy",
                         color_continuous_scale=[P["teal"], P["pri"], P["amber"], P["tomato"]],
                         text=contrib["Energy"].round(0))
            fig.update_traces(textposition="outside", textfont_color=P["muted"], marker_line_width=0)
            fig.update_layout(height=chart_h, title="Which item carries the calories",
                              xaxis_title=f"Energy ({EU})", yaxis_title="", coloraxis_showscale=False)
            st.plotly_chart(fig, **W_PLOT)

        section("Against daily reference intakes", "% DV")
        dv_list = [c for c in NCOLS if dv_of(c) and totals.get(c, 0) > 0]
        dv_list = sorted(dv_list, key=lambda c: -(totals[c] / dv_of(c)))
        html = ['<div class="ns-dv">']
        for c in dv_list:
            pct = totals[c] / dv_of(c) * 100
            tone = P["tomato"] if pct > 100 else (P["amber"] if pct > 75 else P["pri"])
            amt = efmt(totals[c]) if c == "calories" else f"{totals[c]:,.2f} {unit_of(c)}"
            html.append(f'<div class="row"><span>{NUTRIENTS[c]["icon"]} {pretty(c)}</span>'
                        f'<b style="color:{tone}">{amt} / {dv_of(c):,.0f} · {pct:.0f}%</b></div>'
                        f'<div class="ns-track"><div class="ns-fill" style="width:{min(pct,100):.1f}%;'
                        f'background:linear-gradient(90deg,{tone},{rgba(P["blue"],.8)})"></div></div><br>')
        html.append("</div>")
        st.markdown("".join(html), unsafe_allow_html=True)
        over = [pretty(c) for c in dv_list if totals[c] / dv_of(c) > 1]
        if over:
            st.warning("Over the reference daily value: " + ", ".join(over))
        else:
            st.success("Every tracked nutrient sits within its reference daily value.")

        plate_df = pd.DataFrame([{"Food": it["name"], "Group": it["group"], "Grams": it["grams"],
                                  **{pretty(c): round(it["per100"].get(c, 0) * it["grams"] / 100
                                                      * (EFAC if c == "calories" else 1), 3) for c in NCOLS}}
                                 for it in WS["plate"]])
        x1, x2 = st.columns(2, gap="small")
        x1.download_button("⬇ Export plate (CSV)", plate_df.to_csv(index=False).encode(),
                           "nutriscope_plate.csv", "text/csv", key="p_dl", **W_BTN)
        x2.download_button("⬇ Export saved views (JSON)", json.dumps(WS["views"], indent=2).encode(),
                           "nutriscope_views.json", "application/json", key="p_dlv", **W_BTN)
        if changed:
            toast("Plate updated", "✏️")

# =====================================================================
#  11 · COMPARE & RANK
# =====================================================================
with tab_cmp:
    section("Food group profiles", "Day 5 · groupby")
    compare_cols = st.multiselect("Nutrients to compare", NCOLS,
                                  default=[c for c in ["calories", "protein", "total_fat", "sodium"] if c in FOODS][:4],
                                  format_func=pretty, key="c_cmp")
    if compare_cols:
        mean_df = FOODS.groupby("food_group")[compare_cols].mean().reset_index()
        long = mean_df.melt(id_vars="food_group", var_name="Nutrient", value_name="Average")
        long["Nutrient"] = long["Nutrient"].map(pretty)
        fig = px.bar(long, x="food_group", y="Average", color="Nutrient", barmode="group",
                     color_discrete_sequence=CHART)
        fig.update_traces(marker_line_width=0)
        fig.update_layout(height=chart_h + 40, xaxis_title="", yaxis_title="Mean per 100 g",
                          title="Average composition by inferred food group", xaxis_tickangle=-24)
        st.plotly_chart(fig, **W_PLOT)
        g1, g2 = st.columns(2, gap="medium")
        with g1:
            one = st.selectbox("Distribution of", compare_cols, format_func=pretty, key="c_box")
            top_groups = FOODS["food_group"].value_counts().head(9).index
            fig = px.box(FOODS[FOODS.food_group.isin(top_groups)], x="food_group", y=one,
                         color="food_group", color_discrete_sequence=CHART, points=False)
            fig.update_layout(height=chart_h, showlegend=False, xaxis_tickangle=-28, xaxis_title="",
                              yaxis_title=f"{pretty(one)} ({unit_of(one)})",
                              title=f"{pretty(one)} spread — medians and IQR fences")
            st.plotly_chart(fig, **W_PLOT)
        with g2:
            summary = FOODS.groupby("food_group")[compare_cols].mean().round(2)
            summary["foods"] = FOODS.groupby("food_group").size()
            summary.columns = [pretty(c) for c in summary.columns]
            st.dataframe(summary.sort_values(summary.columns[0], ascending=False), height=chart_h, **W_DF)

    section("Rankings", "top / bottom")
    r1, r2, r3 = st.columns([1.2, 1, 1], gap="small")
    with r1:
        rank_nut = st.selectbox("Rank by", NCOLS,
                                index=NCOLS.index("protein") if "protein" in NCOLS else 0,
                                format_func=pretty, key="c_rank")
    with r2:
        direction = st.radio("Direction", ["Highest", "Lowest"], horizontal=True, key="c_dir")
    with r3:
        topn = st.slider("Show top", 5, 30, 12, 1, key="c_topn")
    ranked = (FOODS.nlargest(topn, rank_nut) if direction == "Highest"
              else FOODS[FOODS[rank_nut] > 0].nsmallest(topn, rank_nut))
    if ranked.empty:
        st.info("No non-zero values for that nutrient.")
    else:
        fig = go.Figure(go.Bar(
            x=ranked[rank_nut], y=[n[:52] for n in ranked["name"]], orientation="h",
            marker=dict(color=ranked[rank_nut],
                        colorscale=[[0, P["blue"]], [.45, P["pri"]], [.75, P["amber"]], [1, P["tomato"]]],
                        line=dict(width=0)),
            text=[f"{v:,.1f}" for v in ranked[rank_nut]], textposition="outside",
            textfont=dict(color=P["muted"]), customdata=ranked["food_group"],
            hovertemplate="%{y}<br>%{x:.2f}<br>%{customdata}<extra></extra>"))
        fig.update_layout(height=max(360, topn * 26 + 90), yaxis=dict(categoryorder="total ascending"),
                          xaxis_title=f"{pretty(rank_nut)} ({unit_of(rank_nut)}) per 100 g", yaxis_title="",
                          title=f"{direction} {topn} foods by {pretty(rank_nut).lower()}")
        st.plotly_chart(fig, **W_PLOT)
        if st.button("＋ Add the top-ranked food to plate", key="c_addrank"):
            add_food(ranked.iloc[0], 100)
            rerun()

    section("Bivariate relationships", "Day 8")
    b1, b2, b3 = st.columns([1, 1, 1.1], gap="small")
    with b1:
        xcol = st.selectbox("X axis", NCOLS, index=NCOLS.index("total_fat") if "total_fat" in NCOLS else 0,
                            format_func=pretty, key="c_x")
    with b2:
        ycol = st.selectbox("Y axis", NCOLS, index=NCOLS.index("calories") if CAL else 0,
                            format_func=pretty, key="c_y")
    with b3:
        colour_by = st.selectbox("Colour by", ["food_group", "is_branded"], key="c_col",
                                 format_func=lambda c: "Food group" if c == "food_group" else "Branded?")
    sample = FOODS.sample(min(3500, len(FOODS)), random_state=7)
    fig = px.scatter(sample, x=xcol, y=ycol, color=colour_by, hover_name="name",
                     color_discrete_sequence=CHART, opacity=.62,
                     labels={xcol: f"{pretty(xcol)} ({unit_of(xcol)})", ycol: f"{pretty(ycol)} ({unit_of(ycol)})"})
    fig.update_traces(marker=dict(size=6, line=dict(width=0)))
    fig.update_layout(height=chart_h + 60,
                      title=f"{pretty(ycol)} against {pretty(xcol)} · r = {FOODS[xcol].corr(FOODS[ycol]):.3f}")
    st.plotly_chart(fig, **W_PLOT)

    if "protein" in FOODS and CAL:
        section("Protein density frontier", "high protein per calorie")
        lean = FOODS[FOODS["protein"] > 5].copy()
        if len(lean):
            lean["protein_per_100kcal"] = np.where(lean[CAL] > 0,
                                                   lean["protein"] / lean[CAL].replace(0, np.nan) * 100 * EFAC,
                                                   np.nan)
            best = lean.nlargest(15, "protein_per_100kcal")[["name", "food_group", "protein",
                                                            "total_fat", "calories", "protein_per_100kcal"]]
            best.columns = ["Food", "Group", "Protein (g)", "Fat (g)", f"Energy ({EU})",
                            f"Protein / 100 {EU}"]
            st.dataframe(best.round(2), hide_index=True, height=420, **W_DF)
            note("Protein per 100 calories isolates protein quality from portion size — a useful screen "
                 "for lean, protein-dense choices.")

# =====================================================================
#  12 · MODEL LAB
# =====================================================================
with tab_ml:
    section("Predicting energy from composition", "Day 9 · Linear Regression")
    note("Energy is not an independent property of food: it follows from macronutrient mass through the "
         "Atwater factors — 4 kcal/g for protein and carbohydrate, 9 kcal/g for fat, 7 kcal/g for alcohol. "
         "A linear model should therefore recover those coefficients. This tab tests that claim.")
    if not CAL or len(NCOLS) < 3:
        st.warning("An energy column plus at least two nutrient columns are required.")
    else:
        pool = [c for c in NCOLS if c != "calories"]
        preferred = [c for c in ["protein", "carbohydrate", "total_fat", "alcohol", "fiber"] if c in pool]
        m1, m2, m3 = st.columns([2.2, 1, 1], gap="small")
        with m1:
            feats = st.multiselect("Predictor features", pool, default=preferred or pool[:3],
                                   format_func=pretty, key="m_feats")
        with m2:
            test_size = st.slider("Test fraction", .10, .45, .20, .05, key="m_ts")
        with m3:
            seed = st.number_input("Random seed", 0, 9999, 42, 1, key="m_seed")
        if not feats:
            st.info("Select at least one predictor.")
        else:
            mdf = FOODS[feats + [CAL]].dropna()
            if len(mdf) < 20:
                st.warning("Fewer than 20 complete records — not enough to train.")
            else:
                X, y = mdf[feats], mdf[CAL] / EFAC
                Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=int(seed))
                model = LinearRegression().fit(Xtr, ytr)
                pred = model.predict(Xte)
                r2 = r2_score(yte, pred)
                mae = mean_absolute_error(yte, pred)
                rmse = float(np.sqrt(mean_squared_error(yte, pred)))
                cards([dict(k="R² · held-out", v=f"{r2:.4f}", s="1.0000 = perfect fit", icon="🎯",
                            tone=P["pri"] if r2 > .9 else (P["amber"] if r2 > .6 else P["tomato"])),
                       dict(k="MAE", v=f"{mae:.2f}", s="kcal · average error", icon="📏", tone=P["blue"]),
                       dict(k="RMSE", v=f"{rmse:.2f}", s="kcal · penalises big misses", icon="📐", tone=P["violet"]),
                       dict(k="Train / test rows", v=f"{len(Xtr):,} / {len(Xte):,}",
                            s=f"{len(mdf):,} complete records", icon="🧮", tone=P["text"]),
                       dict(k="Intercept", v=f"{model.intercept_:.2f}", s="kcal baseline", icon="➕", tone=P["amber"])],
                      rise=RISE)
                q1, q2 = st.columns(2, gap="medium")
                with q1:
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=yte * EFAC, y=pred * EFAC, mode="markers", name="Held-out foods",
                                             marker=dict(color=P["pri"], size=6, opacity=.55, line=dict(width=0)),
                                             hovertemplate="actual %{x:.0f}<br>predicted %{y:.0f}<extra></extra>"))
                    lim = [float(min((yte * EFAC).min(), (pred * EFAC).min())),
                           float(max((yte * EFAC).max(), (pred * EFAC).max()))]
                    fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", name="Ideal prediction",
                                             line=dict(color=P["tomato"], dash="dash", width=2)))
                    fig.update_layout(height=chart_h, title="Predicted vs actual energy",
                                      xaxis_title=f"Actual ({EU})", yaxis_title=f"Predicted ({EU})",
                                      legend=dict(orientation="h", y=-.18))
                    st.plotly_chart(fig, **W_PLOT)
                with q2:
                    resid = (yte.values - pred) * EFAC
                    fig = go.Figure(go.Scatter(x=pred * EFAC, y=resid, mode="markers",
                                               marker=dict(color=P["amber"], size=6, opacity=.55,
                                                           line=dict(width=0))))
                    fig.add_hline(y=0, line_color=P["tomato"], line_dash="dash")
                    fig.update_layout(height=chart_h, title="Residuals — structure here means a missing predictor",
                                      xaxis_title=f"Predicted energy ({EU})", yaxis_title="Actual − predicted",
                                      showlegend=False)
                    st.plotly_chart(fig, **W_PLOT)

                section("Recovered coefficients vs Atwater factors", "the payoff")
                coef = pd.DataFrame({"Feature": [pretty(f) for f in feats],
                                     "Fitted kcal/g": model.coef_,
                                     "Atwater expectation": [NUTRIENTS[f]["factor"] for f in feats]})
                fig = go.Figure()
                fig.add_trace(go.Bar(x=coef["Feature"], y=coef["Fitted kcal/g"], name="Fitted by model",
                                     marker_color=P["pri"], marker_line_width=0,
                                     text=coef["Fitted kcal/g"].round(2), textposition="outside",
                                     textfont_color=P["muted"]))
                if coef["Atwater expectation"].notna().any():
                    fig.add_trace(go.Bar(x=coef["Feature"], y=coef["Atwater expectation"],
                                         name="Atwater reference", marker_color=rgba(P["amber"], .55),
                                         marker_line=dict(color=P["amber"], width=1.5)))
                fig.update_layout(height=chart_h, barmode="group", title="Does the model rediscover 4 / 4 / 9 / 7?",
                                  yaxis_title="kcal per gram", xaxis_title="", legend=dict(orientation="h", y=-.18))
                st.plotly_chart(fig, **W_PLOT)
                st.dataframe(coef.round(3), hide_index=True, **W_DF)

                section("Feature-set ablation", "why the score moves")
                presets = {}
                if "sodium" in FOODS and "cholesterol" in FOODS:
                    presets["Minerals only"] = ["sodium", "cholesterol"]
                    if "total_fat" in FOODS:
                        presets["+ Total fat"] = ["sodium", "cholesterol", "total_fat"]
                if len(MACROS) == 3:
                    presets["Full macros"] = MACROS
                    if "alcohol" in FOODS:
                        presets["Macros + alcohol"] = MACROS + ["alcohol"]
                    if "fiber" in FOODS and "sugars" in FOODS:
                        presets["Macros + fiber & sugars"] = MACROS + ["fiber", "sugars"]
                presets["Current selection"] = feats
                rows = []
                for label, fs in presets.items():
                    fs = [f for f in dict.fromkeys(fs) if f in FOODS.columns]
                    if not fs:
                        continue
                    d = FOODS[fs + [CAL]].dropna()
                    if len(d) < 20:
                        continue
                    a, b, c_, d_ = train_test_split(d[fs], d[CAL] / EFAC, test_size=test_size,
                                                    random_state=int(seed))
                    mm = LinearRegression().fit(a, c_)
                    pp = mm.predict(b)
                    rows.append({"Feature set": label, "R²": r2_score(d_, pp),
                                 "MAE (kcal)": mean_absolute_error(d_, pp), "Predictors": len(fs)})
                if rows:
                    abl = pd.DataFrame(rows)
                    fig = px.bar(abl, x="Feature set", y="R²", color="R²", text=abl["R²"].round(3),
                                 color_continuous_scale=[P["tomato"], P["amber"], P["pri"]], range_color=[0, 1])
                    fig.update_traces(textposition="outside", textfont_color=P["muted"], marker_line_width=0)
                    fig.update_layout(height=chart_h, yaxis_range=[0, 1.12], xaxis_title="",
                                      coloraxis_showscale=False,
                                      title="Adding the energy-bearing macronutrients transforms the fit")
                    st.plotly_chart(fig, **W_PLOT)
                    st.dataframe(abl.round(4), hide_index=True, **W_DF)
                note("Sugars and fiber are sub-components of total carbohydrate, so including them alongside "
                     "carbohydrate introduces collinearity — coefficients stay cleanly interpretable only for "
                     "the top-level energy-bearing nutrients.")

                section("Predict a custom composition", "live inference")
                cols = st.columns(min(len(feats), 3))
                inputs = {}
                for i, fc in enumerate(feats):
                    lo, hi, val = bounds(FOODS[fc])
                    with cols[i % len(cols)]:
                        inputs[fc] = st.number_input(f"{pretty(fc)} ({unit_of(fc)})", min_value=lo,
                                                     max_value=hi, value=val,
                                                     step=max((hi - lo) / 200, 0.01), key=f"m_in_{fc}")
                if st.button("🔮 Predict energy", key="m_pred"):
                    xin = pd.DataFrame([[inputs[fc] for fc in feats]], columns=feats)
                    pr = float(model.predict(xin)[0])
                    atw = sum(inputs[fc] * NUTRIENTS[fc]["factor"] for fc in feats if NUTRIENTS[fc]["factor"])
                    cards([dict(k="Model prediction", v=efmt(max(pr, 0) * EFAC), s="linear regression",
                                icon="🤖", tone=P["pri"]),
                           dict(k="Atwater calculation", v=efmt(atw * EFAC), s="4 / 4 / 9 / 7 reference",
                                icon="🧪", tone=P["amber"]),
                           dict(k="Difference", v=f"{abs(pr-atw)*EFAC:,.1f} {EU}", s="model vs reference",
                                icon="Δ", tone=P["blue"])], rise=RISE)
                    dist = (FOODS[feats] - pd.Series(inputs)).abs().sum(axis=1)
                    near = FOODS.loc[dist.nsmallest(5).index, ["name", "food_group"] + feats + [CAL]]
                    near.columns = [pretty(c) for c in near.columns]
                    st.markdown("**Closest real foods in the table**")
                    st.dataframe(near.round(2), hide_index=True, **W_DF)
                    if st.button("＋ Add nearest food to plate", key="m_addnear"):
                        add_food(FOODS.loc[dist.nsmallest(1).index[0]], 100)
                        rerun()

# =====================================================================
#  13 · DATA & SCHEMA
# =====================================================================
with tab_data:
    section("Column identity & confidence", "schema layer")
    note("This export ships without a header row and stores numbers with their units attached "
         "(<code>3.6 g</code>, <code>289.00 mg</code>, <code>33.00 IU</code>). Values are parsed with a "
         "vectorised regular expression, units are normalised per row to a canonical scale, and each column "
         "is mapped to a nutrient. Mappings marked <b>high</b> are confirmed by the two physical checks below; "
         "anything unverified stays out of the analysis until you label it.")
    s1, s2 = st.columns([2.1, 1], gap="medium")
    with s1:
        st.dataframe(SCHEMA, hide_index=True, height=440, **W_DF)
    with s2:
        st.markdown("**Remap a column**")
        target = st.selectbox("Column", SCHEMA["column"].tolist(), key="s_col")
        options = ["— unlabelled —"] + sorted(NUTRIENTS.keys(), key=lambda k: NUTRIENTS[k]["label"])
        current = WS.get("overrides", {}).get(target,
                                             SCHEMA.loc[SCHEMA.column == target, "identify_as"].iloc[0])
        idx = options.index(current) if current in options else 0
        new_ident = st.selectbox("Identify as", options, index=idx, key="s_ident",
                                 format_func=lambda k: k if k.startswith("—")
                                 else f"{NUTRIENTS[k]['label']} ({NUTRIENTS[k]['unit']})")
        if st.button("Apply mapping", key="s_apply"):
            WS.setdefault("overrides", {})[target] = None if new_ident.startswith("—") else new_ident
            toast(f"{target} → {new_ident}", "🧬")
            rerun()
        if WS.get("overrides"):
            if st.button("Clear manual mappings", key="s_clear"):
                WS["overrides"] = {}
                rerun()
        st.markdown("**Confidence key**")
        st.markdown(f'<div class="ns-legend" style="flex-direction:column;gap:.3rem">'
                    f'<span><i style="background:{P["pri"]}"></i>high — physically verified</span>'
                    f'<span><i style="background:{P["amber"]}"></i>medium — plausible, check it</span>'
                    f'<span><i style="background:{P["blue"]}"></i>manual — you assigned it</span>'
                    f'<span><i style="background:{P["muted"]}"></i>none — excluded from analysis</span></div>',
                    unsafe_allow_html=True)

    section("Physical validation of the mapping", "does the data obey chemistry?")
    v1, v2 = st.columns(2, gap="medium")
    with v1:
        if "atwater_kcal" in FOODS:
            sub = FOODS.dropna(subset=["calories", "atwater_kcal"]).sample(
                min(3000, int(FOODS["atwater_kcal"].notna().sum())), random_state=3)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=sub["atwater_kcal"], y=sub["calories"], mode="markers", name="Foods",
                                     marker=dict(color=P["pri"], size=6, opacity=.5, line=dict(width=0)),
                                     hovertemplate="Atwater %{x:.0f}<br>labelled %{y:.0f}<extra></extra>"))
            lim = [0, float(max(sub["atwater_kcal"].max(), sub["calories"].max()))]
            fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", name="y = x",
                                     line=dict(color=P["tomato"], dash="dash")))
            fig.update_layout(height=chart_h, title="Atwater check · 4P + 4C + 9F + 7A vs labelled energy",
                              xaxis_title=f"Computed energy ({EU})", yaxis_title=f"Labelled energy ({EU})",
                              legend=dict(orientation="h", y=-.2))
            st.plotly_chart(fig, **W_PLOT)
            cards([dict(k="Median |Δ|", v=f"{FOODS['atwater_delta'].abs().median():.1f}", s=f"{EU} per 100 g",
                        tone=P["pri"]),
                   dict(k="Within ±10 kcal", v=f"{(FOODS['atwater_delta'].abs()<=10*EFAC).mean()*100:.0f}%",
                        s="of all foods", tone=P["amber"])], rise=RISE)
        else:
            st.info("Map protein, carbohydrate, fat and energy to enable the Atwater check.")
    with v2:
        if FOODS["mass_sum"].notna().any():
            fig = px.histogram(FOODS.dropna(subset=["mass_sum"]), x="mass_sum", nbins=60,
                               color_discrete_sequence=[P["blue"]])
            fig.add_vrect(x0=95, x1=105, fillcolor=rgba(P["pri"], .14), line_width=0,
                          annotation_text="physical range", annotation_font_color=P["pri"])
            fig.update_traces(marker_line_width=0)
            fig.update_layout(height=chart_h, title="Mass balance · fat + carb + protein + water + ash + alcohol",
                              xaxis_title="Grams per 100 g", yaxis_title="Foods")
            st.plotly_chart(fig, **W_PLOT)
            cards([dict(k="Median mass", v=f"{FOODS['mass_sum'].median():.1f} g", s="should approach 100 g",
                        tone=P["blue"]),
                   dict(k="Inside 95–105 g", v=f"{FOODS['mass_sum'].between(95,105).mean()*100:.0f}%",
                        s="composition adds up", tone=P["pri"])], rise=RISE)
        else:
            st.info("Map water and ash to enable the mass-balance check.")

    section("Missing values", "Day 6")
    miss = FOODS[NCOLS].isna().sum()
    if miss.sum() == 0:
        st.success(f"No missing nutrient cells remain — {REPORT['missing_before']:,} were handled with the "
                   f"“{strategy}” strategy, and {REPORT['dropped_core']:,} incomplete core records were dropped.")
    else:
        md = miss[miss > 0].reset_index()
        md.columns = ["Nutrient", "Missing"]
        md["Nutrient"] = md["Nutrient"].map(pretty)
        fig = px.bar(md, x="Nutrient", y="Missing", color="Missing",
                     color_continuous_scale=[P["amber"], P["tomato"]])
        fig.update_layout(height=chart_h, xaxis_tickangle=-25, coloraxis_showscale=False,
                          title="Remaining gaps by nutrient")
        st.plotly_chart(fig, **W_PLOT)

    section("Cleaned table", f"{len(FOODS):,} rows")
    st.dataframe(FOODS[["name", "food_group", "serving_size"] + NCOLS].head(300).round(3),
                 hide_index=True, height=430, **W_DF)
    if show_unlabelled and bundle["unlabelled"]:
        section("Unlabelled fields", "inspect before trusting")
        unl = bundle["unlabelled"][:24]
        st.dataframe(bundle["numeric_unlabelled"][unl].head(40), hide_index=True, height=320, **W_DF)
        note("These columns are numeric but their nutrient identity is unconfirmed, so they are excluded from "
             "every chart and model. Assign one in the remap panel once you can verify it — the 19 fields "
             "between protein and carbohydrate are the amino-acid profile.")

with st.sidebar:
    st.markdown("### Export")
    st.download_button("⬇ Cleaned dataset (CSV)", FOODS.to_csv(index=False).encode(),
                       "nutriscope_cleaned.csv", "text/csv", key="sb_csv", **W_BTN)
    st.download_button("⬇ Column schema (JSON)",
                       json.dumps(dict(zip(SCHEMA.column, SCHEMA.identify_as)), indent=2).encode(),
                       "nutriscope_schema.json", "application/json", key="sb_json", **W_BTN)
    if WS["plate"]:
        st.download_button("⬇ Current plate (CSV)",
                           pd.DataFrame([{"Food": it["name"], "Grams": it["grams"],
                                          **{pretty(c): round(it["per100"].get(c, 0) * it["grams"] / 100, 3)
                                             for c in NCOLS}} for it in WS["plate"]]).to_csv(index=False).encode(),
                           "nutriscope_plate.csv", "text/csv", key="sb_plate", **W_BTN)
    st.markdown("### Session")
    st.caption(f"Workspace `{SID}` · {len(WS['views'])} saved views · {len(WS['undo'])} undo steps")
    if st.button("↺ Reset everything", key="sb_reset"):
        _store().pop(SID, None)
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        rerun()

st.markdown(f"""
<div class="ns-foot">
  <span>NutriScope · Nutrition Intake &amp; Food Composition Analysis</span>
  <span>Pandas · NumPy · Plotly · scikit-learn · Streamlit — Day 1 → Day 10 integrated practical</span>
</div>""", unsafe_allow_html=True)

confetti_burst()