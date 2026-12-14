"""
Tourism Experience Analytics - one-file Streamlit app.

Run:   pip install -r requirements.txt   then   streamlit run app.py
Keep next to this file:  tourism_utils.py (needed to load the saved models) | models/ | data/ | assets/ | .streamlit/config.toml

Sections of this file (top to bottom):
  1 styling (colours, font, CSS, floating-AI script)   2 data + filters + KPIs   3 AI assistant answers
  4 charts   5 plain-language page summaries   6 pages   7 floating AI window + app shell
Change colours in TOKENS, charts in section 4, wording in sections 5-6.
"""
from __future__ import annotations
import base64, calendar, copy, html, json, re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

import tourism_utils as tu                      # must be importable BEFORE joblib.load of the saved models

BASE = Path(__file__).resolve().parent


# ==================================================================================================
# 1. STYLING
# ==================================================================================================
ASSETS = BASE / "assets"

# --- one palette for the whole app (change colours here and everything follows) ---------------------
# BLACK + CONTROLLED LUMINESCENCE / midnight teal, ion blue and soft violet.
# Glow is reserved for focus, active states and chart highlights—not every surface.
TOKENS = {"bg": "#0A0A0A", "panel": "#121212", "line": "rgba(0,123,167,.24)",
          "primary": "#007BA7", "sun": "#FF2D95", "pink": "#FF2D95", "sky": "#35A9D1", "mint": "#007BA7", "orange": "#FF78B8",
          "ink": "#F5F5F5", "mute": "#A6A6A6"}
COLORWAY = [TOKENS[k] for k in ("primary", "sun", "sky", "pink", "orange", "mint")]
MODE_COLORS = {"Business": "#007BA7", "Couples": "#FF2D95", "Family": "#35A9D1", "Friends": "#FF78B8", "Solo": "#007BA7"}
SCALE = [[0, "#101820"], [0.5, "#005778"], [1, "#35A9D1"]]
SCALE_RATING = [[0, "#351426"], [0.5, "#B51E68"], [1, "#FF2D95"]]
FONT_FAMILY = "Inter, Arial, sans-serif"


def _asset_b64(name: str) -> str:
    """Base64 of a file in assets/ (or next to app.py). Returns '' if the file is missing, so the app still runs."""
    for p in (ASSETS / name, BASE / name):
        try:
            if p.is_file():
                return base64.b64encode(p.read_bytes()).decode()
        except OSError:
            pass
    return ""


@lru_cache(maxsize=1)
def font_b64() -> str:
    return _asset_b64("SpaceGrotesk-Medium.ttf")


@lru_cache(maxsize=1)
def cursor_b64() -> str:
    """Custom mouse pointer (assets/arrow.cur), embedded in the page like the font."""
    return _asset_b64("arrow.cur")


def css() -> str:
    P = {"NAVY": "#F5F5F5", "NAVY_RGB": "245,245,245", "LAG": "#007BA7", "LAG_L": "#35A9D1", "LAG_D": "#005778", "LAG_RGB": "0,123,167",
         "COR": "#FF2D95", "COR_D": "#FF78B8", "COR_RGB": "255,45,149", "SUN": "#35A9D1", "SUN_RGB": "53,169,209", "MUTE": "#A6A6A6", "BODY": "#D1D1D1", "FONT": font_b64(), "CURSOR": cursor_b64()}
    css_ = """
<style>
@font-face{font-family:'SpaceGrotesk';src:url(data:font/ttf;base64,[[FONT]]) format('truetype');font-weight:100 900;font-display:block}
:root{--lag:[[LAG]];--cor:[[COR]];--ink:[[NAVY]];--mute:[[MUTE]];--line:rgba([[NAVY_RGB]],.12);--r:22px}
html{scroll-behavior:smooth}
body,body *{font-family:'SpaceGrotesk',sans-serif!important;font-synthesis:none}
body [data-testid="stIconMaterial"],body .material-symbols-rounded{font-family:'Material Symbols Rounded'!important}
html,body,.stApp{color:var(--ink);font-size:16px}
.stApp{background:linear-gradient(105deg,#F8FAFD 0%,#EEF4FB 42%,#E3EEF8 78%,#FDEFEA 100%) fixed!important}
.stApp::before{content:"";position:fixed;inset:0;pointer-events:none;z-index:0;background:radial-gradient(760px 500px at 96% 2%,rgba([[LAG_RGB]],.16),transparent 70%),radial-gradient(640px 460px at 0% 100%,rgba([[COR_RGB]],.12),transparent 70%),radial-gradient(520px 380px at 6% 4%,rgba([[SUN_RGB]],.10),transparent 70%)}
.stApp::after{content:"";position:fixed;inset:0;pointer-events:none;z-index:0;background:
 radial-gradient(34px 34px at 14% 22%,rgba([[LAG_RGB]],.10),transparent 70%),radial-gradient(22px 22px at 31% 68%,rgba([[COR_RGB]],.12),transparent 70%),
 radial-gradient(48px 48px at 52% 14%,rgba([[SUN_RGB]],.12),transparent 70%),radial-gradient(26px 26px at 68% 82%,rgba([[LAG_RGB]],.10),transparent 70%),
 radial-gradient(40px 40px at 86% 40%,rgba([[COR_RGB]],.09),transparent 70%),radial-gradient(20px 20px at 94% 90%,rgba([[SUN_RGB]],.14),transparent 70%),
 radial-gradient(18px 18px at 6% 86%,rgba([[LAG_RGB]],.10),transparent 70%)}
[data-testid="stHeader"],[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"],[data-testid="stToolbar"],[data-testid="stDecoration"],footer,#MainMenu{display:none!important}
.block-container{max-width:1380px;padding:1.2rem 2rem 4rem;position:relative;z-index:1}
[data-stale="true"]{opacity:1!important;transition:none!important}
.st-key-jshost{position:absolute!important;width:1px;height:1px;overflow:hidden;opacity:0;pointer-events:none}
/* glass cards: white glass, glossy top edge, soft blue shadow */
[data-testid="stVerticalBlockBorderWrapper"]{position:relative;background:linear-gradient(180deg,rgba(255,255,255,.94),rgba(255,255,255,.66));backdrop-filter:blur(14px) saturate(150%);-webkit-backdrop-filter:blur(14px) saturate(150%);
 border:1px solid rgba(255,255,255,.95)!important;outline:1px solid rgba([[NAVY_RGB]],.07);border-radius:24px!important;transition:outline-color .3s,box-shadow .3s;
 box-shadow:inset 0 1px 0 #fff,inset 0 -1px 0 rgba([[NAVY_RGB]],.04),0 18px 50px rgba(31,64,104,.14),0 2px 6px rgba(31,64,104,.06)}
[data-testid="stVerticalBlockBorderWrapper"]::before{content:"";position:absolute;inset:0;pointer-events:none;border-radius:inherit;background:linear-gradient(120deg,rgba(255,255,255,.75) 0%,rgba(255,255,255,.20) 26%,rgba(255,255,255,0) 44%)}
[data-testid="stVerticalBlockBorderWrapper"]:hover{outline-color:rgba([[LAG_RGB]],.45);box-shadow:inset 0 1px 0 #fff,0 22px 56px rgba([[LAG_RGB]],.18)}
/* top bar */
.brand{display:flex;align-items:center;gap:12px}
.brand .mark{width:38px;height:38px;border-radius:12px;position:relative;background:linear-gradient(135deg,[[LAG_L]],[[LAG]] 55%,[[LAG_D]]);box-shadow:inset 0 1px 0 rgba(255,255,255,.7),0 8px 22px rgba([[LAG_RGB]],.40)}
.brand .mark::after{content:"";position:absolute;inset:9px;border-radius:50%;background:#fff}
.brand .w{font-size:1.3rem;line-height:1;font-weight:700;color:var(--ink)}
.brand .s{font-size:.55rem;letter-spacing:.28em;color:var(--mute);margin-top:4px}
div[data-testid="stRadio"] [role="radiogroup"]{background:linear-gradient(180deg,rgba(255,255,255,.95),rgba(255,255,255,.65));border:1px solid rgba(255,255,255,.95);outline:1px solid rgba([[NAVY_RGB]],.08);border-radius:999px;padding:5px;gap:4px;justify-content:space-between;flex-wrap:wrap;width:100%;
 box-shadow:inset 0 1px 0 #fff,0 12px 30px rgba(31,64,104,.12);backdrop-filter:blur(14px)}
div[data-testid="stRadio"] label{border-radius:999px;padding:9px 16px;flex:1;justify-content:center;background:none!important;transition:background .25s}
div[data-testid="stRadio"] label>div:first-child{display:none}
div[data-testid="stRadio"] label p{font-size:.8rem;letter-spacing:.04em;color:var(--mute);margin:0;white-space:nowrap}
div[data-testid="stRadio"] label:hover{background:rgba([[LAG_RGB]],.09)!important}
div[data-testid="stRadio"] label:hover p{color:var(--ink)}
div[data-testid="stRadio"] label:has(input:checked){background:linear-gradient(180deg,[[LAG_L]] 0%,[[LAG]] 48%,[[LAG_D]] 52%,[[LAG]] 100%)!important;box-shadow:inset 0 1px 0 rgba(255,255,255,.7),inset 0 -2px 6px rgba(0,60,80,.35),0 8px 22px rgba([[LAG_RGB]],.40)}
div[data-testid="stRadio"] label:has(input:checked) p{color:#fff;font-weight:700}
[data-testid="stExpander"]{border:1px solid rgba([[NAVY_RGB]],.10)!important;border-radius:18px!important;background:rgba(255,255,255,.72);box-shadow:inset 0 1px 0 #fff,0 8px 24px rgba(31,64,104,.08)}
[data-testid="stExpander"] summary p{font-size:.8rem;letter-spacing:.08em}
.stButton>button,.stDownloadButton>button,.stFormSubmitButton>button{background:linear-gradient(180deg,#fff,#EEF3F9);border:1px solid rgba([[NAVY_RGB]],.14);border-radius:999px;color:var(--ink);font-size:.78rem;box-shadow:inset 0 1px 0 #fff,0 4px 12px rgba(31,64,104,.10);transition:all .25s ease}
.stButton>button:hover,.stDownloadButton>button:hover,.stFormSubmitButton>button:hover{border-color:var(--lag);color:var(--lag);transform:translateY(-1px)}
[data-baseweb="input"],[data-baseweb="select"]>div,[data-baseweb="base-input"],textarea{background:rgba(255,255,255,.9)!important;border-radius:12px!important;border-color:rgba([[NAVY_RGB]],.14)!important}
[data-baseweb="tab-list"]{gap:6px;border-bottom:1px solid var(--line)!important}
button[role="tab"]{background:none;border:0;padding:8px 16px;height:auto}
button[role="tab"] p{font-size:.85rem;color:var(--mute);margin:0}button[role="tab"][aria-selected="true"] p{color:var(--lag);font-weight:700}
[data-baseweb="tab-highlight"]{background:var(--lag)!important;height:2px!important}
/* headings */
.hero{margin:.6rem 0 1rem}.hero .stripe{height:10px;width:96px;border-radius:3px;margin-bottom:14px;background:repeating-linear-gradient(90deg,var(--cor) 0 12px,transparent 12px 24px);border:1px solid var(--cor);box-shadow:0 0 14px rgba([[COR_RGB]],.35)}
.kick{color:[[COR_D]];font-size:.7rem;letter-spacing:.28em;margin-bottom:.3rem;font-weight:700}
.hero .h1{font-size:clamp(2rem,4.6vw,3.6rem);line-height:1.04;margin:.2rem 0 .6rem;font-weight:700;letter-spacing:-.01em;background:linear-gradient(180deg,[[NAVY]] 0%,#0B4F6E 100%);-webkit-background-clip:text;background-clip:text;color:transparent;filter:drop-shadow(0 6px 18px rgba([[LAG_RGB]],.22))}
.hero .sub{color:var(--mute);max-width:860px;font-size:1rem;line-height:1.7}
.short{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px;margin:.6rem 0 1.2rem}
.short .b{display:flex;gap:12px;align-items:flex-start;background:linear-gradient(135deg,rgba([[LAG_RGB]],.10),rgba(255,255,255,.85));border:1px solid rgba(255,255,255,.95);outline:1px solid rgba([[NAVY_RGB]],.07);border-radius:18px;padding:14px 16px;font-size:.92rem;line-height:1.55;color:[[BODY]];box-shadow:inset 0 1px 0 #fff,0 10px 28px rgba(31,64,104,.10)}
.short .b em{font-style:normal;color:[[COR_D]];font-weight:700;font-size:.8rem;flex:none;margin-top:2px}
.secwrap{display:flex;align-items:center;flex-wrap:wrap;gap:10px;margin:2.2rem 0 .8rem}
.secwrap .h2{flex-basis:100%;font-size:clamp(1.3rem,2.2vw,1.9rem);margin:.3rem 0 0;font-weight:700;color:var(--ink)}
.num{background:linear-gradient(180deg,#FF8E7D,[[COR]]);color:#fff;border-radius:8px;padding:3px 10px;font-size:.75rem;font-weight:700;box-shadow:inset 0 1px 0 rgba(255,255,255,.6),0 4px 12px rgba([[COR_RGB]],.40)}
.kick2{color:var(--mute);font-size:.72rem;letter-spacing:.2em}
.secwrap .sd{flex-basis:100%;color:var(--mute);font-size:.95rem;margin:.1rem 0 0}
/* KPI cards: pearl glass + gloss + hover shine */
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin:.4rem 0 1rem}
.kpi{position:relative;overflow:hidden;border:1px solid rgba(255,255,255,.95);outline:1px solid rgba([[NAVY_RGB]],.07);border-radius:22px;padding:18px 20px;background:linear-gradient(180deg,rgba([[LAG_RGB]],.16),rgba(255,255,255,.92) 62%);
 box-shadow:inset 0 1px 0 #fff,0 16px 40px rgba(31,64,104,.14);animation:rise .55s cubic-bezier(.2,.7,.2,1) both;transition:transform .3s,box-shadow .3s}
.kpi::before{content:"";position:absolute;inset:0;pointer-events:none;background:linear-gradient(120deg,rgba(255,255,255,.7) 0%,rgba(255,255,255,0) 42%)}
.kpi::after{content:"";position:absolute;top:-10%;left:-70%;width:45%;height:120%;pointer-events:none;background:linear-gradient(100deg,transparent,rgba(255,255,255,.95),transparent);transform:skewX(-22deg);transition:left .8s ease}
.kpi:hover{transform:translateY(-3px);box-shadow:inset 0 1px 0 #fff,0 20px 48px rgba([[LAG_RGB]],.22)}.kpi:hover::after{left:130%}
.kpi .l{color:var(--mute);font-size:.7rem;letter-spacing:.14em;text-transform:uppercase}
.kpi .v{font-size:2rem;font-weight:700;margin:.4rem 0 .2rem;font-variant-numeric:tabular-nums;background:linear-gradient(180deg,[[NAVY]] 0%,[[LAG_D]] 100%);-webkit-background-clip:text;background-clip:text;color:transparent}
.kpi .n{color:var(--mute);font-size:.82rem}
@keyframes rise{from{opacity:0;transform:translateY(12px)}to{opacity:1;transform:none}}
/* "how to read" + "what it says" cards */
.explain{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:6px 0 22px}
.explain .c{padding:16px 20px;border-radius:20px;border:1px solid rgba(255,255,255,.95);outline:1px solid rgba([[NAVY_RGB]],.07);background:linear-gradient(180deg,rgba(255,255,255,.95),rgba(255,255,255,.7));box-shadow:inset 0 1px 0 #fff,0 10px 28px rgba(31,64,104,.10)}
.explain .h{font-size:.68rem;letter-spacing:.22em;text-transform:uppercase;color:var(--lag);margin-bottom:8px;font-weight:700}
.explain .c.k .h{color:[[COR_D]]}
.explain p{margin:0;color:[[BODY]];font-size:.95rem;line-height:1.6}.explain b{color:var(--ink);border-bottom:2px solid rgba([[SUN_RGB]],.7);font-weight:600}
@media(max-width:900px){.explain{grid-template-columns:1fr}}
.note{color:var(--mute);font-size:.88rem;line-height:1.6;padding:10px 14px;background:rgba(255,255,255,.7);border-radius:12px;margin:6px 0 12px;border:1px solid rgba([[NAVY_RGB]],.07)}
.chips span{display:inline-block;margin:0 6px 6px 0;padding:4px 12px;border-radius:99px;background:rgba([[LAG_RGB]],.12);color:[[LAG_D]];font-size:.78rem;border:1px solid rgba([[LAG_RGB]],.3)}
/* recommendation + info cards */
.rec{display:flex;gap:16px;align-items:center;background:linear-gradient(135deg,rgba([[LAG_RGB]],.08),rgba(255,255,255,.92));border:1px solid rgba(255,255,255,.95);outline:1px solid rgba([[NAVY_RGB]],.07);border-radius:20px;padding:14px 18px;margin-bottom:10px;transition:all .25s;box-shadow:inset 0 1px 0 #fff,0 10px 26px rgba(31,64,104,.10)}
.rec:hover{outline-color:rgba([[COR_RGB]],.55);transform:translateX(3px);box-shadow:inset 0 1px 0 #fff,0 14px 34px rgba([[COR_RGB]],.16)}
.rec .rk{font-size:1.8rem;font-weight:700;color:var(--cor);min-width:36px}.rec .nm{font-weight:700;font-size:1.05rem;color:var(--ink)}.rec .mt{color:var(--mute);font-size:.86rem;margin-top:2px}
.rec .sc{margin-left:auto;text-align:right;font-size:.82rem;color:var(--mute)}.rec .sc b{color:var(--lag);font-size:1.15rem}
.card{background:linear-gradient(180deg,rgba(255,255,255,.95),rgba(255,255,255,.7));border:1px solid rgba(255,255,255,.95);outline:1px solid rgba([[NAVY_RGB]],.07);border-radius:20px;padding:16px 20px;margin-bottom:12px;box-shadow:inset 0 1px 0 #fff,0 10px 26px rgba(31,64,104,.10)}
.card h4{margin:0 0 6px;color:var(--lag);font-size:.9rem}.card p,.card li{color:[[BODY]];font-size:.93rem;line-height:1.65}
.foot{margin-top:3rem;padding-top:14px;border-top:1px solid var(--line);color:var(--mute);font-size:.7rem;letter-spacing:.14em}
/* floating AI */
#tx-fab{position:fixed;right:26px;bottom:26px;height:52px;padding:0 22px;display:flex;align-items:center;gap:10px;border-radius:999px;z-index:99990;cursor:pointer;overflow:hidden;color:#fff;font-weight:700;font-size:.95rem;
 background:linear-gradient(180deg,rgba(255,255,255,.45),rgba(255,255,255,0) 52%),linear-gradient(135deg,[[LAG_L]],[[LAG]] 55%,[[LAG_D]]);border:1px solid rgba(255,255,255,.7);
 box-shadow:inset 0 1px 0 rgba(255,255,255,.8),inset 0 -3px 8px rgba(0,60,80,.3),0 12px 30px rgba([[LAG_RGB]],.45);transition:transform .25s,box-shadow .25s;animation:aipulse 3s ease-in-out infinite}
#tx-fab::after{content:"";position:absolute;top:0;left:-70%;width:40%;height:100%;background:linear-gradient(100deg,transparent,rgba(255,255,255,.7),transparent);transform:skewX(-22deg);transition:left .7s ease}
#tx-fab:hover::after{left:130%}
#tx-fab i{width:8px;height:8px;border-right:2px solid #fff;border-top:2px solid #fff;transform:rotate(-45deg) translate(1px,1px);transition:transform .3s}
body.ai-open #tx-fab i{transform:rotate(135deg) translate(1px,1px)}
#tx-fab:hover{transform:translateY(-3px)}
@keyframes aipulse{0%,100%{box-shadow:inset 0 1px 0 rgba(255,255,255,.8),0 12px 30px rgba([[LAG_RGB]],.4)}50%{box-shadow:inset 0 1px 0 rgba(255,255,255,.8),0 12px 42px rgba([[COR_RGB]],.35)}}
.st-key-aiwin{display:none;position:fixed!important;right:26px;bottom:100px;width:420px;max-width:calc(100vw - 24px);height:min(640px,76vh);min-width:320px;min-height:380px;overflow:auto;resize:both;z-index:99999;padding:0 16px 16px;border-radius:28px;color:var(--ink);
 background:linear-gradient(180deg,#FFFFFF 0%,#F1F6FB 100%);border:1px solid rgba([[LAG_RGB]],.4);box-shadow:inset 0 1px 0 #fff,0 30px 80px rgba(20,33,61,.30),0 0 0 6px rgba(255,255,255,.35)}
body.ai-open .st-key-aiwin{display:flex!important;flex-direction:column;gap:.7rem;animation:aipop .35s cubic-bezier(.2,.7,.2,1) both}
.st-key-aiwin.dragging{box-shadow:0 40px 100px rgba(20,33,61,.45);user-select:none}
@keyframes aipop{from{opacity:0;transform:translateY(18px) scale(.96)}to{opacity:1;transform:none}}
.st-key-aiwin::-webkit-scrollbar{width:6px}.st-key-aiwin::-webkit-scrollbar-thumb{background:rgba([[LAG_RGB]],.5);border-radius:6px}
.st-key-aiwin .aihead{position:sticky;top:0;z-index:3;display:flex;align-items:center;gap:12px;margin:0 -16px;padding:14px 16px;background:linear-gradient(180deg,rgba(255,255,255,.35),rgba(255,255,255,0) 50%),linear-gradient(135deg,[[LAG_L]],[[LAG]] 55%,[[LAG_D]]);cursor:grab;touch-action:none;user-select:none;box-shadow:0 6px 18px rgba([[LAG_RGB]],.25)}
.st-key-aiwin.dragging .aihead{cursor:grabbing}
.st-key-aiwin .aimeta b{display:block;font-size:1.15rem;color:#fff}
.st-key-aiwin .aimeta small{display:block;color:rgba(255,255,255,.8);font-size:.58rem;letter-spacing:.2em;margin-top:3px}
.st-key-aiwin .aiico{width:40px;height:40px;flex:none;border-radius:14px;display:flex;align-items:center;justify-content:center;font-size:.9rem;font-weight:700;color:var(--lag);background:#fff;box-shadow:0 6px 16px rgba(0,60,80,.25)}
.st-key-aiwin .aigrip{margin-left:auto;width:22px;height:14px;opacity:.7;background:radial-gradient(circle,#fff 1.5px,transparent 2px) 0 0/7px 7px}
.st-key-aiwin .aix{width:28px;height:28px;border-radius:50%;background:rgba(20,33,61,.20);position:relative;cursor:pointer;flex:none;transition:background .2s}
.st-key-aiwin .aix:hover{background:rgba([[COR_RGB]],.9)}
.st-key-aiwin .aix::before,.st-key-aiwin .aix::after{content:"";position:absolute;left:8px;right:8px;top:13px;height:2px;border-radius:2px;background:#fff;transform:rotate(45deg)}.st-key-aiwin .aix::after{transform:rotate(-45deg)}
.st-key-aiwin .aisum{display:flex;flex-direction:column;gap:8px;margin-top:.4rem}
.st-key-aiwin .aib{display:flex;gap:11px;align-items:flex-start;background:rgba([[LAG_RGB]],.08);border:1px solid rgba([[LAG_RGB]],.22);border-radius:16px;padding:10px 13px;font-size:.84rem;line-height:1.55;color:[[BODY]];box-shadow:inset 0 1px 0 #fff}
.st-key-aiwin .aib em{font-style:normal;font-size:.75rem;flex:none;color:[[COR_D]];font-weight:700;margin-top:2px}
.st-key-aiwin .ainote{color:var(--mute);font-size:.8rem;line-height:1.55;margin:0 2px}
.st-key-aiwin .stButton>button{width:100%;justify-content:flex-start;text-align:left;background:linear-gradient(180deg,#fff,#EEF4FA);border:1px solid rgba([[LAG_RGB]],.28);border-radius:16px;padding:8px 13px;color:var(--ink);transform:none}
.st-key-aiwin .stButton>button p{font-size:.82rem;text-align:left}
.st-key-aiwin .stButton>button:hover{background:rgba([[LAG_RGB]],.10);border-color:var(--lag);color:var(--lag)}
.st-key-aiwin [data-baseweb="input"],.st-key-aiwin [data-baseweb="base-input"]{background:#fff!important;border:1px solid rgba([[LAG_RGB]],.4)!important;border-radius:16px!important}
.st-key-aiwin input{color:var(--ink)!important;font-size:.88rem}
.st-key-aiwin [data-testid="stForm"]{border:0;padding:0}
.st-key-aiwin .stFormSubmitButton>button{background:linear-gradient(180deg,rgba(255,255,255,.4),rgba(255,255,255,0) 55%),linear-gradient(135deg,[[LAG_L]],[[LAG]] 55%,[[LAG_D]]);border:0;color:#fff;font-weight:700;border-radius:14px;width:100%;justify-content:center;box-shadow:inset 0 1px 0 rgba(255,255,255,.7),0 8px 20px rgba([[LAG_RGB]],.35)}
.st-key-aiwin .chat{display:flex;flex-direction:column;gap:12px;margin:10px 0}
.st-key-aiwin .chat .you{align-self:flex-end;max-width:80%;background:linear-gradient(180deg,rgba(255,255,255,.35),rgba(255,255,255,0) 55%),linear-gradient(135deg,#FF8E7D,[[COR]]);color:#fff;font-weight:600;border-radius:18px 18px 4px 18px;padding:10px 16px;font-size:.88rem;box-shadow:inset 0 1px 0 rgba(255,255,255,.6),0 6px 16px rgba([[COR_RGB]],.30)}
.st-key-aiwin .chat .box{background:#fff;border:1px solid rgba([[LAG_RGB]],.25);border-radius:4px 18px 18px 18px;padding:14px 18px;box-shadow:inset 0 1px 0 #fff,0 6px 18px rgba(31,64,104,.08)}
.st-key-aiwin .chat .ans b{display:block;font-size:.95rem;line-height:1.55;margin-bottom:6px;color:var(--ink)}.st-key-aiwin .chat .m{color:var(--mute);font-size:.82rem;line-height:1.55;margin-top:4px}
@media (prefers-reduced-motion:reduce){.kpi,#tx-fab,.st-key-aiwin{animation:none!important}.kpi::after,#tx-fab::after{display:none}}
@media (max-width:760px){.block-container{padding:1rem .8rem}.kpi .v{font-size:1.5rem}}
/* ===================== JET BLACK / CERULEAN / NEON ROSE ===================== */
:root{color-scheme:dark;--bg:#0A0A0A;--panel:#121212;--panel2:#181818;--text:#F5F5F5;--muted:#A6A6A6;--cerulean:#007BA7;--rose:#FF2D95;--line:rgba(0,123,167,.22)}
html,body,.stApp,[data-testid="stAppViewContainer"]{background:#0A0A0A!important;color:#F5F5F5!important}
.stApp{background:radial-gradient(ellipse at 8% 0%,rgba(0,123,167,.13),transparent 36%),radial-gradient(ellipse at 96% 12%,rgba(255,45,149,.095),transparent 34%),#0A0A0A!important}
.stApp::before{display:block!important;z-index:0!important;background:radial-gradient(560px 370px at 8% 0%,rgba(0,123,167,.13),transparent 72%),radial-gradient(540px 390px at 96% 16%,rgba(255,45,149,.10),transparent 72%)!important}
.stApp::after{display:none!important}
.block-container{max-width:1480px;padding-top:2rem;padding-bottom:3rem}
[data-testid="stVerticalBlockBorderWrapper"],.card,.explain .c,.rec,.kpi,.short .b{background:linear-gradient(145deg,rgba(22,22,22,.98),rgba(15,15,15,.99))!important;border:1px solid rgba(0,123,167,.20)!important;outline:0!important;border-radius:13px!important;box-shadow:0 8px 28px rgba(0,0,0,.38),inset 0 1px 0 rgba(255,255,255,.025)!important;color:#D1D1D1!important;transition:border-color .25s ease,box-shadow .25s ease,transform .25s ease}
[data-testid="stVerticalBlockBorderWrapper"]::before,.kpi::before,.kpi::after{display:none!important}
[data-testid="stVerticalBlockBorderWrapper"]:hover,.kpi:hover,.rec:hover{border-color:rgba(255,45,149,.55)!important;box-shadow:0 0 0 1px rgba(255,45,149,.08),0 0 23px rgba(255,45,149,.13),0 12px 32px rgba(0,0,0,.48)!important;transform:translateY(-2px)!important}
.brand .w,.hero .h1,.secwrap .h2,.kpi .v,.rec .nm,.card p,.card li,.explain p,.short .b,.stMarkdown,.stText,[data-testid="stMarkdownContainer"]{color:#F5F5F5!important}
.hero .h1,.kpi .v{background:none!important;-webkit-background-clip:initial!important;background-clip:initial!important;color:#F5F5F5!important;filter:none!important}
.hero .h1{text-shadow:0 0 24px rgba(0,123,167,.20)!important}
.hero .sub,.brand .s,.kpi .l,.kpi .n,.rec .mt,.rec .sc,.explain p,.note,.foot,.kick2{color:#A6A6A6!important}
.hero .stripe{background:linear-gradient(90deg,#007BA7,#FF2D95)!important;border:0!important;box-shadow:0 0 14px rgba(0,123,167,.42),0 0 12px rgba(255,45,149,.24)!important;height:3px;width:66px}
.kick{color:#FF2D95!important}
.kpi{border-top:2px solid rgba(0,123,167,.82)!important;padding:17px 18px!important}
.kpi .v{font-size:1.9rem!important;font-weight:650!important;text-shadow:0 0 17px rgba(0,123,167,.20)}
[data-testid="stExpander"],div[data-testid="stRadio"] [role="radiogroup"]{background:#121212!important;border:1px solid #303030!important;border-radius:10px!important;box-shadow:none!important}
div[data-testid="stRadio"] label{border-radius:6px!important}
div[data-testid="stRadio"] label p,button[role="tab"] p{color:#B5B5B5!important}
div[data-testid="stRadio"] label:has(input:checked){background:rgba(0,123,167,.15)!important;border:1px solid rgba(0,123,167,.68)!important;box-shadow:0 0 15px rgba(0,123,167,.14)!important}
div[data-testid="stRadio"] label:has(input:checked) p{color:#65C8EA!important}
.stButton>button,.stDownloadButton>button,.stFormSubmitButton>button{background:#151515!important;border:1px solid #383838!important;border-radius:7px!important;color:#F5F5F5!important;box-shadow:none!important;transition:all .22s ease}
.stButton>button:hover,.stDownloadButton>button:hover,.stFormSubmitButton>button:hover{background:#171D21!important;border-color:#007BA7!important;color:#65C8EA!important;box-shadow:0 0 17px rgba(0,123,167,.20)!important}
[data-baseweb="input"],[data-baseweb="select"]>div,[data-baseweb="base-input"],textarea,[data-baseweb="popover"] [role="listbox"]{background:#101010!important;color:#F5F5F5!important;border-color:#343434!important;border-radius:7px!important}
input,textarea,[data-baseweb="select"] *{color:#F5F5F5!important}
[data-baseweb="tab-list"]{border-color:#303030!important}button[role="tab"][aria-selected="true"] p{color:#FF2D95!important}
[data-baseweb="tab-highlight"]{background:#FF2D95!important;box-shadow:0 0 10px rgba(255,45,149,.65)!important}
.note{background:#121212!important;border:1px solid rgba(0,123,167,.30)!important;border-radius:8px!important}
.chips span{background:rgba(255,45,149,.09)!important;color:#FF78B8!important;border:1px solid rgba(255,45,149,.30)!important;border-radius:5px!important}
.rec .rk,.explain .c.k .h{color:#35A9D1!important}.rec .sc b,.card h4,.explain .h{color:#FF78B8!important}
.num{background:rgba(0,123,167,.15)!important;color:#65C8EA!important;box-shadow:none!important;border:1px solid rgba(0,123,167,.38)!important;border-radius:5px!important}
#tx-fab{background:#111B20!important;color:#FF78B8!important;border:1px solid rgba(255,45,149,.58)!important;box-shadow:0 0 20px rgba(255,45,149,.17)!important;animation:none!important;border-radius:8px!important}
#tx-fab::after{display:none!important}
.st-key-aiwin{background:#101010!important;color:#F5F5F5!important;border:1px solid rgba(0,123,167,.45)!important;box-shadow:0 18px 55px rgba(0,0,0,.78),0 0 25px rgba(0,123,167,.10)!important;border-radius:12px!important}
.st-key-aiwin .aihead{background:linear-gradient(100deg,#08202A,#24101B)!important;color:#FF78B8!important;box-shadow:inset 0 -1px 0 rgba(255,45,149,.24)!important}
.st-key-aiwin .aiico{color:#65C8EA!important;background:#102B37!important;box-shadow:0 0 14px rgba(0,123,167,.18)!important}
.st-key-aiwin .aib,.st-key-aiwin .chat .box{background:#181818!important;border:1px solid #383838!important;color:#D1D1D1!important;box-shadow:none!important;border-radius:8px!important}
.st-key-aiwin .chat .ans b{color:#F5F5F5!important}.st-key-aiwin .chat .m{color:#A6A6A6!important}
.st-key-aiwin .stButton>button,.st-key-aiwin [data-baseweb="input"],.st-key-aiwin [data-baseweb="base-input"]{background:#121212!important;color:#F5F5F5!important}
[data-testid="stDataFrame"],[data-testid="stTable"]{background:#121212!important}
[data-testid="stAlert"]{background:#141414!important;color:#F5F5F5!important;border:1px solid #383838!important}
.js-plotly-plot .plotly .xtick text,.js-plotly-plot .plotly .ytick text,.js-plotly-plot .plotly .legend text{fill:#B5B5B5!important}
.js-plotly-plot .plotly .gridlayer path{stroke:rgba(150,150,150,.15)!important}
/* ===================== CUSTOM MOUSE POINTER (assets/arrow.cur) ===================== */
html,body,body *{cursor:url(data:image/x-icon;base64,[[CURSOR]]) 2 2,auto!important}
body input,body textarea,body [contenteditable="true"]{cursor:text!important}
</style>"""
    for k_, v_ in P.items():
        css_ = css_.replace("[[" + k_ + "]]", v_)
    if not P["CURSOR"]:
        css_ = re.sub(r"html,body,body \*\{cursor:url\(data:image/x-icon;base64,\) 2 2,auto!important\}\n", "", css_)
    if not P["FONT"]:
        css_ = re.sub(r"@font-face\{font-family:'SpaceGrotesk';src:url\(data:font/ttf;base64,\)[^\n]*\n", "", css_)
    return css_


AI_JS = r"""
(function(){
var d=document, b=d.body;
if(!d.getElementById('tx-fab')){
  var f=d.createElement('div'); f.id='tx-fab'; f.title='Ask the data'; f.innerHTML='<span>Ask AI</span><i></i>'; b.appendChild(f);
  f.addEventListener('click',function(){ b.classList.toggle('ai-open'); });
}
var drag=null;
function win(){ return d.querySelector('.st-key-aiwin'); }
d.addEventListener('pointerdown',function(e){
  var t=e.target; if(!t||!t.closest) return;
  var h=t.closest('.aihead'); if(!h||t.closest('.aix')) return;
  var w=win(); if(!w) return; var r=w.getBoundingClientRect();
  drag={dx:e.clientX-r.left, dy:e.clientY-r.top};
  w.style.left=r.left+'px'; w.style.top=r.top+'px'; w.style.right='auto'; w.style.bottom='auto';
  w.classList.add('dragging'); e.preventDefault();
});
d.addEventListener('pointermove',function(e){
  if(!drag) return; var w=win(); if(!w) return;
  var x=Math.min(Math.max(0,e.clientX-drag.dx),window.innerWidth-90), y=Math.min(Math.max(0,e.clientY-drag.dy),window.innerHeight-70);
  w.style.left=x+'px'; w.style.top=y+'px';
});
d.addEventListener('pointerup',function(){ if(drag){ var w=win(); if(w) w.classList.remove('dragging'); drag=null; } });
d.addEventListener('click',function(e){ if(e.target.closest&&e.target.closest('.aix')) b.classList.remove('ai-open'); });
})();
"""


# ==================================================================================================
# 2a. DATA
# ==================================================================================================
DATA_FILE = BASE / "data" / "tourism_cleaned.csv"
MODEL_DIR = BASE / "models"
MONTHS = list(calendar.month_abbr)[1:]
MODE_ORDER = ["Business", "Couples", "Family", "Friends", "Solo"]


def load_clean() -> pd.DataFrame:
    df = pd.read_csv(DATA_FILE, parse_dates=["VisitDate"])
    df["MonthName"] = df["VisitMonth"].map(lambda m: calendar.month_abbr[m])
    df["IsDomestic"] = df["UserCountry"].eq("Indonesia")
    df["Period"] = (df["VisitDate"] >= "2020-03-01").map({True: "Post-Mar-2020 (COVID era)", False: "Pre-COVID"})
    return df


# ==================================================================================================
# 2b. FILTERS
# ==================================================================================================
@dataclass
class FilterState:
    year_start: int | None = None
    year_end: int | None = None
    continents: list[str] = field(default_factory=list)
    countries: list[str] = field(default_factory=list)
    types: list[str] = field(default_factory=list)
    modes: list[str] = field(default_factory=list)
    locations: list[str] = field(default_factory=list)

    def active_count(self, ymin: int, ymax: int) -> int:
        return int((self.year_start is not None and (self.year_start > ymin or self.year_end < ymax))
                   + bool(self.continents) + bool(self.countries) + bool(self.types) + bool(self.modes) + bool(self.locations))

    def summary(self) -> list[str]:
        out = []
        if self.year_start is not None: out.append(f"{self.year_start} - {self.year_end}")
        for lab, v in [("Continent", self.continents), ("Country", self.countries), ("Type", self.types),
                       ("Mode", self.modes), ("Location", self.locations)]:
            if v: out.append(f"{lab}: " + ", ".join(v))
        return out


def apply_filters(df: pd.DataFrame, f: FilterState) -> pd.DataFrame:
    m = pd.Series(True, index=df.index)
    if f.year_start is not None: m &= df["VisitYear"].between(f.year_start, f.year_end)
    if f.continents: m &= df["UserContinent"].isin(f.continents)
    if f.countries: m &= df["UserCountry"].isin(f.countries)
    if f.types: m &= df["AttractionType"].isin(f.types)
    if f.modes: m &= df["VisitMode"].isin(f.modes)
    if f.locations: m &= df["AttractionLocation"].isin(f.locations)
    return df[m]


# ==================================================================================================
# 2c. KPIs
# ==================================================================================================
def headline_kpis(df: pd.DataFrame) -> dict:
    n = len(df)
    return {"visits": n, "users": df["UserId"].nunique(), "attractions": df["AttractionId"].nunique(),
            "avg_rating": df["Rating"].mean(), "pct_45": (df["Rating"] >= 4).mean(), "pct_low": (df["Rating"] <= 2).mean(),
            "pct_domestic": df["IsDomestic"].mean(), "countries": df["UserCountry"].nunique(),
            "top_attraction": df["Attraction"].value_counts().idxmax(), "top_country": df["UserCountry"].value_counts().idxmax(),
            "peak_month": df["MonthName"].value_counts().idxmax()}


def attraction_scorecard(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["Attraction", "AttractionType", "AttractionTheme", "AttractionLocation"]).agg(
        Visits=("Rating", "size"), AvgRating=("Rating", "mean"), PctLow=("Rating", lambda s: (s <= 2).mean()),
        Pct5=("Rating", lambda s: (s == 5).mean())).reset_index()
    g["Share"] = g["Visits"] / g["Visits"].sum()
    return g.sort_values("Visits", ascending=False).reset_index(drop=True)


def mode_lift(df: pd.DataFrame, modes: list[str]) -> pd.DataFrame:
    overall = df["VisitMode"].value_counts(normalize=True).reindex(modes).fillna(0)
    ct = pd.crosstab(df["Attraction"], df["VisitMode"], normalize="index").reindex(columns=modes).fillna(0)
    return ct / overall.replace(0, float("nan"))


# ==================================================================================================
# 3. AI ASSISTANT  - every page has its own questions; every answer is computed from the data / saved models
# ==================================================================================================
INTENTS: list[dict] = []
BY_ID: dict[str, dict] = {}


def intent(id_, pages, label, kw, skip=()):
    """Register a question type. `kw` = keywords for typed questions; `skip` = entity filters the answer handles itself ('all' = none)."""
    def deco(fn):
        it = dict(id=id_, pages=pages, label=label, kw=kw, skip=set(skip), fn=fn)
        INTENTS.append(it); BY_ID[id_] = it
        return fn
    return deco


def _r(answer, metrics=None, interp="", table=None):
    return {"answer": answer, "metrics": metrics or [], "interpretation": interp, "table": table}


# ---------- understanding names typed by the user (country, place, month, year, travel style, area, type) ----------
_STOP = {"beach", "temple", "national", "park", "bali", "museum", "island", "waterfall", "village", "city", "square", "road", "forest", "sanctuary",
         "volcano", "cave", "palace", "castle", "rice", "terrace", "reflexology", "massage", "colorful", "ballet", "ullen", "water",
         "yogyakarta", "malang", "java", "jogja", "indonesia", "tempo"}
_ALIAS = {"australians": "Australia", "indians": "India", "british": "United Kingdom", "americans": "United States", "germans": "Germany", "french": "France", "chinese": "China",
          "japanese": "Japan", "singaporeans": "Singapore", "malaysians": "Malaysia", "dutch": "Netherlands", "russians": "Russia", "koreans": "South Korea",
          "uk": "United Kingdom", "britain": "United Kingdom", "england": "United Kingdom", "usa": "United States", "america": "United States", "uae": "United Arab Emirates"}
_MODEW = {"business": "Business", "couple": "Couples", "couples": "Couples", "honeymoon": "Couples", "family": "Family", "families": "Family",
          "friends": "Friends", "friend": "Friends", "solo": "Solo", "alone": "Solo"}
_MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
_MABBR = {m.lower(): i for i, m in enumerate(calendar.month_abbr) if m and m != "May"}


def detect_entities(ql: str, A: pd.DataFrame) -> dict:
    ent: dict = {}
    have = set(A.UserCountry.unique())
    for c in sorted(have, key=len, reverse=True):
        if re.search(rf"\b{re.escape(c.lower())}\b", ql):
            ent["country"] = c; break
    else:
        for k_, v_ in _ALIAS.items():
            if re.search(rf"\b{k_}\b", ql) and v_ in have:
                ent["country"] = v_; break
    names = A.Attraction.unique()
    short_ = {n: re.split(r" - | \(", n)[0].lower() for n in names}
    for n, sn in short_.items():
        if sn in ql:
            ent["attraction"] = n; break
    else:
        toks: dict = {}
        for n in names:
            for w in re.findall(r"[a-z]+", n.lower()):
                if len(w) >= 4 and w not in _STOP:
                    toks.setdefault(w, set()).add(n)
        for w, ns in toks.items():
            if len(ns) == 1 and re.search(rf"\b{w}\b", ql):
                ent["attraction"] = next(iter(ns)); break
    types = []
    for t in A.AttractionType.unique():
        stem = re.sub(r"(es|s)$", "", t.lower())
        if len(stem) >= 4 and stem in ql:
            types.append(t)
    if re.search(r"\btemples?\b", ql) and "Religious Sites" in set(A.AttractionType):
        types.append("Religious Sites")
    if types:
        ent["type"] = sorted(set(types))
    for loc in A.AttractionLocation.unique():
        if re.search(rf"\b{loc.split()[0].lower()}\b", ql) or (loc == "Yogyakarta" and re.search(r"\bjogja\b", ql)):
            ent["location"] = loc; break
    m = re.search(r"\b(in|during|for|of|on|every)\s+may\b", ql)
    if m:
        ent["month"] = 5
    else:
        for w, i in {**_MONTHS, **_MABBR}.items():
            if w != "may" and re.search(rf"\b{w}\b", ql):
                ent["month"] = i; break
    y = re.search(r"\b(201[3-9]|202[0-2])\b", ql)
    if y:
        ent["year"] = int(y.group(1))
    if "attraction" in ent:
        ent.pop("type", None); ent.pop("location", None)
    modes = {md for w, md in _MODEW.items() if re.search(rf"\b{w}\b", ql)}
    if len(modes) == 1:
        ent["mode"] = next(iter(modes))
    return ent


def apply_entities(d: pd.DataFrame, ent: dict, skip=()) -> tuple[pd.DataFrame, list[str]]:
    if "all" in skip:
        return d, []
    scope = []
    if "country" in ent and "country" not in skip:
        d = d[d.UserCountry == ent["country"]]; scope.append(ent["country"])
    if "attraction" in ent and "attraction" not in skip:
        d = d[d.Attraction == ent["attraction"]]; scope.append(ent["attraction"])
    if "type" in ent and "type" not in skip:
        d = d[d.AttractionType.isin(ent["type"])]; scope.append("/".join(ent["type"]))
    if "location" in ent and "location" not in skip:
        d = d[d.AttractionLocation == ent["location"]]; scope.append(ent["location"])
    if "month" in ent and "month" not in skip:
        d = d[d.VisitMonth == ent["month"]]; scope.append(calendar.month_name[ent["month"]])
    if "year" in ent and "year" not in skip:
        d = d[d.VisitYear == ent["year"]]; scope.append(str(ent["year"]))
    if "mode" in ent and "mode" not in skip:
        d = d[d.VisitMode == ent["mode"]]; scope.append(f"{ent['mode']} travellers")
    return d, scope


def _profile(d: pd.DataFrame, total: int, scope: list[str]) -> dict:
    """Default answer when the question just names something (a country, a place, a month...)."""
    name = " · ".join(scope)
    sc = attraction_scorecard(d)
    top_mode = d.VisitMode.value_counts(normalize=True)
    metrics = [f"Most common travel style: {top_mode.index[0]} ({top_mode.iloc[0]:.0%})",
               f"Busiest month: {d.groupby(['VisitMonth', 'MonthName']).size().idxmax()[1]}"]
    return _r(f"{name}: {len(d):,} visits ({len(d) / total:.1%} of the current selection), average rating {d.Rating.mean():.2f}.", metrics,
              f"Most visited place here: {sc.iloc[0].Attraction}.", sc.head(6)[["Attraction", "Visits", "AvgRating"]])


def _score(it: dict, ql: str, page: str) -> float:
    s = float(sum(1 for k_ in it["kw"] if k_ in ql))
    if isinstance(it["label"], str) and ql.strip(" ?.!") == it["label"].lower().strip(" ?.!"):
        s += 10
    return s + (0.4 if page in it["pages"] else 0.0)


def answer(q: str, df: pd.DataFrame, X: dict, intent_id: str | None = None) -> dict:
    if df.empty:
        return _r("No visits match the current filters.", [], "Widen or reset the filters.")
    ql = q.lower()
    ent = detect_entities(ql, X["all"])
    it = BY_ID.get(intent_id) if intent_id else None
    if it is None:
        best, cand = max(((_score(i, ql, X["page"]), i) for i in INTENTS), key=lambda t: t[0])
        it = cand if best >= 1 else None
    if it is None:
        if ent:
            d, scope = apply_entities(df, ent)
            if d.empty:
                return _r(f"No visits for {' · '.join(scope)} in the current filters.", [], "Widen or reset the filters.")
            return _profile(d, len(df), scope)
        ex = [_label(BY_ID[i], X, df) for i in PAGE_QUESTIONS[X["page"]][:3]]
        return _r("I did not understand that one. I can answer questions about this page, for example:", [f"- {e}" for e in ex],
                  "You can also name a country, a place, a month or a travel style, e.g. 'How happy are visitors from India?'")
    d, scope = apply_entities(df, ent, it["skip"] | ({"mode"} if it["id"] in ("mode_mix", "mode_places", "country_modes") else set()))
    if d.empty:
        return _r(f"No visits for {' · '.join(scope)} in the current filters.", [], "Widen or reset the filters, or try another name.")
    res = it["fn"](d, ent, X)
    if scope:
        res["metrics"] = [f"Looking only at: {' · '.join(scope)}"] + res["metrics"]
    return res


def _label(it: dict, X: dict, df: pd.DataFrame) -> str:
    return it["label"](X, df) if callable(it["label"]) else it["label"]


def _top_country(df): return df.UserCountry.value_counts().index[0]
def _busiest_month(df): return int(df.groupby("VisitMonth").size().idxmax())
def _pl_country(X, ent): return ent.get("country") or X["ss"].get("pl_country") or "Australia"
def _pl_month(X, ent): return ent.get("month") or X["ss"].get("pl_month") or 8
def _pl_mode(X, ent):
    m = ent.get("mode") or X["ss"].get("pl_mode")
    return None if m in (None, "Not sure") else m


# ============================ BIG PICTURE ============================
@intent("totals", ["Big Picture"], "How many visits and tourists are there?", ["how many", "total", "number of", "tourists", "records", "how big", "size"])
def _i_totals(d, ent, X):
    one = (d.groupby("UserId").size() == 1).mean()
    return _r(f"{len(d):,} visits by {d.UserId.nunique():,} tourists, covering {d.Attraction.nunique()} place{"s" if d.Attraction.nunique() != 1 else ""} and {d.UserCountry.nunique()} home countr{"ies" if d.UserCountry.nunique() != 1 else "y"}.",
              [f"Years: {d.VisitYear.min()} to {d.VisitYear.max()}", f"Average rating: {d.Rating.mean():.2f} out of 5", f"{one:.0%} of tourists rated only one place"],
              ("Most" if one > .5 else "Many") + " tourists appear only once, so personal history is rarely available to the recommender.")


@intent("happy", ["Big Picture"], "How happy are visitors overall?", ["happy", "how happy", "satisf", "how satisfied", "overall rating", "average rating", "how good", "enjoy", "stars", "how well rated", "rate the"])
def _i_happy(d, ent, X):
    dist = d.Rating.value_counts(normalize=True).sort_index(ascending=False)
    t = pd.DataFrame({"Stars": [f"{int(i)} star" for i in dist.index], "Share of visits": [f"{v:.1%}" for v in dist.values]})
    return _r(f"The average rating is {d.Rating.mean():.2f} out of 5; {(d.Rating >= 4).mean():.0%} of visits are rated 4 or 5 stars.",
              [f"{(d.Rating <= 2).mean():.1%} are rated 1 or 2 stars"], "Ratings lean high, so a 4.0 here is a fairly ordinary score.", t)


@intent("most_visited", ["Big Picture", "Places"], "Which attraction is the most visited?", ["most visited", "popular", "busiest place", "top attraction", "biggest place", "most popular"])
def _i_most(d, ent, X):
    sc = attraction_scorecard(d); r = sc.iloc[0]
    return _r(f"{r.Attraction} is the most visited place with {int(r.Visits):,} visits ({r.Share:.1%} of the selection).", [f"The top 5 places hold {sc.head(5).Share.sum():.0%} of visits"],
              "Visits are concentrated in a few places, which makes plain popularity a strong baseline for any recommender.", sc.head(8)[["Attraction", "Visits", "AvgRating"]])


@intent("big_group", ["Big Picture"], "Who is the biggest group of visitors?", ["biggest group", "largest group", "who visits", "main visitors", "typical visitor", "who are", "who comes"])
def _i_group(d, ent, X):
    g = d.groupby(["UserContinent", "VisitMode"]).size().sort_values(ascending=False).head(6)
    t = pd.DataFrame({"Visitors from": [i[0] for i in g.index], "Travelling as": [i[1] for i in g.index], "Share of visits": [f"{v / len(d):.1%}" for v in g.values]})
    return _r(f"The biggest single group is {g.index[0][0]} visitors travelling as {g.index[0][1]} ({g.iloc[0] / len(d):.0%} of visits).",
              [f"Top 3 groups together: {g.head(3).sum() / len(d):.0%}"], "This is the same flow you see in the first chart of the Big Picture page.", t)


@intent("mode_mix", ["Big Picture", "Visitors"], "What is the travel style mix?", ["travel style", "visit mode", "mode mix", "how do people travel", "style mix"], skip=("mode",))
def _i_mode(d, ent, X):
    v = d.VisitMode.value_counts(normalize=True).rename_axis("Travel style").reset_index(name="Share")
    t = v.assign(Share=v.Share.map(lambda x: f"{x:.1%}"))
    return _r(f"{v.iloc[0]['Travel style']} is the most common travel style ({v.iloc[0].Share:.0%}); {v.iloc[-1]['Travel style']} is the least ({v.iloc[-1].Share:.1%}).", [],
              f"Business is {v.set_index('Travel style').Share.get('Business', 0):.1%} of visits, so any model of that style has very little data.", t)


@intent("concentration", ["Big Picture"], "How concentrated are the visits?", ["concentrat", "top 5", "top five", "share of visits", "dominate", "few places", "spread"])
def _i_conc(d, ent, X):
    sc = attraction_scorecard(d); n = len(sc)
    rows = [(k_, sc.head(k_).Share.sum()) for k_ in (1, 3, 5, 10) if k_ <= n]
    t = pd.DataFrame({"Top places": [f"Top {k_}" for k_, _ in rows], "Share of all visits": [f"{v:.0%}" for _, v in rows]})
    return _r(f"The top 5 places receive {sc.head(5).Share.sum():.0%} of all visits; the single busiest takes {sc.iloc[0].Share:.0%}.", [f"{n} places in this selection"],
              "A few places carry most of the traffic, while many others are quiet.", t)


@intent("domestic", ["Big Picture", "Visitors"], "How do domestic and international visitors differ?", ["domestic", "international", "foreign", "local visitors", "indonesian"])
def _i_dom(d, ent, X):
    g = d.groupby("IsDomestic").agg(Visits=("Rating", "size"), AvgRating=("Rating", "mean")).rename(index={True: "Domestic (Indonesia)", False: "International"})
    t = g.reset_index().rename(columns={"IsDomestic": "Group"}).round(2)
    both = d.IsDomestic.any() and (~d.IsDomestic).any()
    interp = (f"Share travelling as Family or Friends: {d[d.IsDomestic].VisitMode.isin(['Family', 'Friends']).mean():.0%} domestic vs "
              f"{d[~d.IsDomestic].VisitMode.isin(['Family', 'Friends']).mean():.0%} international.") if both else "Only one of the two groups is present in the current selection."
    return _r(f"{d.IsDomestic.mean():.1%} of visits are domestic. Average rating: {g.AvgRating.get('Domestic (Indonesia)', float('nan')):.2f} domestic vs {g.AvgRating.get('International', float('nan')):.2f} international.",
              [f"Domestic visits: {int(d.IsDomestic.sum()):,}"], interp, t)


# ============================ PLACES ============================
@intent("best_rated", ["Places"], "Which attraction has the best rating?", ["best rating", "best rated", "highest rated", "top rated", "happiest place", "highest rating", "best attraction", "rated best", "rate best", "best places", "best place", "top places"])
def _i_best(d, ent, X):
    sc = attraction_scorecard(d); s = sc[sc.Visits >= 100].sort_values("AvgRating", ascending=False)
    s = s if len(s) else sc.sort_values("AvgRating", ascending=False); r = s.iloc[0]
    return _r(f"{r.Attraction} has the best average rating ({r.AvgRating:.2f}), among places with 100+ visits.", [f"Visits: {int(r.Visits):,}", f"Share of 1-2 star ratings: {r.PctLow:.1%}"],
              "Ratings are high overall, so small gaps matter.", s.head(8)[["Attraction", "Visits", "AvgRating"]].round(2))


@intent("worst_rated", ["Places"], "Which attraction has the lowest rating?", ["worst", "lowest rat", "lowest-rated", "least happy", "poorly", "disappoint", "unhappy", "weakest"])
def _i_worst(d, ent, X):
    sc = attraction_scorecard(d); s = sc[sc.Visits >= 100].sort_values("AvgRating")
    s = s if len(s) else sc.sort_values("AvgRating"); r = s.iloc[0]
    return _r(f"{r.Attraction} has the lowest average rating ({r.AvgRating:.2f}), among places with 100+ visits.", [f"{r.PctLow:.0%} of its visits are rated 1-2 stars", f"Overall average is {d.Rating.mean():.2f}"],
              "Check the type of place and who visits it before drawing conclusions.", s.head(8)[["Attraction", "Visits", "AvgRating"]].round(2))


@intent("gems", ["Places"], "Which places are hidden gems?", ["hidden gem", "gems", "underrated", "undiscovered", "quiet but", "lesser known", "less crowded but"])
def _i_gems(d, ent, X):
    sc = attraction_scorecard(d); mv, mr = sc.Visits.median(), sc.AvgRating.median()
    g = sc[(sc.Visits < mv) & (sc.AvgRating >= mr)].sort_values("AvgRating", ascending=False)
    if g.empty:
        return _r("No hidden gems in this selection.", [], "Try widening the filters.")
    return _r(f"{len(g)} places are hidden gems (fewer visitors than typical, but rated above typical): {', '.join(g.head(3).Attraction)}.", [f"Typical visits: {mv:,.0f}; typical rating: {mr:.2f}"],
              "These are good picks for visitors who want to avoid crowds.", g[["Attraction", "Visits", "AvgRating"]].round(2))


@intent("overhyped", ["Places"], "Which places are busy but only average?", ["busy but", "overrated", "crowded but", "overhyped", "not worth", "average but busy"])
def _i_hype(d, ent, X):
    sc = attraction_scorecard(d); mv, mr = sc.Visits.median(), sc.AvgRating.median()
    g = sc[(sc.Visits >= mv) & (sc.AvgRating < mr)].sort_values("Visits", ascending=False)
    if g.empty:
        return _r("No place is both busy and below-average in this selection.", [], "Good news: the busy places are also well rated.")
    return _r(f"{len(g)} busy places are rated below typical: {', '.join(g.head(3).Attraction)}.", [f"Typical rating: {mr:.2f}"], "Busy does not mean loved.", g[["Attraction", "Visits", "AvgRating"]].round(2))


@intent("type_best", ["Places"], "Which type of place is rated best?", ["type of place", "kind of place", "category", "categories", "which type", "types of"])
def _i_type(d, ent, X):
    t = d.groupby("AttractionType").agg(Visits=("Rating", "size"), AvgRating=("Rating", "mean")).reset_index().sort_values("AvgRating", ascending=False).round(2)
    return _r(f"{t.iloc[0].AttractionType} are rated highest ({t.iloc[0].AvgRating:.2f}); {t.iloc[-1].AttractionType} lowest ({t.iloc[-1].AvgRating:.2f}).", [f"{len(t)} types of place"],
              "Compare the dot chart on the Places page for the same story.", t)


@intent("area", ["Places"], "Which area is the happiest: Bali, Malang or Yogyakarta?", ["which area", "which location", "which region", "compare areas", "by area", "each area", "three areas"], skip=("location",))
def _i_area(d, ent, X):
    t = d.groupby("AttractionLocation").agg(Visits=("Rating", "size"), AvgRating=("Rating", "mean")).reset_index().sort_values("Visits", ascending=False).round(2)
    top = {a: attraction_scorecard(d[d.AttractionLocation == a]).iloc[0].Attraction for a in t.AttractionLocation}
    t["Busiest place"] = t.AttractionLocation.map(top)
    h = t.sort_values("AvgRating", ascending=False).iloc[0]
    return _r(f"{t.iloc[0].AttractionLocation} gets the most visits ({t.iloc[0].Visits / len(d):.0%}); {h.AttractionLocation} has the highest average rating ({h.AvgRating:.2f}).", [], "The three areas are different in size, so compare ratings and visits together.", t)


@intent("mode_places", ["Places"], "Which places does each travel style prefer?", ["where do", "families go", "couples go", "solo go", "friends go", "prefer", "favourite place", "travellers like"], skip=("mode",))
def _i_modeplaces(d, ent, X):
    mode = ent.get("mode")
    if mode:
        s = d[d.VisitMode == mode]
        if s.empty:
            return _r(f"No {mode} visits in this selection.")
        sc = attraction_scorecard(s); lift = (s.Attraction.value_counts(normalize=True) / d.Attraction.value_counts(normalize=True)).dropna()
        sc["Over-index"] = sc.Attraction.map(lift).round(2)
        return _r(f"{mode} travellers go most to {sc.iloc[0].Attraction}; they over-index at {lift.idxmax()} ({lift.max():.1f}x the overall mix).",
                  [f"{len(s):,} {mode} visits ({len(s) / len(d):.0%} of the selection)"], "'Over-index' above 1.0 means that place is more popular with this group than with everyone.",
                  sc.head(6)[["Attraction", "Visits", "AvgRating", "Over-index"]].round(2))
    rows = [(m, attraction_scorecard(d[d.VisitMode == m]).iloc[0].Attraction) for m in MODE_ORDER if (d.VisitMode == m).any()]
    t = pd.DataFrame(rows, columns=["Travelling as", "Favourite place"])
    return _r("Each travel style has its own favourite place (table below).", [], "Ask about one style, e.g. 'Where do families go?', to see its top places.", t)


@intent("place_audience", ["Places"], lambda X, df: f"Who visits {X['ss'].get('pl_pick') or attraction_scorecard(df).iloc[0].Attraction}?", ["who visits", "audience", "who goes", "visitors of", "who comes to"], skip=("attraction",))
def _i_aud(d, ent, X):
    sc = attraction_scorecard(d)
    place = ent.get("attraction") or X["ss"].get("pl_pick") or sc.iloc[0].Attraction
    s = d[d.Attraction == place]
    if s.empty:
        return _r(f"No visits to {place} in this selection.")
    mix = s.VisitMode.value_counts(normalize=True); cty = s.UserCountry.value_counts().head(3)
    t = pd.DataFrame({"Top home countries": cty.index, "Visits": cty.values})
    return _r(f"{place} has {len(s):,} visits, average rating {s.Rating.mean():.2f}. Most common style: {mix.index[0]} ({mix.iloc[0]:.0%}).", [f"Top home country: {cty.index[0]}", f"Busiest month: {s.groupby(['VisitMonth', 'MonthName']).size().idxmax()[1]}"],
              "Pick another place in the audience chart to compare.", t)


# ============================ VISITORS ============================
@intent("countries", ["Visitors", "Big Picture"], "Which countries send the most visitors?", ["countries", "market", "which country", "where do visitors come", "from which", "source"], skip=("country",))
def _i_countries(d, ent, X):
    c = d.UserCountry.value_counts().rename_axis("Country").reset_index(name="Visits"); c["Share"] = (c.Visits / len(d)).map(lambda v: f"{v:.1%}")
    return _r(f"{c.iloc[0].Country} sends the most visitors ({c.iloc[0].Visits / len(d):.0%}).", [f"Top 5 countries = {c.head(5).Visits.sum() / len(d):.0%} of visits", f"{len(c)} countries are represented"],
              "A few source markets drive most of the demand.", c.head(8))


@intent("continents", ["Visitors"], "Which continent sends the most visitors?", ["continent", "europe", "asia", "africa", "oceania", "america"], skip=("country",))
def _i_cont(d, ent, X):
    c = d.groupby("UserContinent").agg(Visits=("Rating", "size"), AvgRating=("Rating", "mean")).reset_index().sort_values("Visits", ascending=False)
    c["Share"] = (c.Visits / len(d)).map(lambda v: f"{v:.1%}"); h = c[c.Visits >= 100].sort_values("AvgRating", ascending=False).iloc[0]
    return _r(f"{c.iloc[0].UserContinent} is the biggest source ({c.iloc[0].Visits / len(d):.0%}); {h.UserContinent} visitors rate highest ({h.AvgRating:.2f}).", [],
              "Differences between continents are small compared with differences between places.", c.round(2))


def _country_table(d, min_visits=150):
    r = d.groupby("UserCountry").Rating.agg(["mean", "size"])
    for mv in (min_visits, 50, 20):
        t = r[r["size"] >= mv]
        if len(t) >= 3:
            return t.sort_values("mean", ascending=False), mv
    return r.sort_values("mean", ascending=False), 1


@intent("happiest_country", ["Visitors"], "Which country is the happiest?", ["happiest country", "countries rate", "most satisfied", "highest rating country", "which country rates", "country rate", "best rating country"], skip=("country",))
def _i_hc(d, ent, X):
    t, mv = _country_table(d)
    out = t.head(6).reset_index().rename(columns={"UserCountry": "Country", "mean": "AvgRating", "size": "Visits"}).round(2)
    return _r(f"Visitors from {t.index[0]} are the happiest ({t['mean'].iloc[0]:.2f}), among countries with {mv}+ visits.", [f"Overall average: {d.Rating.mean():.2f}"], "Small countries are excluded to avoid noisy averages.", out)


@intent("hardest_country", ["Visitors"], "Which country is hardest to please?", ["hardest to please", "least satisfied", "lowest rating country", "unhappiest country", "critical", "toughest", "strictest"], skip=("country",))
def _i_hardc(d, ent, X):
    t, mv = _country_table(d); t = t.sort_values("mean")
    out = t.head(6).reset_index().rename(columns={"UserCountry": "Country", "mean": "AvgRating", "size": "Visits"}).round(2)
    return _r(f"Visitors from {t.index[0]} give the lowest ratings ({t['mean'].iloc[0]:.2f}), among countries with {mv}+ visits.", [f"Overall average: {d.Rating.mean():.2f}"], "Cultural rating habits differ, so low scores do not always mean a worse trip.", out)


@intent("country_modes", ["Visitors"], "Which countries travel most as families?", ["travel as", "most as", "as family", "as families", "as couples", "as solo", "as friends", "for business", "business travel", "family travel", "couples travel", "solo travel"], skip=("country",))
def _i_cm(d, ent, X):
    mode = ent.get("mode") or "Family"
    r = d.groupby("UserCountry").VisitMode.agg(size="size", share=lambda s: (s == mode).mean())
    t = r[r["size"] >= 150].sort_values("share", ascending=False).head(6)
    if t.empty:
        return _r(f"Not enough visits per country to rank {mode} travel.")
    out = pd.DataFrame({"Country": t.index, f"Share travelling as {mode}": [f"{v:.0%}" for v in t.share], "Visits": t["size"].values})
    return _r(f"{t.index[0]} has the highest share of {mode} travellers ({t.share.iloc[0]:.0%}).", [f"Overall share of {mode}: {(d.VisitMode == mode).mean():.0%}"], "Ask the same for another style, e.g. 'Which countries travel most as couples?'.", out)


@intent("country_profile", ["Visitors"], lambda X, df: f"What do visitors from {_top_country(df)} like?", ["visitors from", "tourists from", "people from", "what do", "like to visit", "prefer", "profile of"], skip=("country",))
def _i_cp(d, ent, X):
    c = ent.get("country") or _top_country(d); s = d[d.UserCountry == c]
    if s.empty:
        return _r(f"No visits from {c} in this selection.")
    sc = attraction_scorecard(s); mode = s.VisitMode.value_counts(normalize=True)
    return _r(f"Visitors from {c}: {len(s):,} visits ({len(s) / len(d):.1%}), average rating {s.Rating.mean():.2f}. They like {sc.iloc[0].Attraction} most.",
              [f"Most common style: {mode.index[0]} ({mode.iloc[0]:.0%})", f"Busiest month: {s.groupby(['VisitMonth', 'MonthName']).size().idxmax()[1]}"], "Name another country to compare.", sc.head(6)[["Attraction", "Visits", "AvgRating"]].round(2))


# ============================ WHEN TO GO ============================
@intent("busiest", ["When to Go"], "Which month is the busiest?", ["busiest", "month", "season", "peak", "busy"])
def _i_busy(d, ent, X):
    m = d.groupby(["VisitMonth", "MonthName"]).size().rename("Visits").reset_index().sort_values("Visits", ascending=False)
    mm = d.groupby("VisitMonth").size(); hol = mm.index.isin([6, 7, 8, 12])
    interp = (f"Holiday months (Jun-Aug, Dec) average {mm[hol].mean() / mm[~hol].mean() - 1:+.0%} visits per month vs the other months.") if hol.any() and (~hol).any() else "Not enough months in this selection to compare holidays."
    return _r(f"{m.iloc[0].MonthName} is the busiest month ({int(m.iloc[0].Visits):,} visits); {m.iloc[-1].MonthName} is the quietest ({int(m.iloc[-1].Visits):,}).", [f"Spread: {(m.Visits.max() - m.Visits.min()) / m.Visits.mean():.0%} of the monthly mean"], interp, m[["MonthName", "Visits"]].head(6))


@intent("avoid_crowds", ["When to Go"], "When is the best time to avoid crowds?", ["avoid crowd", "quiet", "quietest", "least crowded", "less crowded", "best time", "off-peak", "off peak", "low season"])
def _i_quiet(d, ent, X):
    m = d.groupby(["VisitMonth", "MonthName"]).agg(Visits=("Rating", "size"), AvgRating=("Rating", "mean")).reset_index().sort_values("Visits").round(2)
    q = m.head(3)
    return _r(f"The quietest months are {', '.join(q.MonthName)} - roughly {q.Visits.mean() / m.Visits.mean():.0%} of an average month's traffic.", [f"Average rating in those months: {d[d.VisitMonth.isin(q.VisitMonth)].Rating.mean():.2f} (all months: {d.Rating.mean():.2f})"],
              "Quiet months are good for avoiding crowds; the rating shows whether visitors are less happy then.", m[["MonthName", "Visits", "AvgRating"]].head(6))


@intent("month_rating", ["When to Go"], "Which month has the highest ratings?", ["month rating", "which month rate", "happiest month", "best month", "highest rating month", "rated highest in"])
def _i_mr(d, ent, X):
    m = d.groupby(["VisitMonth", "MonthName"]).agg(Visits=("Rating", "size"), AvgRating=("Rating", "mean")).reset_index(); m = m[m.Visits >= 100].sort_values("AvgRating", ascending=False).round(2)
    if m.empty:
        return _r("Not enough visits per month in this selection.")
    return _r(f"Visitors are happiest in {m.iloc[0].MonthName} ({m.iloc[0].AvgRating:.2f}) and least happy in {m.iloc[-1].MonthName} ({m.iloc[-1].AvgRating:.2f}).", [f"Overall average: {d.Rating.mean():.2f}"],
              "Month-to-month differences in rating are small.", m[["MonthName", "AvgRating", "Visits"]].head(6))


@intent("year_trend", ["When to Go"], "Which year had the most visits?", ["which year", "year", "yearly", "trend", "growth", "over the years", "peak year"], skip=("year",))
def _i_year(d, ent, X):
    y = d.groupby("VisitYear").agg(Visits=("Rating", "size"), AvgRating=("Rating", "mean")).reset_index().round(2)
    pk = y.loc[y.Visits.idxmax()]
    pre = y[y.VisitYear <= 2019]
    g = (f"From {int(pre.VisitYear.min())} to {int(pre.VisitYear.max())} visits changed by {pre.Visits.iloc[-1] / pre.Visits.iloc[0] - 1:+.0%}." if len(pre) >= 2 else "")
    return _r(f"{int(pk.VisitYear)} was the busiest year ({int(pk.Visits):,} visits).", [g] if g else [], "Visits collapse after 2019 because of COVID-19.", y.rename(columns={"VisitYear": "Year"}))


@intent("covid", ["When to Go"], "How did COVID change visits?", ["covid", "pandemic", "2020", "lockdown", "corona"], skip=("year",))
def _i_covid(d, ent, X):
    pre, post = d[d.VisitDate < "2020-03-01"], d[d.VisitDate >= "2020-03-01"]
    if post.empty or pre.empty:
        return _r("The current selection does not contain both pre- and post-March-2020 visits.", [], "Widen the year range.")
    mp, mq = pre.groupby("VisitDate").size().mean(), post.groupby("VisitDate").size().mean()
    return _r(f"Average monthly visits fell from {mp:,.0f} before March 2020 to {mq:,.0f} after ({mq / mp - 1:+.0%}).", [f"Visits: {len(pre):,} before, {len(post):,} after", f"Average rating {pre.Rating.mean():.2f} -> {post.Rating.mean():.2f}"],
              "Post-2020 data is thin, so conclusions about that period are less reliable.")


@intent("holidays", ["When to Go"], "Do school holidays change visits?", ["holiday", "school", "december", "summer", "christmas", "vacation", "school break"])
def _i_hol(d, ent, X):
    mm = d.groupby("VisitMonth").size(); h = mm.index.isin([6, 7, 8, 12])
    if not (h.any() and (~h).any()):
        return _r("This selection does not include both holiday and non-holiday months.")
    t = pd.DataFrame({"Period": ["Holiday months (Jun-Aug, Dec)", "Other months"], "Average visits per month": [f"{mm[h].mean():,.0f}", f"{mm[~h].mean():,.0f}"]})
    return _r(f"Holiday months are {mm[h].mean() / mm[~h].mean() - 1:+.0%} busier than other months.", [f"Rating in holiday months: {d[d.VisitMonth.isin([6, 7, 8, 12])].Rating.mean():.2f}; other months: {d[~d.VisitMonth.isin([6, 7, 8, 12])].Rating.mean():.2f}"],
              "The uplift is modest, so booking ahead matters most in the peak months.", t)


@intent("season_mix", ["When to Go"], "Do visitors choose different places in the dry season?", ["dry season", "wet season", "rainy", "types of places", "theme", "change with", "season mix"], skip=("month",))
def _i_season(d, ent, X):
    dry = d.VisitMonth.between(5, 9)
    if not (dry.any() and (~dry).any()):
        return _r("This selection does not include both dry (May-Sep) and wet (Oct-Apr) months.")
    t = pd.DataFrame({"Dry season (May-Sep)": d[dry].AttractionTheme.value_counts(normalize=True), "Wet season (Oct-Apr)": d[~dry].AttractionTheme.value_counts(normalize=True)}).fillna(0)
    diff = (t.iloc[:, 0] - t.iloc[:, 1]).sort_values()
    return _r(f"In the dry season more people choose {diff.index[-1]} ({diff.iloc[-1] * 100:+.1f} points); in the wet season more choose {diff.index[0]} ({-diff.iloc[0] * 100:+.1f} points).", [],
              "Shares of visits by kind of place, dry vs wet season.", t.map(lambda v: f"{v:.0%}").reset_index().rename(columns={"index": "Kind of place", "AttractionTheme": "Kind of place"}))


@intent("month_places", ["When to Go"], lambda X, df: f"What do people visit in {calendar.month_name[_busiest_month(df)]}?", ["what do people visit", "visit in", "places in", "what to do in", "where to go in"], skip=("month",))
def _i_mp(d, ent, X):
    mth = ent.get("month") or _busiest_month(d); s = d[d.VisitMonth == mth]
    if s.empty:
        return _r(f"No visits in {calendar.month_name[mth]} in this selection.")
    sc = attraction_scorecard(s)
    return _r(f"In {calendar.month_name[mth]} the most visited place is {sc.iloc[0].Attraction} ({sc.iloc[0].Share:.0%} of that month's visits).", [f"{len(s):,} visits, average rating {s.Rating.mean():.2f}"],
              "Name another month to compare.", sc.head(6)[["Attraction", "Visits", "AvgRating"]].round(2))


# ============================ TRIP PLANNER (uses the saved models) ============================
def _geo(X, ent):
    M = get_models(); c = _pl_country(X, ent)
    return M, c, (M["geo"].loc[c] if c in M["geo"].index else None)


@intent("planner_mode", ["Trip Planner"], lambda X, df: f"What travel style is likely for {_pl_country(X, {})} in {calendar.month_name[int(_pl_month(X, {}))]}?", ["likely style", "travel style for", "what kind of trip", "predict", "probably", "mode for", "likely travel"], skip=("all",))
def _i_pm(d, ent, X):
    M, c, g = _geo(X, ent); mth = int(_pl_month(X, ent))
    if g is None:
        return _r(f"I have no profile for {c}.", [], "Pick another country in the planner.")
    pm = tu.predict_mode_for_profile(M["clf"], M["meta"]["mode_classes"], M["att"], M["pop"], g.UserContinent, g.UserRegion, c, mth)
    return _r(f"For a visitor from {c} travelling in {calendar.month_name[mth]}, the most likely style is {pm.index[0]} ({pm.iloc[0]:.0%}), then {pm.index[1]} ({pm.iloc[1]:.0%}).", [f"Classes: {', '.join(M['meta']['mode_classes'])}"],
              "This is only a mild lean - travel style is hard to guess, so treat it as a hint.", pd.DataFrame({"Travel style": pm.index, "Likelihood": [f"{v:.0%}" for v in pm.values]}))


@intent("planner_places", ["Trip Planner"], lambda X, df: f"Which places suit a visitor from {_pl_country(X, {})}?", ["recommend", "suggest", "where should", "places to try", "which places", "what to visit", "suit"], skip=("all",))
def _i_pp(d, ent, X):
    M, c, g = _geo(X, ent)
    if g is None:
        return _r(f"I have no profile for {c}.")
    mode = _pl_mode(X, ent)
    r = cold_recs(M["rec"], {"UserContinent": g.UserContinent, "UserCountry": c, "VisitMode": mode}, 5, float(M["meta"]["cold_start"]["quality_weight"]))
    return _r(f"For a visitor from {c}{' travelling as ' + mode if mode else ''}, the top suggestion is {r.iloc[0].Attraction}.", [f"Top 3: {', '.join(r.head(3).Attraction)}"], "These are places that similar visitors tend to choose, blended with average rating.",
              r[["Attraction", "AttractionType", "AttractionLocation", "AvgRating"]].round(2))


@intent("planner_rating", ["Trip Planner"], "Which place would this visitor rate highest?", ["rate highest", "expected rating", "predicted rating", "most satisfied", "enjoy most", "would like most"], skip=("all",))
def _i_pr(d, ent, X):
    M, c, g = _geo(X, ent); mth = int(_pl_month(X, ent))
    if g is None:
        return _r(f"I have no profile for {c}.")
    pr = tu.predict_ratings_for_profile(M["reg"], M["att"], g.UserContinent, g.UserRegion, c, mth)
    return _r(f"The model expects a visitor from {c} to rate {pr.iloc[0].Attraction} highest (about {pr.iloc[0].PredictedRating:.2f}).", [f"Range across places: {pr.PredictedRating.min():.2f} to {pr.PredictedRating.max():.2f}"],
              "Differences between places are bigger than differences between visitors.", pr.head(5).round(2))


@intent("country_months", ["Trip Planner"], lambda X, df: f"When do visitors from {_pl_country(X, {})} usually come?", ["when do", "which months", "usually come", "when visitors from", "when do people from"], skip=("country", "month"))
def _i_cmo(d, ent, X):
    c = _pl_country(X, ent); s = d[d.UserCountry == c]
    if s.empty:
        return _r(f"No visits from {c} in this selection.")
    m = s.groupby(["VisitMonth", "MonthName"]).size().rename("Visits").reset_index().sort_values("Visits", ascending=False)
    return _r(f"Visitors from {c} come most in {m.iloc[0].MonthName}, {m.iloc[1].MonthName if len(m) > 1 else '-'} and {m.iloc[2].MonthName if len(m) > 2 else '-'}.", [f"{len(s):,} visits from {c}"],
              "Pick that month in the planner to see tailored suggestions.", m[["MonthName", "Visits"]].head(6))


@intent("reliability", ["Trip Planner", "How Accurate?"], "How reliable are these predictions?", ["reliable", "trust", "confidence", "how sure", "can i rely", "accurate are"], skip=("all",))
def _i_rel(d, ent, X):
    a = _acc_numbers()
    return _r(f"Suggestions are clearly better than chance ({a['c_hit']:.0%} of new visitors find their place in the top 5 vs {a['rr']:.0%} at random). Travel style and star rating are only mild leans.",
              [f"Star-rating mistake: about {a['ours']:.2f} stars", f"Travel-style balanced score: {a['our_f1']:.2f} (always 'Couples' scores {a['maj_f1']:.2f})"], "See the 'How Accurate?' page for the full comparison.")


@intent("planner_help", ["Trip Planner"], "How do I use the Trip Planner?", ["how do i", "how to use", "what is the planner", "help", "what can", "explain planner", "instructions"], skip=("all",))
def _i_ph(d, ent, X):
    return _r("Pick where the visitor lives, the month and how they travel (or 'Not sure'). You get a likely travel style, the places to try and the rating we expect for each.",
              ["New visitor tab: profile only", "Returning visitor tab: also pick places already visited and rate them"], "Use the 'Popular - Highly rated' slider to favour well-rated places over crowded ones.")


# ============================ HOW ACCURATE? ============================
def _acc_numbers() -> dict:
    mt = get_models()["metrics"]
    reg, clf, cold, warm = _tbl(mt, "regression_cv"), _tbl(mt, "classification_cv"), _tbl(mt, "cold_start_test"), _tbl(mt, "warm_start_test")
    best = clf[~clf.name.str.startswith("Baseline")].sort_values("f1_macro", ascending=False).iloc[0]; maj = clf[clf.name.str.startswith("Baseline: majority")].iloc[0]
    cr = cold[cold.name.str.contains("chosen")].iloc[0] if cold.name.str.contains("chosen").any() else cold.sort_values("Hit@5").iloc[-1]
    wr = warm[warm.name.str.contains("final")].iloc[0] if warm.name.str.contains("final").any() else warm.sort_values("Hit@5").iloc[-1]
    return {"g": reg[reg.name.str.startswith("Baseline: global")].iloc[0].rmse, "a": reg[reg.name.str.startswith("Baseline: attraction")].iloc[0].rmse,
            "ours": reg[~reg.name.str.startswith("Baseline")].sort_values("rmse").iloc[0].rmse, "maj_f1": maj.f1_macro, "our_f1": best.f1_macro, "maj_acc": maj.accuracy, "our_acc": best.accuracy,
            "rr": cold[cold.name == "Random"].iloc[0]["Hit@5"], "rc": cold[cold.name == "Global popularity"].iloc[0]["Hit@5"], "c_hit": cr["Hit@5"],
            "wr": warm[warm.name == "Random"].iloc[0]["Hit@5"], "wc": warm[warm.name == "Global popularity"].iloc[0]["Hit@5"], "w_hit": wr["Hit@5"]}


@intent("rating_error", ["How Accurate?"], "How wrong is the star-rating guess?", ["rating guess", "star", "how wrong", "error", "off by", "rmse", "mistake", "predict rating"], skip=("all",))
def _i_re(d, ent, X):
    a = _acc_numbers()
    t = pd.DataFrame({"Method": ["Always guess the overall average", "Use each place's own average", "Our model"], "Typical mistake (stars)": [round(a["g"], 3), round(a["a"], 3), round(a["ours"], 3)]})
    return _r(f"Our model is wrong by about {a['ours']:.2f} stars - only {(a['a'] - a['ours']) / a['a']:.1%} better than using each place's own average.", [f"Overall-average guess: {a['g']:.2f} stars"],
              "Ratings depend a lot on personal mood, which the data cannot see.", t)


@intent("style_quality", ["How Accurate?"], "Is the travel-style guess any good?", ["travel style", "guess the style", "balanced score", "f1", "classification", "mode guess", "accuracy of style", "style guess"], skip=("all",))
def _i_sq(d, ent, X):
    a = _acc_numbers()
    return _r(f"The balanced score is {a['our_f1']:.2f} vs {a['maj_f1']:.2f} for always saying 'Couples' - a real but modest gain.", [f"Plain accuracy: {a['our_acc']:.0%} vs {a['maj_acc']:.0%} for always 'Couples'"],
              "The model trades some plain accuracy for being fairer to rarer styles such as Friends, Solo and Business.", pd.DataFrame({"Method": ["Always say 'Couples'", "Our model"], "Balanced score": [round(a["maj_f1"], 3), round(a["our_f1"], 3)]}))


@intent("suggestions_hit", ["How Accurate?"], "How often do the suggestions hit the right place?", ["suggest", "recommend", "hit", "right place", "top 5", "recommender", "top five"], skip=("all",))
def _i_sh(d, ent, X):
    a = _acc_numbers()
    t = pd.DataFrame({"Method": ["Random 5 places", "Most popular 5", "Our 5 picks"], "New visitor": [f"{a['rr']:.0%}", f"{a['rc']:.0%}", f"{a['c_hit']:.0%}"], "Returning visitor": [f"{a['wr']:.0%}", f"{a['wc']:.0%}", f"{a['w_hit']:.0%}"]})
    return _r(f"For new visitors the real place is in our top 5 about {a['c_hit']:.0%} of the time (random: {a['rr']:.0%}); for returning visitors {a['w_hit']:.0%}.", [f"Most-popular list alone: {a['rc']:.0%} (new) / {a['wc']:.0%} (returning)"],
              "Only 30 places exist and a few get most visits, so the popular list is already hard to beat.", t)


@intent("models_chosen", ["How Accurate?"], "Which models were chosen?", ["which model", "algorithm", "lightgbm", "chosen", "what model", "technique", "built with"], skip=("all",))
def _i_mc(d, ent, X):
    meta = get_models()["meta"]
    return _r(f"Star rating: {meta['regression_model']}. Travel style: {meta['classification_model']}. Suggestions: a hybrid of 'visitors like you' popularity, similar-place matching and average rating.",
              [f"Weights for returning visitors: {meta['hybrid_weights']}"], "Chosen by comparing several models on unseen tourists, not on the data they were trained on.")


@intent("limits", ["How Accurate?"], "What can't the system do well?", ["limit", "weak", "cannot", "can't", "not good", "problem", "caveat", "risk", "fail"], skip=("all",))
def _i_lim(d, ent, X):
    A = X["all"]
    return _r("It is weakest on rare cases and on predicting individual taste.",
              [f"Business trips are only {(A.VisitMode == 'Business').mean():.1%} of the data", f"Only {(A.Rating <= 2).mean():.0%} of ratings are 1-2 stars, so low ratings are hard to predict",
               f"Only {A.Attraction.nunique()} places, so suggestions come from this list only", f"Years 2020-2022 hold just {(A.VisitYear >= 2020).mean():.1%} of visits"], "Use predictions as hints, not promises.")


@intent("glossary", ["How Accurate?"], "What does 'balanced score' mean?", ["mean", "meaning", "balanced score", "define", "jargon", "explain", "what is a", "what does"], skip=("all",))
def _i_gl(d, ent, X):
    return _r("Plain-language meanings:", ["Typical mistake: on average, how many stars the guess is off.", "Balanced score: how well we guess every travel style, not just common ones (1.0 perfect, about 0.2 random).",
                                           "Top-5 hit: the place the visitor really chose is among our 5 suggestions.", "Baseline: a simple guess that needs no intelligence; a real model must beat it."], "")


# ============================ DATA NOTES ============================
@intent("cleaning", ["Data Notes"], "How many records were removed in cleaning?", ["removed", "cleaning", "cleaned", "duplicate", "dedupe", "how many records", "raw"], skip=("all",))
def _i_cl(d, ent, X):
    n = len(X["all"])
    return _r(f"The raw file had 52,930 visits; after removing 3,722 repeated entries, {n:,} remain.", ["A repeated entry = same tourist, place, month, travel style and rating saved twice"], "Duplicates were removed so that nobody is counted twice.")


@intent("unreliable", ["Data Notes"], "Which data could not be trusted?", ["unreliable", "trust", "city", "bad data", "quality", "issue", "wrong", "mismatch"], skip=("all",))
def _i_un(d, ent, X):
    return _r("The city information was unreliable, so only country and continent are used.", ["About 18% of tourists had a city that did not match their country; some 'cities' were country names",
                                                                                               "The city code on each place pointed to cities in Africa, so real locations (Bali, Malang, Yogyakarta) were used", "19 tourists had no region and 4 had no city (marked 'Unknown')"], "")


@intent("coverage", ["Data Notes"], "What period does the data cover?", ["period", "date range", "years", "cover", "from when", "time range", "how old"], skip=("all",))
def _i_cov(d, ent, X):
    A = X["all"]; y = A.groupby("VisitYear").size().rename("Visits").reset_index().rename(columns={"VisitYear": "Year"})
    return _r(f"The data covers {A.VisitDate.min():%b %Y} to {A.VisitDate.max():%b %Y}.", [f"{A.UserId.nunique():,} tourists, {A.Attraction.nunique()} places"], "Each visit is dated to its month (the day is not recorded).", y)


@intent("sparse_years", ["Data Notes"], "Which years have the least data?", ["least data", "sparse", "few visits", "thin", "which years", "lowest year"], skip=("all",))
def _i_sp(d, ent, X):
    A = X["all"]; y = A.groupby("VisitYear").size().rename("Visits").reset_index().rename(columns={"VisitYear": "Year"}).sort_values("Visits")
    return _r(f"{int(y.iloc[0].Year)} has the least data ({int(y.iloc[0].Visits):,} visits). The three thinnest years are {', '.join(str(int(v)) for v in y.head(3).Year)}.", [f"2020-2022 together are {(A.VisitYear >= 2020).mean():.1%} of all visits"],
              "COVID-19 explains the drop; be careful drawing conclusions from those years.", y.head(5))


@intent("filter_count", ["Data Notes"], "How many visits match my filters?", ["match", "my filters", "selected", "how many visits match", "current filter", "filtered"], skip=("all",))
def _i_fc(d, ent, X):
    A, ss = X["all"], X["ss"]; parts = []
    yr = ss.get("f_yr")
    if yr and (yr[0] > A.VisitYear.min() or yr[1] < A.VisitYear.max()):
        parts.append(f"years {yr[0]}-{yr[1]}")
    for key, lab in [("f_con", "continent"), ("f_cty", "country"), ("f_typ", "type"), ("f_mod", "travel style"), ("f_loc", "area")]:
        if ss.get(key):
            parts.append(f"{lab}: {', '.join(ss[key])}")
    return _r(f"{len(d):,} of {len(A):,} visits match your filters ({len(d) / len(A):.0%}).", [("Active filters: " + "; ".join(parts)) if parts else "No filters are active."], "Open 'Filter the data' at the top to change them.")


@intent("missing", ["Data Notes"], "Are there missing values?", ["missing", "null", "empty", "blank", "nan", "incomplete"], skip=("all",))
def _i_mi(d, ent, X):
    A = X["all"]; miss = A.isna().sum(); miss = miss[miss > 0]
    return _r("There are no missing values in the cleaned data." if miss.empty else f"{int(miss.sum()):,} missing values remain.", [f"{len(A):,} rows x {A.shape[1]} columns checked"], "Missing city or region values were filled with 'Unknown' during cleaning.",
              None if miss.empty else miss.rename("Missing").reset_index().rename(columns={"index": "Column"}))


@intent("columns", ["Data Notes"], "What does each column mean?", ["column", "field", "dictionary", "meaning of", "which columns"], skip=("all",))
def _i_co(d, ent, X):
    t = pd.DataFrame([("Rating", "1 to 5 stars given by the visitor"), ("VisitMode", "Business / Couples / Family / Friends / Solo"), ("UserContinent / UserCountry", "Where the visitor lives"),
                      ("Attraction / AttractionType", "The place, and one of 17 types"), ("AttractionLocation", "Bali, Malang (East Java) or Yogyakarta"), ("VisitDate", "The month of the visit"), ("IsDomestic", "True if the visitor lives in Indonesia")], columns=["Column", "Meaning"])
    return _r("The main columns are listed below.", [], "", t)


PAGE_QUESTIONS = {
    "Big Picture": ["totals", "happy", "most_visited", "big_group", "mode_mix", "concentration", "domestic"],
    "Places": ["best_rated", "worst_rated", "gems", "overhyped", "type_best", "area", "mode_places", "place_audience"],
    "Visitors": ["countries", "continents", "happiest_country", "hardest_country", "domestic", "country_modes", "country_profile"],
    "When to Go": ["busiest", "avoid_crowds", "month_rating", "year_trend", "covid", "holidays", "season_mix", "month_places"],
    "Trip Planner": ["planner_mode", "planner_places", "planner_rating", "country_months", "reliability", "planner_help"],
    "How Accurate?": ["rating_error", "style_quality", "suggestions_hit", "models_chosen", "limits", "glossary"],
    "Data Notes": ["cleaning", "unreliable", "coverage", "sparse_years", "filter_count", "missing", "columns"],
}


# ==================================================================================================
# 4. CHARTS
# ==================================================================================================
T = TOKENS
MODES = ["Business", "Couples", "Family", "Friends", "Solo"]
MON = list(calendar.month_abbr)[1:]
GRID = "rgba(190,184,174,.14)"


def base(fig: go.Figure, h: int = 380, title: str | None = None, legend: bool = False) -> go.Figure:
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(10,15,22,0.55)", height=h,
                      margin=dict(l=10, r=10, t=44 if title else 10, b=10), colorway=COLORWAY, showlegend=legend,
                      font=dict(color=T["ink"], family=FONT_FAMILY, size=13),
                      title=dict(text=title, font=dict(size=15), x=0.01) if title else None,
                      legend=dict(orientation="h", y=-0.12, x=0, font=dict(size=12)),
                      hoverlabel=dict(font=dict(family=FONT_FAMILY), bgcolor="#1B1A18", bordercolor=T["primary"]))
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def _rgba(hex_: str, a: float) -> str:
    h = hex_.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


# ------------------------------------------------------------------ Big Picture
def flow_sankey(df: pd.DataFrame) -> go.Figure:
    """Where visitors come from -> how they travel -> what kind of place they visit."""
    conts = list(df.UserContinent.value_counts().index)
    modes = [m for m in MODES if m in set(df.VisitMode)]
    themes = list(df.AttractionTheme.value_counts().index)
    labels = conts + modes + themes
    pos = {("c", c): i for i, c in enumerate(conts)}
    pos.update({("m", m): len(conts) + i for i, m in enumerate(modes)})
    pos.update({("t", t): len(conts) + len(modes) + i for i, t in enumerate(themes)})
    colors = [COLORWAY[i % len(COLORWAY)] for i in range(len(conts))] + [MODE_COLORS[m] for m in modes] + ["#9AA5B1"] * len(themes)
    src, tgt, val, lc = [], [], [], []
    for (c, m), v in df.groupby(["UserContinent", "VisitMode"]).size().items():
        src.append(pos[("c", c)]); tgt.append(pos[("m", m)]); val.append(int(v)); lc.append(_rgba(colors[pos[("c", c)]], .35))
    for (m, t), v in df.groupby(["VisitMode", "AttractionTheme"]).size().items():
        src.append(pos[("m", m)]); tgt.append(pos[("t", t)]); val.append(int(v)); lc.append(_rgba(MODE_COLORS[m], .35))
    fig = go.Figure(go.Sankey(arrangement="snap", node=dict(label=labels, color=colors, pad=18, thickness=18, line=dict(width=0)),
                              link=dict(source=src, target=tgt, value=val, color=lc)))
    return base(fig, 460)


def places_treemap(sc: pd.DataFrame) -> go.Figure:
    """Bigger box = more visitors. Colour = how happy they were."""
    d = sc.copy()
    fig = px.treemap(d, path=[px.Constant("All places"), "AttractionLocation", "Attraction"], values="Visits", color="AvgRating",
                     color_continuous_scale=SCALE_RATING, range_color=[max(1, d.AvgRating.min()), min(5, d.AvgRating.max() + 0.001)],
                     hover_data={"Visits": ":,", "AvgRating": ":.2f"})
    fig.update_traces(marker=dict(line=dict(width=2, color="#FFFFFF")), textfont=dict(family=FONT_FAMILY, size=14),
                      hovertemplate="<b>%{label}</b><br>%{value:,} visits<br>rating %{color:.2f}<extra></extra>")
    fig.update_coloraxes(colorbar=dict(title="Rating", thickness=10))
    return base(fig, 460)


def trend_mountain(ts: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Scatter(x=ts.VisitDate, y=ts.Visits, mode="lines", line=dict(color=T["primary"], width=3, shape="spline", smoothing=.6),
                               fill="tozeroy", fillgradient=dict(type="vertical", colorscale=[[0, "rgba(11,143,172,0)"], [1, "rgba(11,143,172,.45)"]]),
                               hovertemplate="%{x|%b %Y}<br><b>%{y:,}</b> visits<extra></extra>"))
    pk = ts.loc[ts.Visits.idxmax()]
    fig.add_trace(go.Scatter(x=[pk.VisitDate], y=[pk.Visits], mode="markers+text", text=[f"Busiest: {pk.VisitDate:%b %Y}"], textposition="top center",
                             marker=dict(size=12, color=T["sun"], line=dict(width=1.5, color="rgba(255,255,255,.7)")), hoverinfo="skip", textfont=dict(color=T["ink"])))
    if ts.VisitDate.min() < pd.Timestamp("2020-03-01") < ts.VisitDate.max():
        fig.add_shape(type="rect", x0="2020-03-01", x1=str(ts.VisitDate.max().date()), y0=0, y1=1, yref="paper", fillcolor="rgba(255,107,87,.12)", line_width=0, layer="below")
        fig.add_annotation(x="2020-03-01", y=1, yref="paper", text="COVID-19 era", showarrow=False, xanchor="left", yanchor="top", font=dict(color=T["pink"], size=12))
    fig.update_yaxes(title="Visits per month"); fig.update_xaxes(title=None)
    return base(fig, 340)


def pictogram(df: pd.DataFrame) -> go.Figure:
    """'If 100 visitors walked in' - one dot per visitor, coloured by how they travel."""
    sh = df.VisitMode.value_counts(normalize=True).reindex(MODES).fillna(0) * 100
    n = np.floor(sh).astype(int)
    for m in (sh - n).sort_values(ascending=False).index[: 100 - int(n.sum())]:
        n[m] += 1
    fig, i = go.Figure(), 0
    for m in sh.sort_values(ascending=False).index:
        k = int(n[m])
        if not k:
            continue
        idx = np.arange(i, i + k); i += k
        fig.add_trace(go.Scatter(x=idx % 10, y=9 - idx // 10, mode="markers", name=f"{m}: {sh[m]:.0f}", marker=dict(size=26, color=MODE_COLORS[m], line=dict(width=1.5, color="rgba(255,255,255,.7)")),
                                 hovertemplate=f"{m}<extra></extra>"))
    fig.update_xaxes(visible=False, range=[-.6, 9.6]); fig.update_yaxes(visible=False, range=[-.6, 9.6], scaleanchor="x")
    base(fig, 360, legend=True)
    fig.update_layout(legend=dict(orientation="v", x=1.02, y=.5, font=dict(size=14)))
    return fig


# ------------------------------------------------------------------ Places
def quadrant(sc: pd.DataFrame) -> go.Figure:
    """Crowd-favourites vs hidden gems."""
    d = sc.copy()
    mv, mr = d.Visits.median(), d.AvgRating.median()
    d["Group"] = np.select([(d.Visits >= mv) & (d.AvgRating >= mr), (d.Visits < mv) & (d.AvgRating >= mr), (d.Visits >= mv) & (d.AvgRating < mr)],
                           ["Crowd favourite", "Hidden gem", "Busy, but average"], "Quiet and average")
    cmap = {"Crowd favourite": T["primary"], "Hidden gem": T["sun"], "Busy, but average": T["pink"], "Quiet and average": "#9AA5B1"}
    fig = px.scatter(d, x="Visits", y="AvgRating", color="Group", size="Visits", size_max=34, log_x=True, hover_name="Attraction", color_discrete_map=cmap,
                     hover_data={"Visits": ":,", "AvgRating": ":.2f", "Group": False})
    fig.add_vline(x=mv, line=dict(color="rgba(20,33,61,.22)", dash="dot")); fig.add_hline(y=mr, line=dict(color="rgba(20,33,61,.22)", dash="dot"))
    for r in d[d.Group.isin(["Hidden gem", "Crowd favourite"])].sort_values("AvgRating", ascending=False).head(6).itertuples():
        fig.add_annotation(x=np.log10(r.Visits), y=r.AvgRating, text=r.Attraction[:24], showarrow=False, yshift=18, font=dict(size=11, color=T["ink"]))
    for txt, xp, yp in [("Crowd favourites", .98, .98), ("Hidden gems", .02, .98), ("Busy, but average", .98, .02), ("Quiet and average", .02, .02)]:
        fig.add_annotation(xref="paper", yref="paper", x=xp, y=yp, text=txt.upper(), showarrow=False, font=dict(size=11, color=T["mute"]),
                           xanchor="right" if xp > .5 else "left", yanchor="top" if yp > .5 else "bottom")
    fig.update_xaxes(title="Number of visitors  (more →)"); fig.update_yaxes(title="Average rating  (happier ↑)")
    return base(fig, 480, legend=True)


def type_lollipop(df: pd.DataFrame) -> go.Figure:
    t = df.groupby("AttractionType").agg(Visits=("Rating", "size"), AvgRating=("Rating", "mean")).reset_index().sort_values("AvgRating")
    ov = df.Rating.mean()
    xs, ys = [], []
    for r in t.itertuples():
        xs += [ov, r.AvgRating, None]; ys += [r.AttractionType, r.AttractionType, None]
    fig = go.Figure(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="rgba(20,33,61,.22)", width=2), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=t.AvgRating, y=t.AttractionType, mode="markers", customdata=t.Visits,
                             marker=dict(size=np.clip(np.sqrt(t.Visits) / 4, 9, 30), color=t.AvgRating, colorscale=SCALE_RATING, line=dict(width=1.5, color="rgba(255,255,255,.7)")),
                             hovertemplate="<b>%{y}</b><br>rating %{x:.2f}<br>%{customdata:,} visits<extra></extra>"))
    fig.add_vline(x=ov, line=dict(color=T["sun"], dash="dash"), annotation_text="overall average", annotation_font_color=T["sun"])
    fig.update_xaxes(title="Average rating"); fig.update_yaxes(title=None)
    return base(fig, 520)


def audience_radar(df: pd.DataFrame, attraction: str) -> go.Figure:
    a = df[df.Attraction == attraction].VisitMode.value_counts(normalize=True).reindex(MODES).fillna(0) * 100
    allp = df.VisitMode.value_counts(normalize=True).reindex(MODES).fillna(0) * 100
    th = MODES + [MODES[0]]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(r=list(allp) + [allp.iloc[0]], theta=th, name="All places", line=dict(color="#9AA5B1", dash="dot"), fill="toself", fillcolor="rgba(154,165,177,.14)"))
    fig.add_trace(go.Scatterpolar(r=list(a) + [a.iloc[0]], theta=th, name=attraction[:30], line=dict(color=T["pink"], width=3), fill="toself", fillcolor="rgba(255,107,87,.22)"))
    fig.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)", radialaxis=dict(ticksuffix="%", gridcolor=GRID, color=T["mute"]), angularaxis=dict(gridcolor=GRID)))
    return base(fig, 400, legend=True)


# ------------------------------------------------------------------ Visitors
def globe(df: pd.DataFrame) -> go.Figure:
    """Drag to spin. Bubble size = number of visitors, colour = how happy they were. Stars = the three places they visit."""
    c = df.groupby("UserCountry").agg(Visits=("Rating", "size"), AvgRating=("Rating", "mean")).reset_index()
    c = c[c.Visits >= 20]
    fig = go.Figure(go.Scattergeo(locations=c.UserCountry, locationmode="country names", text=c.UserCountry, customdata=np.c_[c.Visits, c.AvgRating],
                                  marker=dict(size=np.clip(np.sqrt(c.Visits) / 2.2, 6, 46), color=c.AvgRating, colorscale=SCALE_RATING, cmin=max(1, c.AvgRating.min()), cmax=5,
                                              line=dict(width=1.5, color="rgba(255,255,255,.7)"), opacity=.9, colorbar=dict(title="Rating", thickness=10, len=.6)),
                                  hovertemplate="<b>%{text}</b><br>%{customdata[0]:,.0f} visits<br>rating %{customdata[1]:.2f}<extra></extra>"))
    fig.add_trace(go.Scattergeo(lat=[-8.4, -7.98, -7.8], lon=[115.2, 112.63, 110.4], mode="markers", marker=dict(symbol="star", size=14, color=T["sun"], line=dict(width=1.5, color="rgba(255,255,255,.7)")),
                                text=["Bali", "Malang", "Yogyakarta"], hovertemplate="<b>%{text}</b> (where they visit)<extra></extra>"))
    fig.update_geos(projection_type="orthographic", projection_rotation=dict(lon=95, lat=10), showland=True, landcolor="#1E293B", showocean=True, oceancolor="#0B1220",
                    showcountries=True, countrycolor="rgba(148,163,184,.22)", showcoastlines=False, bgcolor="rgba(0,0,0,0)", showframe=False)
    return base(fig, 520)


def sunburst(df: pd.DataFrame, per: int = 6) -> go.Figure:
    d = df.copy()
    top = d.groupby("UserContinent").UserCountry.apply(lambda s: set(s.value_counts().head(per).index))
    d["C2"] = [c if c in top[k] else "Other" for k, c in zip(d.UserContinent, d.UserCountry)]
    g = d.groupby(["UserContinent", "C2"]).size().reset_index(name="Visits")
    fig = px.sunburst(g, path=["UserContinent", "C2"], values="Visits", color="UserContinent", color_discrete_sequence=COLORWAY)
    fig.update_traces(insidetextorientation="radial", marker=dict(line=dict(width=2, color="#FFFFFF")), hovertemplate="<b>%{label}</b><br>%{value:,} visits<extra></extra>")
    return base(fig, 480)


def country_dots(df: pd.DataFrame, min_visits: int) -> go.Figure | None:
    r = df.groupby("UserCountry").Rating.agg(["mean", "size"]).query("size >= @min_visits").sort_values("mean")
    if r.empty:
        return None
    ov = df.Rating.mean()
    xs, ys = [], []
    for c, v in r["mean"].items():
        xs += [ov, v, None]; ys += [c, c, None]
    fig = go.Figure(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="rgba(20,33,61,.20)", width=2), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=r["mean"], y=r.index, mode="markers", customdata=r["size"], marker=dict(size=14, color=r["mean"], colorscale=SCALE_RATING, line=dict(width=1.5, color="rgba(255,255,255,.7)")),
                             hovertemplate="<b>%{y}</b><br>rating %{x:.2f}<br>%{customdata:,} visits<extra></extra>"))
    fig.add_vline(x=ov, line=dict(color=T["sun"], dash="dash"), annotation_text="overall average", annotation_font_color=T["sun"])
    fig.update_xaxes(title="Average rating"); fig.update_yaxes(title=None)
    return base(fig, max(320, 24 * len(r) + 60))


# ------------------------------------------------------------------ When to go
def year_clock(df: pd.DataFrame) -> go.Figure:
    m = df.groupby("VisitMonth").size().reindex(range(1, 13), fill_value=0)
    fig = go.Figure(go.Barpolar(r=m.values, theta=MON, marker=dict(color=m.values, colorscale=SCALE, line=dict(color="#FFFFFF", width=2)),
                                hovertemplate="%{theta}<br><b>%{r:,}</b> visits<extra></extra>"))
    fig.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)", angularaxis=dict(direction="clockwise", rotation=90, gridcolor=GRID, tickfont=dict(size=13)),
                                 radialaxis=dict(gridcolor=GRID, showticklabels=False, ticks="")))
    return base(fig, 440)


def terrain(df: pd.DataFrame) -> go.Figure:
    pv = df.pivot_table(index="VisitYear", columns="VisitMonth", values="TransactionId", aggfunc="count").reindex(columns=range(1, 13)).fillna(0)
    fig = go.Figure(go.Surface(x=MON, y=pv.index.astype(str), z=pv.values, colorscale=SCALE, showscale=False,
                               hovertemplate="%{y} %{x}<br><b>%{z:,.0f}</b> visits<extra></extra>"))
    ax = dict(backgroundcolor="rgba(0,0,0,0)", gridcolor=GRID, showbackground=False, color=T["mute"])
    fig.update_layout(scene=dict(xaxis=dict(title="Month", **ax), yaxis=dict(title="Year", **ax), zaxis=dict(title="Visits", **ax), bgcolor="rgba(0,0,0,0)",
                                 camera=dict(eye=dict(x=1.7, y=-1.6, z=.9)), aspectratio=dict(x=1.2, y=1.2, z=.7)))
    return base(fig, 500)


def theme_stream(df: pd.DataFrame) -> go.Figure:
    t = pd.crosstab(df.VisitMonth, df.AttractionTheme, normalize="index").reindex(range(1, 13)).fillna(0) * 100
    fig = go.Figure()
    for i, c in enumerate(t.columns):
        fig.add_trace(go.Scatter(x=MON, y=t[c], name=c, mode="lines", stackgroup="one", line=dict(width=1.5, shape="spline", smoothing=.7, color=COLORWAY[i % 6]),
                                 fillcolor=_rgba(COLORWAY[i % 6], .55), hovertemplate=f"{c}<br>%{{y:.0f}}% of visits<extra></extra>"))
    fig.update_yaxes(title="Share of visits", ticksuffix="%", range=[0, 100])
    return base(fig, 360, legend=True)


# ------------------------------------------------------------------ Trip planner
def mode_donut(p: pd.Series) -> go.Figure:
    p = p.reindex(MODES).fillna(0)
    fig = go.Figure(go.Pie(labels=p.index, values=p.values, hole=.64, sort=False, marker=dict(colors=[MODE_COLORS[m] for m in p.index], line=dict(color="#FFFFFF", width=3)),
                           textinfo="label+percent", textfont=dict(size=13), hovertemplate="%{label}: %{percent}<extra></extra>"))
    top = p.idxmax()
    fig.add_annotation(text=f"<b>{top}</b><br><span style='font-size:13px;color:{T['mute']}'>most likely</span>", showarrow=False, font=dict(size=22))
    return base(fig, 340)


def rating_lollipop(pr: pd.DataFrame, n: int = 8) -> go.Figure:
    d = pr.head(n).iloc[::-1]
    xs, ys = [], []
    lo = max(1.0, d.PredictedRating.min() - .25)
    for r in d.itertuples():
        xs += [lo, r.PredictedRating, None]; ys += [r.Attraction, r.Attraction, None]
    fig = go.Figure(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="rgba(20,33,61,.22)", width=2), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=d.PredictedRating, y=d.Attraction, mode="markers+text", text=[f"{v:.2f}" for v in d.PredictedRating], textposition="middle right",
                             marker=dict(size=16, color=T["sun"], line=dict(width=1.5, color="rgba(255,255,255,.7)")), hovertemplate="<b>%{y}</b><br>expected rating %{x:.2f}<extra></extra>"))
    fig.update_xaxes(range=[lo, 5.05], title="Expected rating"); fig.update_yaxes(title=None)
    return base(fig, 380)


# ------------------------------------------------------------------ Accuracy page
def dumbbell(rows: list[tuple[str, list[tuple[str, float, str]]]], xtitle: str, fmt: str = "{:.2f}", h: int = 260, pct: bool = False) -> go.Figure:
    """rows = [(row label, [(series name, value, colour), ...]), ...]  -> a line per row from the lowest to the highest dot."""
    fig, seen = go.Figure(), set()
    for lab, pts in rows:
        v = [p[1] for p in pts]
        fig.add_trace(go.Scatter(x=[min(v), max(v)], y=[lab, lab], mode="lines", line=dict(color="rgba(20,33,61,.22)", width=3), hoverinfo="skip", showlegend=False))
    for lab, pts in rows:
        for name, val, col in pts:
            fig.add_trace(go.Scatter(x=[val], y=[lab], mode="markers+text", name=name, legendgroup=name, showlegend=name not in seen, text=[fmt.format(val * (100 if pct else 1)) + ("%" if pct else "")],
                                     textposition="top center", marker=dict(size=18, color=col, line=dict(width=1.5, color="rgba(255,255,255,.7)")), hovertemplate=f"{name}: {fmt.format(val * (100 if pct else 1))}<extra></extra>"))
            seen.add(name)
    fig.update_xaxes(title=xtitle, tickformat=".0%" if pct else None); fig.update_yaxes(title=None)
    return base(fig, h, legend=True)


# ------------------------------------------------------------------ Mini "recap" charts: one small, friendly chart at the end of each page
def _mini(fig: go.Figure, h: int = 250, title: str | None = None) -> go.Figure:
    base(fig, h, title)
    fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=46 if title else 10, b=10))
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(showgrid=False, zeroline=False)
    try:                                    # rounded bars (needs a recent Plotly; silently skipped on older ones)
        fig.update_traces(marker_cornerradius=8, selector=dict(type="bar"))
    except Exception:
        pass
    return fig


def mini_happy(df: pd.DataFrame) -> go.Figure:
    h, o, u = int((df.Rating >= 4).sum()), int((df.Rating == 3).sum()), int((df.Rating <= 2).sum())
    fig = go.Figure(go.Pie(labels=["Happy (4-5 stars)", "Okay (3 stars)", "Unhappy (1-2 stars)"], values=[h, o, u], hole=.68, sort=False,
                           marker=dict(colors=[T["primary"], T["sky"], T["pink"]], line=dict(color="#0A0A0A", width=3)), textinfo="none", hovertemplate="%{label}: %{percent}<extra></extra>"))
    fig.add_annotation(text=f"<b>{df.Rating.mean():.1f}</b> ★", showarrow=False, font=dict(size=26))
    fig.update_layout(legend=dict(orientation="h", y=-0.02, x=0.5, xanchor="center", font=dict(size=11)))
    return _mini(fig, 260, "😊 How happy are visitors?").update_layout(showlegend=True)


def mini_podium(sc: pd.DataFrame) -> go.Figure:
    top = sc.head(3).reset_index(drop=True)
    order = [1, 0, 2] if len(top) == 3 else list(range(len(top)))
    medals, cols = ["🥇", "🥈", "🥉"], [T["primary"], T["sky"], T["orange"]]
    names = [top.Attraction[i] for i in order]
    fig = go.Figure(go.Bar(x=[n[:13] + ("…" if len(n) > 13 else "") for n in names], y=[int(top.Visits[i]) for i in order], customdata=names, marker=dict(color=[cols[i] for i in order]),
                           text=[f"{medals[i]}<br>{int(top.Visits[i]):,}" for i in order], textposition="outside", cliponaxis=False, hovertemplate="%{customdata}: %{y:,} visits<extra></extra>"))
    fig.update_yaxes(visible=False, range=[0, int(top.Visits.max()) * 1.4]); fig.update_xaxes(tickfont=dict(size=10))
    return _mini(fig, 260, "🏆 The busiest places")


def mini_countries(df: pd.DataFrame) -> go.Figure:
    c = df.UserCountry.value_counts(normalize=True).head(5).iloc[::-1]
    fig = go.Figure(go.Bar(x=c.values, y=c.index, orientation="h", marker=dict(color=T["primary"]), text=[f"{v:.0%}" for v in c.values], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:.1%} of visits<extra></extra>"))
    fig.update_xaxes(visible=False, range=[0, c.max() * 1.3]); fig.update_yaxes(tickfont=dict(size=12))
    return _mini(fig, 260, "🌍 Top 5 home countries")


def mini_sparkline(df: pd.DataFrame) -> go.Figure:
    m = df.groupby("VisitMonth").size().reindex(range(1, 13), fill_value=0)
    pk, lo = int(m.idxmax()), int(m.idxmin())
    fig = go.Figure(go.Scatter(x=MON, y=m.values, mode="lines", line=dict(color=T["primary"], width=3, shape="spline", smoothing=.8), fill="tozeroy",
                               fillgradient=dict(type="vertical", colorscale=[[0, "rgba(0,123,167,0)"], [1, "rgba(0,123,167,.45)"]]), hovertemplate="%{x}: %{y:,} visits<extra></extra>"))
    for mth, col, txt in [(pk, T["pink"], "busiest"), (lo, T["sky"], "quietest")]:
        fig.add_trace(go.Scatter(x=[MON[mth - 1]], y=[int(m[mth])], mode="markers+text", text=[f"{txt}<br>{MON[mth - 1]}"], textposition="top center", showlegend=False, hoverinfo="skip",
                                 marker=dict(size=11, color=col, line=dict(width=2, color="#FFFFFF"))))
    fig.update_yaxes(visible=False, range=[0, int(m.max()) * 1.45]); fig.update_xaxes(tickfont=dict(size=10))
    return _mini(fig, 260, "📅 The year at a glance")


def mini_mode_bars(pm: pd.Series) -> go.Figure:
    p = pm.reindex(MODES).fillna(0); top = p.idxmax()
    fig = go.Figure(go.Bar(x=list(p.index), y=p.values, marker=dict(color=[T["pink"] if m == top else T["primary"] for m in p.index]), text=[f"{v:.0%}" for v in p.values],
                           textposition="outside", cliponaxis=False, hovertemplate="%{x}: %{y:.0%}<extra></extra>"))
    fig.update_yaxes(visible=False, range=[0, max(float(p.max()) * 1.35, .1)]); fig.update_xaxes(tickfont=dict(size=11))
    return _mini(fig, 260, "🧳 Likely trip style")


def mini_hits(rr: float, rc: float, ours: float) -> go.Figure:
    vals = [rr, rc, ours]
    fig = go.Figure(go.Bar(x=["Random 5", "Popular 5", "Our 5"], y=vals, marker=dict(color=[T["mute"], T["sky"], T["primary"]]), text=[f"{v:.0%}" for v in vals],
                           textposition="outside", cliponaxis=False, hovertemplate="%{x}: %{y:.0%} find their place<extra></extra>"))
    fig.update_yaxes(visible=False, range=[0, max(vals) * 1.35])
    return _mini(fig, 260, "🎯 Right place in the top 5?")


def mini_kept(kept: int, removed: int) -> go.Figure:
    fig = go.Figure(go.Pie(labels=["Kept", "Removed (repeats)"], values=[kept, removed], hole=.68, sort=False, marker=dict(colors=[T["primary"], T["pink"]], line=dict(color="#0A0A0A", width=3)),
                           textinfo="none", hovertemplate="%{label}: %{value:,}<extra></extra>"))
    fig.add_annotation(text=f"<b>{kept / (kept + removed):.0%}</b><br><span style='font-size:12px'>kept</span>", showarrow=False, font=dict(size=24))
    fig.update_layout(legend=dict(orientation="h", y=-0.02, x=0.5, xanchor="center", font=dict(size=11)))
    return _mini(fig, 260, "🧹 After cleaning").update_layout(showlegend=True)


# ==================================================================================================
# 5. PLAIN-LANGUAGE PAGE SUMMARIES
# ==================================================================================================
PAGES = ["Big Picture", "Places", "Visitors", "When to Go", "Trip Planner", "How Accurate?", "Data Notes"]

def _groups(sc: pd.DataFrame) -> pd.Series:
    mv, mr = sc.Visits.median(), sc.AvgRating.median()
    return pd.Series({"gems": int(((sc.Visits < mv) & (sc.AvgRating >= mr)).sum()), "fav": int(((sc.Visits >= mv) & (sc.AvgRating >= mr)).sum())})


def page_brief(page: str, df: pd.DataFrame, k: dict, sc: pd.DataFrame, meta: dict | None = None) -> tuple[list[str], str]:
    mon = df.groupby(["VisitMonth", "MonthName"]).size().rename("v").reset_index().sort_values("v", ascending=False)
    if page == "Big Picture":
        cont = df.UserContinent.value_counts(normalize=True)
        return ([f"{k['visits']:,} visits were rated by {k['users']:,} tourists - on average {k['avg_rating']:.1f} out of 5.",
                 f"{k['pct_45'] * 100:.0f} out of every 100 visits were rated 4 or 5 stars: most people are happy.",
                 f"{cont.index[0]} sends the most visitors ({cont.iloc[0] * 100:.0f}%).",
                 f"{sc.iloc[0].Attraction} is the most visited place."],
                "Use the filter bar to look at one country, one type of place or one travel style.")
    if page == "Places":
        g = _groups(sc); best = sc[sc.Visits >= 100].sort_values("AvgRating").iloc[-1] if (sc.Visits >= 100).any() else sc.sort_values("AvgRating").iloc[-1]
        return ([f"{sc.iloc[0].Attraction} is the busiest place; the top 5 places hold {sc.head(5).Share.sum() * 100:.0f}% of all visits.",
                 f"{best.Attraction} has the best rating ({best.AvgRating:.2f}).",
                 f"{g['gems']} places are 'hidden gems' (loved, but not crowded).",
                 "Being busy does not mean being loved - check the bubble chart."],
                "Pick a place in the audience chart to see who goes there.")
    if page == "Visitors":
        c = df.UserCountry.value_counts()
        return ([f"{c.index[0]} sends the most visitors ({c.iloc[0] / len(df) * 100:.0f}%).",
                 f"Visitors come from {df.UserCountry.nunique()} countries; the top 5 make up {c.head(5).sum() / len(df) * 100:.0f}%.",
                 f"{df.IsDomestic.mean() * 100:.0f}% of visits are by people who live in Indonesia.",
                 f"{df.VisitMode.value_counts().index[0]} is the most common way to travel."],
                "Drag the globe to spin it.")
    if page == "When to Go":
        hol = df.groupby("VisitMonth").size()
        h = hol[hol.index.isin([6, 7, 8, 12])].mean() / hol[~hol.index.isin([6, 7, 8, 12])].mean() - 1 if hol.index.nunique() > 4 else float("nan")
        return ([f"{mon.iloc[0].MonthName} is the busiest month, {mon.iloc[-1].MonthName} the quietest.",
                 f"School-holiday months (Jun-Aug, Dec) are {h:+.0%} busier than the rest.",
                 f"Quietest months are {', '.join(mon.tail(3).MonthName[::-1])} - good for avoiding crowds.",
                 "Visits dropped sharply after March 2020 (COVID-19)."],
                "Data from 2020 onwards is thin, so treat it with care.")
    if page == "Trip Planner":
        return (["Pick a country and a month to get a likely travel style and a list of places to try.",
                 "If the visitor has already been to some places, use the 'Returning visitor' tab.",
                 "Results are likelihoods, not promises."], "The planner uses the full dataset, not the filters.")
    if page == "How Accurate?":
        return (["The system makes three kinds of guesses: a star rating, a travel style, and a list of places.",
                 "Each guess is compared with a simple 'no-brainer' guess to see if it is really better.",
                 "The rating and travel-style guesses are only a little better; the place suggestions are clearly better."],
                "Honest numbers are shown, including where the system is weak.")
    return ([f"{len(df):,} visits match the current filters.", "3,722 repeated entries were removed during cleaning.",
             "City names were not reliable, so we use country and continent instead."], "Open the cleaning notes below.")


# ==================================================================================================
# 6-7. PAGES + APP SHELL
# ==================================================================================================
st.set_page_config(page_title="Tourism Experience Analytics", page_icon="🌴", layout="wide", initial_sidebar_state="collapsed")
T, MODES = TOKENS, MODE_ORDER


# ----------------------------------------------------------------------------- data + models
@st.cache_data(show_spinner="Loading visits")
def get_data() -> pd.DataFrame:
    return load_clean()


@st.cache_resource(show_spinner="Loading models")
def get_models() -> dict:
    d = MODEL_DIR
    meta = json.load(open(d / "model_metadata.json"))
    return {"reg": joblib.load(d / "regression_model.joblib"), "clf": joblib.load(d / "classification_model.joblib"), "rec": joblib.load(d / "recommender.joblib"),
            "meta": meta, "att": pd.read_csv(d / "attractions.csv"), "geo": pd.read_csv(d / "geo_lookup.csv").set_index("UserCountry"),
            "pop": {int(k): v for k, v in meta["popularity"].items()}, "metrics": pd.read_csv(d / "model_metrics.csv", index_col=[0, 1])}


# ----------------------------------------------------------------------------- layout helpers
def inject_js(js: str, tag: str) -> None:
    """Runs a script inside the main page (used for the floating AI button + drag/close behaviour)."""
    boot = ("<script>(function(){try{var d=window.parent.document;if(d.getElementById('%s'))return;var s=d.createElement('script');"
            "s.id='%s';s.textContent=%s;d.head.appendChild(s);}catch(e){}})();</script>" % (tag, tag, json.dumps(js)))
    with st.container(key="jshost"):
        try:
            st.iframe(boot, height=1)
        except (AttributeError, TypeError):
            components.html(boot, height=0)


def plot(fig, key: str) -> None:
    cfg = {"displayModeBar": False}
    try:
        st.plotly_chart(fig, width="stretch", key=key, config=cfg)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, key=key, config=cfg)


def hero(title: str, sub: str) -> None:
    st.markdown(f'<div class="hero"><div class="stripe"></div><div class="kick">TOURISM EXPERIENCE ANALYTICS / INDONESIA</div>'
                f'<div class="h1">{html.escape(title)}</div><div class="sub">{html.escape(sub)}</div></div>', unsafe_allow_html=True)


def short(bullets: list[str]) -> None:
    st.markdown('<div class="short">' + "".join(f'<div class="b"><em>{i + 1:02d}</em><span>{html.escape(b)}</span></div>' for i, b in enumerate(bullets)) + "</div>", unsafe_allow_html=True)


def section(num: str, kicker: str, title: str, desc: str = "") -> None:
    d = f'<div class="sd">{html.escape(desc)}</div>' if desc else ""
    st.markdown(f'<div class="secwrap"><span class="num">{num}</span><span class="kick2">{html.escape(kicker.upper())}</span><div class="h2">{html.escape(title)}</div>{d}</div>', unsafe_allow_html=True)


def chart(fig, key: str, how: str, says: str) -> None:
    """A chart + a plain-language card: how to read it, and what it says about the current data."""
    with st.container(border=True):
        plot(fig, key)
    st.markdown(f'<div class="explain"><div class="c"><div class="h">How to read this</div><p>{how}</p></div>'
                f'<div class="c k"><div class="h">What it says</div><p>{says}</p></div></div>', unsafe_allow_html=True)


def kpi_row(items: list[tuple[str, str, str]]) -> None:
    out = ['<div class="kpis">']
    for i, (label, value, nt) in enumerate(items):
        out.append(f'<div class="kpi" style="animation-delay:{i * 60}ms"><div class="l">{html.escape(label)}</div><div class="v">{html.escape(value)}</div><div class="n">{html.escape(nt)}</div></div>')
    st.markdown("".join(out) + "</div>", unsafe_allow_html=True)


def note(text: str) -> None:
    st.markdown(f'<div class="note">{html.escape(text)}</div>', unsafe_allow_html=True)


def pct(x: float, d: int = 0) -> str:
    return f"{x * 100:.{d}f}%"


# ----------------------------------------------------------------------------- pages
def page_big(df, k, sc):
    hero("Where visitors go, who they are, and how happy they are", "A plain-English tour of 49,000 tourist visits to Bali, Malang and Yogyakarta.")
    short(page_brief("Big Picture", df, k, sc)[0])
    kpi_row([("Visits", f"{k['visits']:,}", "ratings left by tourists"), ("Tourists", f"{k['users']:,}", f"from {k['countries']} countries"),
             ("Average rating", f"{k['avg_rating']:.1f} / 5", "5 = loved it"), ("Happy visits", pct(k["pct_45"]), "rated 4 or 5 stars"),
             ("Unhappy visits", pct(k["pct_low"]), "rated 1 or 2 stars"), ("Live in Indonesia", pct(k["pct_domestic"]), "the rest are foreign visitors")])
    section("01", "The journey", "From home country to the place they visit", "Follow a ribbon from left to right.")
    cm = df.groupby(["UserContinent", "VisitMode"]).size().sort_values(ascending=False)
    (c0, m0), v0 = cm.index[0], cm.iloc[0]
    chart(flow_sankey(df), "bp_flow", "Left: the continent visitors live in. Middle: how they travel (couple, family...). Right: the kind of place they visit. A thicker ribbon means more visitors.",
          f"The biggest single group is <b>{c0}</b> visitors travelling as <b>{m0}</b> ({v0 / len(df) * 100:.0f}% of all visits).")
    section("02", "Places", "Which places are the biggest, and which are loved?", "Every box is a place.")
    chart(places_treemap(sc), "bp_tree", "A bigger box means more visitors. The colour shows happiness: <b>green = very happy</b>, yellow = ok, coral = less happy.",
          f"The 5 biggest places hold <b>{sc.head(5).Share.sum() * 100:.0f}%</b> of all visits. <b>{sc.iloc[0].Attraction}</b> is the biggest.")
    section("03", "Over time", "How many people visited each month")
    ts = df.groupby("VisitDate").size().rename("Visits").reset_index()
    pk = ts.loc[ts.Visits.idxmax()]
    chart(trend_mountain(ts), "bp_ts", "The higher the line, the more visitors that month. The shaded area on the right is the COVID-19 period.",
          f"The busiest month was <b>{pk.VisitDate:%B %Y}</b> with <b>{int(pk.Visits):,}</b> visits - <b>{(pk.Visits / ts.Visits.mean() - 1) * 100:.0f}% above</b> the monthly average.")
    section("04", "Travel style", "If 100 visitors walked in...")
    vm = df.VisitMode.value_counts(normalize=True)
    chart(pictogram(df), "bp_pict", "Each dot is one visitor out of 100. The colour shows how they travelled.",
          f"<b>{vm.index[0]}</b> is the most common ({vm.iloc[0] * 100:.0f} out of 100). Only <b>{vm.get('Business', 0) * 100:.0f}</b> out of 100 travel for business.")


def page_places(df, k, sc):
    hero("Places: busy, loved, or both?", "Which places are crowded, which ones people rate highest, and who goes where.")
    short(page_brief("Places", df, k, sc)[0])
    section("01", "Crowd favourites and hidden gems", "Popularity vs happiness", "Each bubble is one place.")
    mv, mr = sc.Visits.median(), sc.AvgRating.median()
    gems = sc[(sc.Visits < mv) & (sc.AvgRating >= mr)].sort_values("AvgRating", ascending=False).head(3).Attraction.tolist()
    chart(quadrant(sc), "pl_quad", "Right = more visitors. Up = happier visitors. <b>Top-left</b> are hidden gems: loved, but not crowded. <b>Bottom-right</b> are busy places that are only average.",
          ("Hidden gems right now: <b>" + ", ".join(gems) + "</b>." if gems else "No hidden gems in this selection - try widening the filters."))
    section("02", "By type of place", "Which kinds of places do people like best?")
    t = df.groupby("AttractionType").Rating.mean().sort_values()
    chart(type_lollipop(df), "pl_type", "Each dot is a type of place. The dot to the right of the yellow line is rated <b>better than average</b>; to the left, worse. Bigger dot = more visitors.",
          f"<b>{t.index[-1]}</b> rate highest ({t.iloc[-1]:.2f}); <b>{t.index[0]}</b> lowest ({t.iloc[0]:.2f}).")
    section("03", "Who goes there?", "Pick a place to see its audience")
    pick = st.selectbox("Choose a place", sc.Attraction.tolist(), key="pl_pick")
    a = df[df.Attraction == pick].VisitMode.value_counts(normalize=True).reindex(MODES).fillna(0)
    allp = df.VisitMode.value_counts(normalize=True).reindex(MODES).fillna(0)
    diff = (a - allp).sort_values()
    up, dn = diff.index[-1], diff.index[0]
    chart(audience_radar(df, pick), "pl_radar", "The grey shape is the average across all places. The coral shape is this place. Where yellow sticks out, that type of traveller is <b>more common here</b>.",
          f"At <b>{pick}</b> there are more <b>{up}</b> travellers than usual ({a[up] * 100:.0f}% vs {allp[up] * 100:.0f}%) and fewer <b>{dn}</b> ({a[dn] * 100:.0f}% vs {allp[dn] * 100:.0f}%).")
    section("04", "The full list", "All places in numbers")
    st.dataframe(sc[["Attraction", "AttractionType", "AttractionLocation", "Visits", "AvgRating", "PctLow"]].rename(columns={"AttractionType": "Type", "AttractionLocation": "Where", "AvgRating": "Avg rating", "PctLow": "Unhappy visits"}),
                 hide_index=True, width="stretch", column_config={"Avg rating": st.column_config.NumberColumn(format="%.2f"), "Unhappy visits": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=0.5)})


def page_visitors(df, k, sc):
    hero("Visitors: where they come from", "Countries and continents, and how happy each group is.")
    short(page_brief("Visitors", df, k, sc)[0])
    c = df.UserCountry.value_counts()
    section("01", "The world", "A globe of visitors", "Spin it with your mouse or finger.")
    chart(globe(df), "vi_globe", "<b>Drag to spin the globe.</b> A bigger bubble means more visitors from that country. The colour shows how happy they were (green = happy, coral = less happy). The yellow stars are the three places they visit.",
          f"<b>{c.index[0]}</b> sends the most visitors ({c.iloc[0] / len(df) * 100:.0f}%). The top 5 countries together make up <b>{c.head(5).sum() / len(df) * 100:.0f}%</b>.")
    section("02", "Continents and countries", "Click a slice to zoom in")
    ct = df.UserContinent.value_counts()
    chart(sunburst(df), "vi_sun", "The inner ring is the continent; the outer ring is the main countries inside it. <b>Click a slice to zoom</b>, click the centre to go back.",
          f"<b>{ct.index[0]}</b> is the biggest continent ({ct.iloc[0] / len(df) * 100:.0f}%), then <b>{ct.index[1] if len(ct) > 1 else '-'}</b>.")
    section("03", "Happiness by country", "Who is happiest, who is hardest to please?")
    mn = st.slider("Only show countries with at least this many visits", 50, 1000, 150, 50, key="vi_min")
    fig = country_dots(df, mn)
    if fig is None:
        st.info("No country has that many visits in the current selection.")
    else:
        r = df.groupby("UserCountry").Rating.agg(["mean", "size"]).query("size >= @mn").sort_values("mean")
        chart(fig, "vi_dots", "Each dot is a country. A dot to the right of the yellow line is <b>happier than average</b>, to the left is less happy.",
              f"Happiest: <b>{r.index[-1]}</b> ({r['mean'].iloc[-1]:.2f}). Hardest to please: <b>{r.index[0]}</b> ({r['mean'].iloc[0]:.2f}).")


def page_when(df, k, sc):
    hero("When to go", "The busy seasons, the quiet months, and what COVID-19 did.")
    short(page_brief("When to Go", df, k, sc)[0])
    m = df.groupby(["VisitMonth", "MonthName"]).size().rename("Visits").reset_index()
    section("01", "The year as a clock", "Which months are busy?")
    chart(year_clock(df), "wg_clock", "Think of a clock face with the 12 months around it. The <b>longer and brighter</b> the bar, the more visitors that month.",
          f"Busiest: <b>{m.loc[m.Visits.idxmax(), 'MonthName']}</b>. Quietest: <b>{m.loc[m.Visits.idxmin(), 'MonthName']}</b>. Plan around the quiet months to avoid crowds.")
    section("02", "Years and months together", "A mountain of visitors", "Drag to rotate.")
    chart(terrain(df), "wg_terrain", "Like a mountain map. <b>Height = number of visitors.</b> Drag with your mouse to rotate it. Each row of the map is a year.",
          "Notice the <b>cliff after 2019</b>: visits collapse once COVID-19 starts. Before that, the same seasonal ridge repeats every year.")
    section("03", "What people do each month", "Do the types of places change with the season?")
    th = pd.crosstab(df.VisitMonth, df.AttractionTheme, normalize="index")
    top_th = th.idxmax(axis=1).value_counts().index[0] if len(th) else "-"
    chart(theme_stream(df), "wg_stream", "Each coloured band is a kind of place. The <b>thicker the band</b> in a month, the bigger its share of that month's visits. All months add up to 100%.",
          f"<b>{top_th}</b> is the biggest slice in most months.")
    section("04", "COVID-19", "Before vs after March 2020")
    pre, post = df[df.VisitDate < "2020-03-01"], df[df.VisitDate >= "2020-03-01"]
    if len(pre) and len(post):
        kpi_row([("Visits per month, before", f"{pre.groupby('VisitDate').size().mean():,.0f}", f"{len(pre):,} visits"), ("Visits per month, after", f"{post.groupby('VisitDate').size().mean():,.0f}", f"{len(post):,} visits"),
                 ("Rating before", f"{pre.Rating.mean():.2f}", ""), ("Rating after", f"{post.Rating.mean():.2f}", "few visits, so less certain")])
    else:
        st.info("Widen the years in the filter to include both before and after 2020.")


def rec_cards(r: pd.DataFrame, extra: pd.DataFrame | None = None) -> None:
    ex = extra.set_index("Attraction").PredictedRating.to_dict() if extra is not None else {}
    for i, x in enumerate(r.itertuples(), 1):
        right = f"expected rating <b>{ex[x.Attraction]:.2f}</b>" if x.Attraction in ex else f"average rating <b>{x.AvgRating:.2f}</b>"
        st.markdown(f'<div class="rec"><div class="rk">{i}</div><div><div class="nm">{html.escape(x.Attraction)}</div><div class="mt">{html.escape(x.AttractionType)} · {html.escape(x.AttractionLocation)}</div></div>'
                    f'<div class="sc">{right}<br>all visitors: {x.AvgRating:.2f}</div></div>', unsafe_allow_html=True)


def cold_recs(rec, ctx: dict, k: int, quality: float) -> pd.DataFrame:
    """Recommendations from the visitor's profile only. If no travel style is chosen we use the country hierarchy."""
    r = copy.copy(rec)
    if ctx.get("VisitMode") is None:
        r.chain_ = [(), ("UserContinent",), ("UserCountry",)]
    return r.recommend(ctx, k=k, weights={"segment": 1.0, "quality": quality})


def page_planner(df, k, sc):
    M = get_models(); meta, att, geo, rec = M["meta"], M["att"], M["geo"], M["rec"]
    hero("Trip Planner", "Tell us who is travelling. We suggest a likely travel style and the places to try.")
    short(page_brief("Trip Planner", df, k, sc)[0])
    t1, t2 = st.tabs(["New visitor", "Returning visitor"])
    countries = sorted(geo.index); dflt = countries.index("Australia") if "Australia" in countries else 0
    with t1:
        c = st.columns([2, 1.2, 1.4, 1.4, 1.8])
        country = c[0].selectbox("Where does the visitor live?", countries, index=dflt, key="pl_country")
        month = c[1].selectbox("Month of the trip", list(range(1, 13)), index=7, format_func=lambda m: calendar.month_abbr[m], key="pl_month")
        mode = c[2].selectbox("Travelling as", ["Not sure"] + MODES, key="pl_mode")
        nrec = c[3].slider("How many places", 3, 10, 5, key="pl_n")
        qw = c[4].slider("Popular  ↔  Highly rated", 0.0, 1.0, float(meta["cold_start"]["quality_weight"]), 0.05, key="pl_q", help="Left: suggest the places most visitors like you go to. Right: favour places with higher ratings.")
        g = geo.loc[country]; continent, region = g.UserContinent, g.UserRegion
        st.caption(f"{country} · {region} · {continent}")
        pm = tu.predict_mode_for_profile(M["clf"], meta["mode_classes"], att, M["pop"], continent, region, country, month)
        pr = tu.predict_ratings_for_profile(M["reg"], att, continent, region, country, month)
        r = cold_recs(rec, {"UserContinent": continent, "UserCountry": country, "VisitMode": None if mode == "Not sure" else mode}, nrec, qw)
        section("01", "Travel style", "What kind of trip is this probably?")
        chart(mode_donut(pm), "pl_donut", "Each slice is a way of travelling. A bigger slice means <b>more likely</b>.",
              f"Most likely <b>{pm.index[0]}</b> ({pm.iloc[0] * 100:.0f}%), then <b>{pm.index[1]}</b> ({pm.iloc[1] * 100:.0f}%). This is only a mild lean - travel style is hard to guess, so treat it as a <b>hint</b>.")
        section("02", "Places to try", "Where should this visitor go?")
        a, b = st.columns([3, 2])
        with a:
            rec_cards(r, pr)
        with b:
            chart(rating_lollipop(pr), "pl_rate", "The further right the dot, the higher the rating we expect <b>this kind of visitor</b> to give.", "The differences between places are bigger than the differences between visitors.")
        note("Suggestions favour places that visitors like this one tend to choose, optionally blended with each place's average rating (use the slider).")
    with t2:
        st.write("Tell us what this visitor has already done and how they rated it.")
        inv = {v: k_ for k_, v in att.set_index("AttractionId").Attraction.to_dict().items()}
        c = st.columns(3)
        country2 = c[0].selectbox("Where does the visitor live?", countries, index=dflt, key="pl2_country")
        mode2 = c[1].selectbox("Travelling as", ["Not sure"] + MODES, key="pl2_mode")
        n2 = c[2].slider("How many places", 3, 10, 5, key="pl2_n")
        picked = st.multiselect("Places already visited", sorted(inv), key="pl2_pick")
        hist = {}
        if picked:
            cols = st.columns(min(len(picked), 4))
            for i, nm in enumerate(picked):
                hist[inv[nm]] = cols[i % len(cols)].select_slider(nm[:30], [1, 2, 3, 4, 5], value=5, key=f"pl2_r_{inv[nm]}")
        g2 = geo.loc[country2]; ctx = {"UserContinent": g2.UserContinent, "UserCountry": country2, "VisitMode": None if mode2 == "Not sure" else mode2}
        cold = cold_recs(rec, ctx, n2, float(meta["cold_start"]["quality_weight"]))
        if hist:
            warm = rec.recommend(ctx, ratings=hist, k=n2)
            x1, x2 = st.columns(2)
            with x1: st.markdown("**Personalised (uses what they did)**"); rec_cards(warm)
            with x2: st.markdown("**General (ignores their history)**"); rec_cards(cold)
            note("Personalised picks look at places that visitors who liked the same things also visited.")
        else:
            st.info("Pick at least one place above to see personalised picks. Below is the general list for this visitor.")
            rec_cards(cold)


def _tbl(mt: pd.DataFrame, key: str) -> pd.DataFrame:
    t = mt.loc[key].dropna(axis=1, how="all").reset_index(drop=True)
    return t.rename(columns={t.columns[0]: "name"})


def page_accuracy(df, k, sc):
    M = get_models(); mt = M["metrics"]
    hero("How accurate is it?", "Three guessing jobs, each compared with a simple 'no-brainer' guess. Honest numbers, including where it is weak.")
    short(page_brief("How Accurate?", df, k, sc)[0])
    reg, clf, cold, warm = _tbl(mt, "regression_cv"), _tbl(mt, "classification_cv"), _tbl(mt, "cold_start_test"), _tbl(mt, "warm_start_test")
    g = reg[reg.name.str.startswith("Baseline: global")].iloc[0].rmse; a = reg[reg.name.str.startswith("Baseline: attraction")].iloc[0].rmse
    ours = reg[~reg.name.str.startswith("Baseline")].sort_values("rmse").iloc[0].rmse
    section("01", "Job 1", "Guessing the star rating", "How many stars will this visitor give?")
    chart(dumbbell([("Typical error (stars)", [("Always guess the overall average", g, T["mute"]), ("Use each place's own average", a, T["sky"]), ("Our model", ours, T["primary"])])], "Typical mistake, in stars  (lower is better)", "{:.2f}", 230), "ac_reg",
          "Each dot is a method. The <b>further left</b>, the smaller its typical mistake.",
          f"Our model is wrong by about <b>{ours:.2f} stars</b>, only <b>{(a - ours) / a * 100:.1f}% better</b> than simply using each place's average. Ratings depend a lot on personal mood, which we cannot see.")
    maj = clf[clf.name.str.startswith("Baseline: majority")].iloc[0]; bc = clf[~clf.name.str.startswith("Baseline")].sort_values("f1_macro", ascending=False).iloc[0]
    section("02", "Job 2", "Guessing the travel style", "Couple, family, friends, solo or business?")
    chart(dumbbell([("Balanced score", [("Always say 'Couples'", maj.f1_macro, T["mute"]), ("Our model", bc.f1_macro, T["primary"])])], "Balanced score across all five styles  (higher is better)", "{:.2f}", 230), "ac_clf",
          "The score is <b>fair to every travel style</b>, including the rare ones. Further right is better.",
          f"Our model scores <b>{bc.f1_macro:.2f}</b> vs <b>{maj.f1_macro:.2f}</b> for always saying 'Couples'. It spots Couples and Family reasonably, but is weak on Friends, Solo and Business. Use it as a hint, not a fact.")
    c_row = cold[cold.name.str.contains("chosen")].iloc[0] if cold.name.str.contains("chosen").any() else cold.sort_values("Hit@5").iloc[-1]
    w_row = warm[warm.name.str.contains("final")].iloc[0] if warm.name.str.contains("final").any() else warm.sort_values("Hit@5").iloc[-1]
    rr, rc, wr, wc = (cold[cold.name == "Random"].iloc[0], cold[cold.name == "Global popularity"].iloc[0], warm[warm.name == "Random"].iloc[0], warm[warm.name == "Global popularity"].iloc[0])
    section("03", "Job 3", "Suggesting places", "If we give 5 suggestions, is the place they actually chose in the list?")
    chart(dumbbell([("New visitor", [("Random 5 places", rr["Hit@5"], T["mute"]), ("Most popular 5", rc["Hit@5"], T["sky"]), ("Our 5 picks", c_row["Hit@5"], T["primary"])]),
                      ("Returning visitor", [("Random 5 places", wr["Hit@5"], T["mute"]), ("Most popular 5", wc["Hit@5"], T["sky"]), ("Our 5 picks", w_row["Hit@5"], T["primary"])])],
                     "Out of 100 visitors, how many find their place in our top 5  (higher is better)", "{:.0f}", 320, pct=True), "ac_rec",
          "Each dot shows how often the place a visitor really went to appeared in the 5 suggestions. <b>Further right = better.</b>",
          f"For new visitors we hit <b>{c_row['Hit@5'] * 100:.0f} out of 100</b> (random: {rr['Hit@5'] * 100:.0f}). For returning visitors <b>{w_row['Hit@5'] * 100:.0f} out of 100</b>. Only 30 places exist, and a few get most visitors, so the popular list is already hard to beat.")
    with st.expander("What do these words mean?"):
        st.markdown("- **Typical mistake**: on average, how many stars the guess is off.\n- **Balanced score**: how well we guess *every* travel style, not just the common ones. 1.0 is perfect, 0.2 is random guessing.\n"
                    "- **Top 5 hit**: the place the visitor really chose is among our 5 suggestions.\n- **Baseline / no-brainer**: a simple guess that needs no intelligence. A real model must beat it.")
    section("04", "Limits", "Read this before you rely on it")
    st.markdown('<div class="card"><h4>What to remember</h4><ul><li>Only <b>30 places</b>, all in Indonesia, so suggestions come from this list only.</li><li>Most ratings are 4-5 stars, so it is hard to predict the rare low ones.</li>'
                '<li><b>Business</b> trips are about 1% of the data, so they are very hard to predict.</li><li>Data after 2020 is thin because of COVID-19.</li></ul></div>', unsafe_allow_html=True)


def page_data(df, k, sc):
    hero("Data Notes", "How the data was cleaned, what we could not trust, and the records behind every chart.")
    short(page_brief("Data Notes", df, k, sc)[0])
    t1, t2, t3 = st.tabs(["Cleaning", "Browse the data", "What each column means"])
    with t1:
        kpi_row([("Clean visits", f"{len(get_data()):,}", "52,930 before cleaning"), ("Repeated entries removed", "3,722", "same visit saved twice"), ("Tourists", f"{get_data().UserId.nunique():,}", "76% rated just one place"), ("Places", "30", "all in Indonesia")])
        st.markdown("""
| Problem we found | What we did |
|---|---|
| The city code on each place pointed to cities in Africa | Ignored it; used the real location (Bali, Malang, Yogyakarta) |
| About 18% of visitors had a city that did not match their country; some "cities" were country names | Use country and continent only |
| 3,722 visits were saved twice | Removed the copies |
| 19 visitors had no region, 4 had no city | Marked as "Unknown" |
| 2020-2022 has only about 1.5% of the visits | Added a COVID-period flag; read with care |
""")
    with t2:
        st.caption(f"{len(df):,} visits match the current filters (first 2,000 shown).")
        cols = ["TransactionId", "UserId", "VisitDate", "VisitMode", "Rating", "UserContinent", "UserCountry", "Attraction", "AttractionType", "AttractionLocation"]
        st.dataframe(df[cols].head(2000), hide_index=True, width="stretch")
        st.download_button("Download these visits (CSV)", df[cols].to_csv(index=False).encode(), "tourism_filtered.csv", "text/csv")
    with t3:
        st.dataframe(pd.DataFrame([("Rating", "1 to 5 stars given by the visitor"), ("VisitMode", "Business / Couples / Family / Friends / Solo"), ("UserContinent / UserCountry", "Where the visitor lives"),
                                   ("Attraction / AttractionType", "The place, and one of 17 types"), ("AttractionLocation", "Bali, Malang (East Java) or Yogyakarta"), ("VisitDate", "The month of the visit"),
                                   ("IsDomestic", "True if the visitor lives in Indonesia")], columns=["Column", "Meaning"]), hide_index=True, width="stretch")


def recap(page: str, df: pd.DataFrame, k: dict, sc: pd.DataFrame) -> None:
    """End-of-page card: 'what was on this page' in a few plain lines + one small, friendly chart."""
    B = lambda x: f"<b>{html.escape(str(x))}</b>"
    ss = st.session_state
    bullets: list[str] = []; take = ""; fig = None
    if page == "Big Picture":
        cont, mode = df.groupby(["UserContinent", "VisitMode"]).size().idxmax()
        visits, users, places = f"{k['visits']:,}", f"{k['users']:,}", k["attractions"]
        bullets = [f"We looked at {B(visits)} visits by {B(users)} tourists across {B(places)} places.",
                   f"Most visitors are happy: {B(pct(k['pct_45']))} of visits got 4-5 stars (average {B(round(k['avg_rating'], 1))} out of 5).",
                   f"The biggest group is {B(cont)} visitors travelling as {B(mode)}; the busiest place is {B(k['top_attraction'])}."]
        take = f"Demand is concentrated - the 5 biggest places get {B(pct(sc.head(5).Share.sum()))} of all visits."
        fig = mini_happy(df)
    elif page == "Places":
        mv, mr = sc.Visits.median(), sc.AvgRating.median()
        gems = sc[(sc.Visits < mv) & (sc.AvgRating >= mr)].sort_values("AvgRating", ascending=False)
        t = df.groupby("AttractionType").Rating.mean().sort_values()
        pick = ss.get("pl_pick") if ss.get("pl_pick") in set(df.Attraction) else sc.iloc[0].Attraction
        mix = df[df.Attraction == pick].VisitMode.value_counts(normalize=True)
        bullets = [f"{B(sc.iloc[0].Attraction)} is the busiest place - but busy is not the same as loved: {B(len(gems))} 'hidden gems' have fewer visitors and better-than-typical ratings."]
        if len(t) > 1:
            bullets.append(f"{B(t.index[-1])} are rated best ({t.iloc[-1]:.2f}) and {B(t.index[0])} lowest ({t.iloc[0]:.2f}).")
        bullets.append(f"At {B(pick)}, {B(mix.index[0])} travellers are the biggest group ({mix.iloc[0]:.0%}).")
        take = ("Look beyond the crowds: " + ", ".join(B(n) for n in gems.head(2).Attraction) + " are worth a look.") if len(gems) else "Compare busy and loved places before recommending a visit."
        fig = mini_podium(sc)
    elif page == "Visitors":
        c = df.UserCountry.value_counts(); t, _mv = _country_table(df)
        bullets = [f"{B(c.index[0])} sends the most visitors ({B(pct(c.iloc[0] / len(df)))}); the top 5 countries make up {B(pct(c.head(5).sum() / len(df)))}.",
                   f"Visitors come from {B(df.UserCountry.nunique())} countries, and {B(pct(df.IsDomestic.mean()))} of visits are by people living in Indonesia.",
                   f"Happiest visitors: {B(t.index[0])} ({t['mean'].iloc[0]:.2f}); hardest to please: {B(t.index[-1])} ({t['mean'].iloc[-1]:.2f})."]
        take = f"A few home markets matter most - {B(c.index[0])} alone is {B(pct(c.iloc[0] / len(df)))} of visits."
        fig = mini_countries(df)
    elif page == "When to Go":
        mm = df.groupby(["VisitMonth", "MonthName"]).size().rename("v").reset_index().sort_values("v", ascending=False)
        quiet = ", ".join(mm.tail(3).MonthName[::-1])
        hol = df.groupby("VisitMonth").size(); hm = hol.index.isin([6, 7, 8, 12])
        bullets = [f"{B(mm.iloc[0].MonthName)} is the busiest month and {B(mm.iloc[-1].MonthName)} the quietest."]
        if hm.any() and (~hm).any():
            up = f"{hol[hm].mean() / hol[~hm].mean() - 1:+.0%}"
            bullets.append(f"School-holiday months (Jun-Aug, Dec) are {B(up)} busier than the rest.")
        pre, post = df[df.VisitDate < "2020-03-01"], df[df.VisitDate >= "2020-03-01"]
        if len(pre) and len(post):
            drop = post.groupby("VisitDate").size().mean() / pre.groupby("VisitDate").size().mean() - 1
            drop_txt = f"{drop:+.0%}"
            bullets.append(f"After March 2020 (COVID-19) visits per month changed by {B(drop_txt)}.")
        take = f"For fewer crowds go in {B(quiet)}; expect the most visitors in {B(mm.iloc[0].MonthName)}."
        fig = mini_sparkline(df)
    elif page == "Trip Planner":
        M = get_models(); country = ss.get("pl_country") or "Australia"; month = int(ss.get("pl_month") or 8)
        g = M["geo"].loc[country]
        pm = tu.predict_mode_for_profile(M["clf"], M["meta"]["mode_classes"], M["att"], M["pop"], g.UserContinent, g.UserRegion, country, month)
        r = cold_recs(M["rec"], {"UserContinent": g.UserContinent, "UserCountry": country, "VisitMode": None}, 3, float(M["meta"]["cold_start"]["quality_weight"]))
        bullets = [f"For a visitor from {B(country)} in {B(calendar.month_name[month])}, the likely trip style is {B(pm.index[0])} ({pm.iloc[0]:.0%}).",
                   f"Top suggested places: {', '.join(B(n) for n in r.head(3).Attraction)}.",
                   "These are hints learnt from past visitors - not promises."]
        take = "Use the planner as a starting point, and check the 'How Accurate?' page before relying on it."
        fig = mini_mode_bars(pm)
    elif page == "How Accurate?":
        a = _acc_numbers()
        err, our_f1, maj_f1 = f"{a['ours']:.2f}", f"{a['our_f1']:.2f}", f"{a['maj_f1']:.2f}"
        bullets = [f"Star rating: off by about {B(err)} stars - only slightly better than using each place's own average.",
                   f"Travel style: a balanced score of {B(our_f1)} vs {B(maj_f1)} for always saying 'Couples' - a mild lean.",
                   f"Place suggestions: the right place is in our top 5 for {B(pct(a['c_hit']))} of new visitors (random: {pct(a['rr'])})."]
        take = "The place suggestions are the strongest part; treat rating and travel-style predictions as hints."
        fig = mini_hits(a["rr"], a["rc"], a["c_hit"])
    else:
        n = len(get_data())
        bullets = [f"The raw file had {B('52,930')} visits; after removing {B('3,722')} repeated entries, {B(format(n, ','))} remain.",
                   "City names were unreliable, so only country and continent are used.",
                   f"2020-2022 holds just {B('about 1.5%')} of the visits, so read those years with care."]
        take = "The numbers are solid at country and continent level - that is the level this app works at."
        fig = mini_kept(n, 52930 - n)
    section("★", "Quick recap", "So, what was on this page?")
    c1, c2 = st.columns([3, 2], vertical_alignment="center")
    with c1:
        st.markdown('<div class="card"><h4>In short</h4><ul>' + "".join(f"<li>{x}</li>" for x in bullets) + f"</ul><p><b>Takeaway:</b> {take}</p></div>", unsafe_allow_html=True)
    with c2:
        with st.container(border=True):
            plot(fig, f"recap_{page}")


PAGE_FN = {"Big Picture": page_big, "Places": page_places, "Visitors": page_visitors, "When to Go": page_when, "Trip Planner": page_planner, "How Accurate?": page_accuracy, "Data Notes": page_data}


# ----------------------------------------------------------------------------- floating AI window
@st.fragment
def assistant(page: str, df: pd.DataFrame, k: dict, sc: pd.DataFrame) -> None:
    """Round button opens a window you can drag by its header and resize from its corner. Questions change with the page."""
    ss = st.session_state
    if ss.get("ai_page") != page:
        ss["ai_page"] = page
        ss.pop("ai_req", None)
    X = {"page": page, "ss": ss, "all": get_data()}
    ids = PAGE_QUESTIONS[page]
    try:
        box = st.container(key="aiwin")
    except TypeError:
        box = st.container()
    with box:
        bullets, tip = page_brief(page, df, k, sc)
        rows = "".join(f'<div class="aib"><em>{i + 1:02d}</em><span>{html.escape(t)}</span></div>' for i, t in enumerate(bullets))
        st.markdown(f'<div class="aihead"><div class="aiico">AI</div><div class="aimeta"><b>Ask the data</b><small>READING / {html.escape(page.upper())}</small></div>'
                    f'<span class="aigrip" title="Drag to move"></span><span class="aix" title="Close"></span></div><div class="aisum">{rows}</div><div class="ainote">{html.escape(tip)}</div>', unsafe_allow_html=True)
        st.markdown('<div class="ainote"><b>Questions for this page</b> - or type your own, and name a country, place, month or travel style.</div>', unsafe_allow_html=True)

        def ask_buttons(chosen):
            for iid in chosen:
                lab = _label(BY_ID[iid], X, df)
                if st.button(lab, key=f"ai_s_{iid}"):
                    ss["ai_req"] = {"q": lab, "id": iid}

        ask_buttons(ids[:6])
        if len(ids) > 6:
            with st.expander("More questions"):
                ask_buttons(ids[6:])
        with st.form("ai_form", clear_on_submit=True):
            txt = st.text_input("Ask about this page", placeholder="e.g. How happy are visitors from India?", label_visibility="collapsed")
            if st.form_submit_button("Ask") and txt.strip():
                ss["ai_req"] = {"q": txt, "id": None}
        req = ss.get("ai_req")
        if req:
            r = answer(req["q"], df, X, req.get("id"))
            ms = "".join(f"<div class='m'>{html.escape(m)}</div>" for m in r["metrics"])
            interp = f"<div class='m'>{html.escape(r['interpretation'])}</div>" if r["interpretation"] else ""
            st.markdown(f'<div class="chat"><div class="you">{html.escape(req["q"])}</div><div class="box"><div class="ans"><b>{html.escape(r["answer"])}</b>{ms}{interp}</div></div></div>', unsafe_allow_html=True)
            if r["table"] is not None:
                st.dataframe(r["table"], hide_index=True, width="stretch")


# ----------------------------------------------------------------------------- shell
def reset_filters(ymin: int, ymax: int) -> None:
    for kk in ("f_con", "f_cty", "f_typ", "f_mod", "f_loc"):
        st.session_state[kk] = []
    st.session_state["f_yr"] = (ymin, ymax)


def main() -> None:
    st.markdown(css(), unsafe_allow_html=True)
    inject_js(AI_JS, "tx-ai-js")
    df_all = get_data()
    ymin, ymax = int(df_all.VisitYear.min()), int(df_all.VisitYear.max())
    h1, h2 = st.columns([2, 9], vertical_alignment="center")
    h1.markdown('<div class="brand"><div class="mark"></div><div><div class="w">TOURISM</div><div class="s">EXPERIENCE ANALYTICS</div></div></div>', unsafe_allow_html=True)
    page = h2.radio("Navigate", PAGES, horizontal=True, label_visibility="collapsed", key="page")
    with st.expander("Filter the data"):
        c = st.columns(3)
        yr = c[0].slider("Years", ymin, ymax, (ymin, ymax), key="f_yr")
        con = c[1].multiselect("Where visitors live (continent)", sorted(df_all.UserContinent.unique()), key="f_con")
        cty = c[2].multiselect("Where visitors live (country)", sorted(df_all.UserCountry.unique()), key="f_cty")
        c = st.columns([2, 2, 2, 1])
        typ = c[0].multiselect("Type of place", sorted(df_all.AttractionType.unique()), key="f_typ")
        mod = c[1].multiselect("Travelling as", MODES, key="f_mod")
        loc = c[2].multiselect("Area visited", sorted(df_all.AttractionLocation.unique()), key="f_loc")
        c[3].button("Reset filters", on_click=reset_filters, args=(ymin, ymax))
    fs = FilterState(yr[0], yr[1], con, cty, typ, mod, loc)
    df = apply_filters(df_all, fs)
    if df.empty:
        st.warning("No visits match these filters. Open 'Filter the data' and press Reset.")
        st.stop()
    k, sc = headline_kpis(df), attraction_scorecard(df)
    if fs.active_count(ymin, ymax):
        st.markdown('<div class="chips">' + "".join(f"<span>{html.escape(c_)}</span>" for c_ in fs.summary()) + "</div>", unsafe_allow_html=True)
    PAGE_FN[page](df, k, sc)
    try:
        recap(page, df, k, sc)
    except Exception:
        st.caption("Recap is not available for this selection.")
    st.markdown('<div class="foot">TOURISM EXPERIENCE ANALYTICS / INDONESIA ATTRACTIONS 2013-2022 / BUILT WITH PYTHON, SCIKIT-LEARN, LIGHTGBM, PLOTLY AND STREAMLIT</div>', unsafe_allow_html=True)
    assistant(page, df, k, sc)


main()