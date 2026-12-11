"""배달의 최적입지 | 쉬운 선택형 UI, 읽기 쉬운 도로 지도."""
from __future__ import annotations
import json
import base64
from pathlib import Path
import numpy as np
import pandas as pd
import folium
from folium.plugins import Fullscreen, MarkerCluster
from folium.features import DivIcon
from shapely.geometry import shape, mapping
from shapely.ops import unary_union
from math import radians, cos, sin, asin, sqrt
import plotly.graph_objects as go
import streamlit as st
from streamlit_folium import st_folium
import engine

ROOT = Path(__file__).resolve().parent
GEO_PATH = ROOT/'data'/'Bmart_6gu_admdong_20260401.geojson'
RADII=[1.5,2.0,2.5,3.0]
GU=['노원구','중랑구','성북구','도봉구','강북구','동대문구']
PALETTE={'기존':'#385a7b','신규':'#e36f35','선택':'#b53727','커버':'#468db7','미커버':'#aeb8c1'}
st.set_page_config(page_title='배달의 최적입지',page_icon='🛵',layout='wide',initial_sidebar_state='collapsed')
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+KR:wght@400;500;600;700;800;900&display=swap');
:root {--mint:#00BFA5;--mintdark:#008D7C;--ink:#18282F;--line:#E4EAEE;--paper:#FFFFFF;--bg:#F6F9FA}
html,body,[class*="css"],button,input,div[data-testid="stMarkdown"] {font-family:'Noto Sans KR',system-ui,sans-serif!important}
[data-testid="stAppViewContainer"] {background:linear-gradient(180deg,#F0FAF8 0,#F6F9FA 270px,#F6F9FA 100%)}
[data-testid="stHeader"] {background:transparent}
.block-container {padding-top:1.35rem;padding-bottom:3rem;max-width:1660px}
h1,h2,h3 {color:var(--ink);font-weight:850;letter-spacing:-.045em}
h3 {font-size:1.23rem!important;margin-top:1rem!important}
.banner {background:#00CFB8;border-radius:27px;padding:20px 30px;margin:0 0 18px;box-shadow:0 11px 28px rgba(0,143,125,.12);position:relative;overflow:hidden}
.banner:after {content:'';position:absolute;right:-65px;top:-110px;width:340px;height:340px;border-radius:50%;border:70px solid rgba(255,255,255,.15);pointer-events:none}
.banner h1 {color:#101E24;font-size:2.28rem;line-height:1.35;letter-spacing:-.06em;margin:0!important;font-weight:900}
.banner p {color:#244D4A;font-size:.97rem;font-weight:600;margin:7px 0 0}
.card {background:#fff;border:1px solid var(--line);border-radius:20px;padding:18px 22px;margin:10px 0 14px;box-shadow:0 3px 12px rgba(12,45,55,.035);line-height:1.9}
/* Rounded, clearly active compact scenario buttons */
.stButton button {border:1px solid #DBE4E8!important;border-radius:14px!important;min-height:43px!important;font-weight:750!important;color:#34454C!important;background:#FFFFFF!important;box-shadow:0 2px 5px rgba(11,43,52,.025)!important;transition:background .14s,border-color .14s,box-shadow .14s!important}
.stButton button:hover {border-color:var(--mint)!important;background:#F0FBF8!important;color:#087D73!important;box-shadow:0 4px 12px rgba(0,155,136,.11)!important}
.stButton button[kind="primary"] {background:var(--mintdark)!important;border-color:var(--mintdark)!important;color:#FFFFFF!important;box-shadow:0 3px 9px rgba(0,145,126,.18)!important}
.stButton button[kind="primary"]:hover {background:#00796D!important}
[data-testid="stMetric"] {background:#FFFFFF;border:1px solid var(--line);border-radius:19px;padding:16px 18px;box-shadow:0 3px 15px rgba(24,65,73,.035)}
[data-testid="stMetricLabel"] {color:#627780}
[data-testid="stMetricValue"] {color:#142D35;font-weight:850}
[data-testid="stTabs"] [data-baseweb="tab-list"] {gap:8px;border:0;background:#FFFFFF;border-radius:18px;padding:7px;box-shadow:0 2px 14px rgba(30,55,68,.055)}
[data-testid="stTabs"] button[role="tab"] {font-size:.95rem;font-weight:800;border-radius:13px;color:#61737C;padding:9px 18px}
[data-testid="stTabs"] button[aria-selected="true"] {background:#E6F9F4;color:#007F70}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] {background:transparent}
[data-testid="stExpander"] {border:1px solid var(--line)!important;background:#FFFFFF!important;border-radius:17px!important;overflow:hidden;box-shadow:0 2px 12px rgba(25,59,70,.03)}
[data-testid="stExpander"] details summary {padding:5px 7px!important;font-weight:750}
/* District names must never be replaced with an ellipsis in a narrow side column. */
[data-testid="stExpander"] .stButton button {min-height:47px!important;padding:7px 5px!important;white-space:normal!important;overflow:visible!important;text-overflow:clip!important;word-break:keep-all!important;line-height:1.36!important;font-size:.86rem!important}
[data-testid="stExpander"] .stButton button p {white-space:normal!important;overflow:visible!important;text-overflow:clip!important;word-break:keep-all!important;line-height:1.36!important}

[data-testid="stDataFrame"] {border:1px solid #E6EDEF;border-radius:15px;overflow:hidden}
[data-testid="stPlotlyChart"] {border:1px solid var(--line);border-radius:18px;background:#fff;overflow:hidden;padding:5px}
[data-testid="stAlert"] {border-radius:16px}
[data-testid="stProgress"] [role="progressbar"] {border-radius:25px}
[data-testid="stVerticalBlock"] {gap:.72rem}
/* Full-width map is white and framed rather than an enormous mint panel */
iframe[title="streamlit_folium.st_folium"] {border:1px solid #E0E8EC;border-radius:20px;box-shadow:0 8px 22px rgba(25,58,67,.075);background:white}
.note {font-size:.87rem;color:#667B82}
[data-testid="stRadio"] [role="radiogroup"] {display:flex;gap:10px;background:#fff;padding:10px 12px;border-radius:18px;border:1px solid #e6edef}
[data-testid="stRadio"] [role="radiogroup"] label {padding:10px 18px;border:1px solid #d9e6e9;border-radius:14px;transition:.12s ease;background:#fff;font-weight:750}
[data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) {background:#e1f8f4;border-color:#00a78d;color:#006d65}
[data-testid="stRadio"] [role="radiogroup"] label [data-testid="stMarkdownContainer"] p {font-weight:750!important}


.brand-topline {display:flex;align-items:center;justify-content:space-between;gap:24px;position:relative;z-index:1}
.brand-logo {height:112px;width:154px;object-fit:cover;object-position:center;border-radius:24px;border:3px solid rgba(255,255,255,.68);box-shadow:0 10px 20px #087a7055}
.brand-pill {display:inline-block;padding:4px 11px;background:#fff;color:#007d70;border-radius:999px;font-weight:900;font-size:12px;letter-spacing:-.015em;margin-bottom:9px}
.analysis-heading {display:flex;align-items:center;gap:9px;margin-top:12px;font-weight:850;color:#142c33}
.analysis-number {display:inline-flex;justify-content:center;align-items:center;width:29px;height:29px;background:#E0F8F1;color:#007F70;border-radius:9px;font-weight:900}
.pmedian-winner {background:#f0fbf7;border:1px solid #96ded2;border-radius:18px;padding:14px 20px;margin:12px 0;color:#11685f;font-weight:750}
[data-testid="stDataFrame"] {box-shadow:0 3px 15px #16445a08;border-radius:16px}
@media(max-width:950px){.banner{padding:22px 23px}.banner h1{font-size:1.65rem}.block-container{padding-left:1rem;padding-right:1rem}}
</style>""",unsafe_allow_html=True)

@st.cache_resource(show_spinner='분석 데이터를 읽는 중…')
def dataset():return engine.load()
@st.cache_data(show_spinner=False)
def geo():return json.loads(GEO_PATH.read_text(encoding='utf-8'))
@st.cache_data(show_spinner='MCLP 최적화 중…')
def run_m(radius,count,detail,limit=15):return engine.solve_mclp(radius,count,detail,ties_limit=limit,seconds=55)
@st.cache_data(show_spinner='CFLP 최적해 TOP 5 계산 중…')
def run_c(radius,count,sc,detail):return engine.solve_cflp(radius,count,sc,detail,top=5,seconds=55)
@st.cache_data(show_spinner=False)
def cand_summary(radius,detail):return engine.candidate_summary(radius,detail)
DS=dataset()
GEO=geo()
GEO_BY_CODE={str(f['properties']['emdcd']):f for f in GEO['features']}
DONG_INDEX={r['dong_id']:i for i,r in enumerate(DS.demand)}
CAND_INDEX_BY_ID={r['cand_id']:i for i,r in enumerate(DS.candidates)}
GU_DONG={g:[i for i,d in enumerate(DS.demand) if d['gu']==g] for g in GU}

@st.cache_data(show_spinner=False)
def districts():
    out={}
    for g in GU:
        parts=[shape(f['geometry']) for f in GEO['features'] if f['properties'].get('sggnm')==g]
        merged=unary_union(parts)
        center=merged.representative_point()
        out[g]={'geometry':mapping(merged),'lat':center.y,'lon':center.x,'bounds':merged.bounds}
    return out
GU_GEOM=districts()

def km_between(a,b,c,d):
    dl=radians(c-a);dp=radians(d-b)
    q=sin(dl/2)**2+cos(radians(a))*cos(radians(c))*sin(dp/2)**2
    return 12742*asin(min(1,sqrt(q)))



def fnum(n,dec=0):return f'{float(n):,.{dec}f}'
def name_combo(combo):return ' · '.join(f"{DS.candidates[int(k)]['gu']} {DS.candidates[int(k)]['dong']}" for k in combo)


@st.cache_data(show_spinner=False)
def mclp_tie_stages(radius, unit='집계구(OA)'):
    # Stage comparison by facility count; the true model uses sets, not ordered facilities.
    result=[]
    for k in (1,2,3):
        opt=engine.solve_mclp(radius,k,unit,ties_limit=12,seconds=20)
        result.append(opt)
    return result

@st.cache_data(show_spinner=False)
def pmedian_lines(radius, combo):
    pop,orders,dc,de=engine.basis(DS,'집계구(OA)')
    combo=tuple(int(x) for x in combo)
    dists=np.concatenate([de,dc[:,list(combo)]],axis=1)
    near=np.argmin(dists,axis=1)
    best=dists[np.arange(len(near)),near]
    valid=best<=radius+1e-9
    sums={}
    for k in np.flatnonzero(valid):
        j=int(near[k]);i=int(DS.oa_dong_ix[k])
        fac=j if j<len(DS.existing) else len(DS.existing)+combo[j-len(DS.existing)]
        key=(i,fac)
        sums[key]=sums.get(key,0)+float(orders[k])
    out=[]
    for (i,facility),q in sums.items():
        dist=(DS.dong_existing[i,facility] if facility<len(DS.existing)
              else DS.dong_candidate[i,facility-len(DS.existing)])
        out.append((i,facility,q,float(dist)))
    return out

def _set_choice(key, option):
    st.session_state[key] = option


def _set_dong(key, demand_i, focus_key=False):
    """Demand and candidate are joined by stable ID, never inferred from map clicks."""
    st.session_state[key] = demand_i
    if focus_key:
        cid = DS.demand[demand_i]['dong_id']
        st.session_state['mfocus_id'] = CAND_INDEX_BY_ID.get(cid)


def buttons(label,opts,key,formatter=None,cols=4):
    """Box-shaped choices use on_click to synchronize state before map rendering."""
    if key not in st.session_state or st.session_state[key] not in opts:
        st.session_state[key]=opts[0]
    st.markdown('**'+label+'**')
    cs=st.columns(min(len(opts),cols))
    for j,option in enumerate(opts):
        text=formatter(option) if formatter else str(option)
        cs[j%len(cs)].button(text,key=f'{key}_{j}',
          type='primary' if st.session_state[key]==option else 'secondary',
          use_container_width=True,on_click=_set_choice,args=(key,option))
    return st.session_state[key]


def gu_dong_picker(key,label='행정동 선택'):
    """Render candidate/demand district controls with unambiguous source ID."""
    st.markdown('**'+label+'**')
    if key not in st.session_state:st.session_state[key]=None if key=='mdong' else 0
    value=st.session_state[key]
    if value is not None:value=int(value)
    for g in GU:
        indices=GU_DONG[g]
        with st.expander(f'📁 {g}  ·  {len(indices)}개 행정동'+('  ·  선택됨' if value in indices else ''),expanded=value in indices):
            cols=st.columns(2)
            for j,i in enumerate(indices):
                d=DS.demand[i]
                cols[j%2].button(d['dong'],key=f'{key}_{i}',
                   type='primary' if value==i else 'secondary',use_container_width=True,
                   on_click=_set_dong,args=(key,i,key=='mdong'))
    return None if st.session_state[key] is None else int(st.session_state[key])


def aggregates(radius,chosen,unit):
    pop,orders,dc,de=engine.basis(DS,unit)
    old=(de<=radius+1e-9).any(axis=1)
    new=(dc[:,list(chosen)]<=radius+1e-9).any(axis=1) if chosen else np.zeros(len(pop),dtype=bool)
    idx=DS.oa_dong_ix if unit=='집계구(OA)' else np.arange(len(DS.demand))
    def add(a):return np.bincount(idx,weights=a,minlength=len(DS.demand))
    total=add(pop); oldpop=add(pop*old); newpop=add(pop*new)
    return pd.DataFrame({'전체':total,'기존':oldpop,'신규':newpop,'추가':add(pop*(~old&new)),
                         '통합':add(pop*(old|new)),'커버율':np.divide(add(pop*(old|new)),total,out=np.zeros_like(total),where=total>0),
                         '신규비율':np.divide(newpop,total,out=np.zeros_like(total),where=total>0)})


def one_candidate_covered(idx,radius,unit):
    pop,orders,dc,de=engine.basis(DS,unit)
    belongs=DS.oa_dong_ix if unit=='집계구(OA)' else np.arange(len(DS.demand))
    part=np.bincount(belongs,weights=pop*(dc[:,idx]<=radius+1e-9),minlength=len(DS.demand))
    total=np.bincount(belongs,weights=pop,minlength=len(DS.demand))
    return np.divide(part,total,out=np.zeros_like(total),where=total>0)


@st.cache_data(show_spinner=False)
def candidate_map_details(radius,unit):
    """All candidate coverage, aggregated from OA-level demand points, prepared once per scenario."""
    pop,orders,dc,de=engine.basis(DS,unit)
    old=(de<=radius+1e-9).any(axis=1)
    group=DS.oa_dong_ix if unit=='집계구(OA)' else np.arange(len(DS.demand))
    total=np.bincount(group,weights=pop,minlength=len(DS.demand))
    by_candidate=[]
    for k,c in enumerate(DS.candidates):
        cov=dc[:,k]<=radius+1e-9
        agg=np.bincount(group,weights=pop*cov,minlength=len(DS.demand))
        ratios=np.divide(agg,total,out=np.zeros_like(total),where=total>0)
        covered=np.flatnonzero(agg>1e-8).tolist()
        by_candidate.append({
            'title':f"{c['gu']} {c['dong']}",
            'count':len(covered),
            'full':int(np.sum(ratios>1-1e-6)),
            'pop':int(round(float(pop[cov].sum()))),
            'extra':int(round(float(pop[cov & ~old].sum()))),
            'overlap':int(round(float(pop[cov & old].sum()))),
            'share':round(float(pop[cov].sum()/max(float(pop.sum()),1)),5),
            'extra_share':round(float(pop[cov & ~old].sum()/max(float(pop.sum()),1)),5),
            'ratios':[round(float(v),5) for v in ratios],
            'covered':[f"{DS.demand[i]['gu']} {DS.demand[i]['dong']} ({ratios[i]:.0%})" for i in covered],
            'uncovered':[f"{d['gu']} {d['dong']}" for i,d in enumerate(DS.demand) if ratios[i]<1e-8]
        })
    return by_candidate


def draw_map(radius,chosen=(),unit='집계구(OA)',view='기존 PPC + 선택 후보지',highlight_dong=None,focus_candidate=None,
             allocations=None,existing_only=False,show_all=False,pmedian_mode=False,emphasize_candidates=None,comparison_color='#DC682F'):
    # Default map is a readable, neutral street map with named roads/districts.
    # OpenStreetMap Standard is an unkeyed street map. The former CartoDB Voyager
    # default produced a large API KEY REQUIRED placeholder on user machines.
    m=folium.Map(location=[37.620,127.039],zoom_start=11,tiles='OpenStreetMap',
                 control_scale=True,prefer_canvas=False)
    folium.TileLayer(tiles='https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}',
      attr='Tiles &copy; Esri',name='Esri 도로 지도',show=False,max_zoom=19).add_to(m)
    folium.TileLayer('CartoDB positron',name='밝은 지도(대체)',show=False).add_to(m)
    all_bounds=[g['bounds'] for g in GU_GEOM.values()]
    m.fit_bounds([[min(b[1] for b in all_bounds),min(b[0] for b in all_bounds)],
                  [max(b[3] for b in all_bounds),max(b[2] for b in all_bounds)]],padding=(15,15))

    if highlight_dong is not None and (view=='기존 PPC만' or focus_candidate is None):
        selected=DS.demand[int(highlight_dong)]
        feat=GEO_BY_CODE.get(str(selected['adm_code']))
        if feat is not None:
            left,bottom,right,top=shape(feat['geometry']).bounds
            m.fit_bounds([[bottom,left],[top,right]],padding=(85,100))

    if focus_candidate is not None:
        spot=DS.candidates[int(focus_candidate)]
        la,lo=float(spot['lat']),float(spot['lon'])
        pad=max(.020, radius/88)
        m.fit_bounds([[la-pad,lo-pad*1.25],[la+pad,lo+pad*1.25]],padding=(25,25))

    emphasize_candidates=set(emphasize_candidates or ())
    active_candidates=tuple([int(focus_candidate)]) if focus_candidate is not None and not pmedian_mode else tuple(chosen)
    if view=='기존 PPC만':active_candidates=()
    arr=aggregates(radius,active_candidates,unit)
    focuscov=one_candidate_covered(focus_candidate,radius,unit) if focus_candidate is not None else None
    layer_refs=[]
    for i,d in enumerate(DS.demand):
        feat=GEO_BY_CODE.get(str(d['adm_code']))
        if feat is None:continue
        a=arr.iloc[i]
        allpop=max(float(a['전체']),1)
        oldratio=float(a['기존'])/allpop
        newratio=float(a['추가'])/allpop  # exclude all previously covered OA demand
        ratio=float(a['커버율'])
        if view=='기존 PPC만':
            covercolor='#008F7A' if oldratio>1e-5 else '#F0F3F5'
            coverratio=oldratio
            boundarycolor='#007561' if oldratio>1e-5 else '#B8C6C9'
        elif view=='신규 증가':
            coverratio=newratio
            covercolor='#F4B400' if newratio>1e-5 else '#F0F3F5'
            boundarycolor='#B87500' if newratio>1e-5 else '#BBC5C8'
        elif view=='선택 후보지 단독':
            coverratio=float(focuscov[i]) if focuscov is not None else 0.0
            covercolor='#F7B500' if coverratio>1e-5 else '#F0F3F5'
            boundarycolor='#B36B00' if coverratio>1e-5 else '#BBC5C8'
        else:
            # A dong polygon cannot reproduce exact OA footprint; use category
            # highlighting: newly reached = yellow; previously reached = mint.
            coverratio=ratio
            covercolor='#F4B400' if newratio>1e-5 else ('#00A991' if oldratio>1e-5 else '#F0F3F5')
            boundarycolor='#C47600' if newratio>1e-5 else ('#00836D' if oldratio>1e-5 else '#BBC5C8')
        opa=(.42 + .32*min(1.,coverratio)) if coverratio>1e-5 else .018
        line_width=3.7 if coverratio>1e-5 else 1.05
        is_focus=(highlight_dong==i)
        if is_focus:
            boundarycolor='#0E2237';line_width=6.0;opa=max(opa,.48)
        if pmedian_mode:
            covercolor='#EDF2F5';opa=.045;boundarycolor='#869FB4';line_width=1.4
        tool=(f"<b>{d['gu']} {d['dong']}</b><br>전체 {float(a['전체']):,.0f}명"
              f"<br>기존 커버 {float(a['기존']):,.0f}명 ({oldratio:.1%})"
              f"<br>신규 순수 추가 {float(a['추가']):,.0f}명 ({newratio:.1%})"
              f"<br>총 커버율 {ratio:.1%}")
        if focuscov is not None:tool+=f'<br>선택 후보지 단독 커버율 {focuscov[i]:.1%}'
        geo_layer=folium.GeoJson(feat,name=f"{d['gu']} {d['dong']}",
          style_function=lambda f,fill=covercolor,opa=opa,edge=boundarycolor,line_width=line_width:{'color':edge,'weight':line_width,'opacity':.95,'fillColor':fill,'fillOpacity':opa},
          highlight_function=lambda f:{'color':'#20364B','weight':4.6,'fillOpacity':.69},
          tooltip=folium.Tooltip(tool,sticky=True),popup=folium.Popup(tool,max_width=330)).add_to(m)
        layer_refs.append(geo_layer.get_name())
    # Draw genuine merged gu borders with visible names, instead of dozens of
    # indistinguishable thin dong outlines. Each gu shape comes from the GeoJSON.
    for g,v in GU_GEOM.items():
        boundary={'type':'Feature','properties':{'name':g},'geometry':v['geometry']}
        folium.GeoJson(boundary,name=f'자치구 경계 · {g}',
          style_function=lambda f:{'color':'#253b56','weight':5.0,'opacity':1,'fillOpacity':0},
          control=False,interactive=False).add_to(m)
        folium.Marker([v['lat'],v['lon']],
          icon=DivIcon(html=f'<div style="pointer-events:none;white-space:nowrap;transform:translate(-50%,-50%);color:#1c3854;font-size:15px;font-weight:900;text-shadow:-2px -2px 2px white,2px 2px 2px white,-2px 2px 2px white,2px -2px 2px white">{g}</div>'),
          interactive=False).add_to(m)
    # Distinctive emoji-based facility markers (no demand centroids).
    m.get_root().header.add_child(folium.Element("""<style>
    .bm-pin {position:relative;display:flex;align-items:center;justify-content:center;height:26px;min-width:26px;padding:0 3px;border-radius:11px;
      background:white;border:2px solid #B8CBD0;box-shadow:0 2px 7px #142d4045;font:700 16px/1 'Noto Sans KR',sans-serif}
    .bm-pin.bm-active {border-color:#E35731;background:#FFF3E9;box-shadow:0 0 0 4px #f28b4f66}
    .bm-pin.bm-selected {border-color:#00A58E;background:#E9FAF3;font-size:19px;min-width:31px;height:31px}
    .bm-pin.bm-contrast {border-color:#E36D27;background:#FFF0D9;font-size:22px;min-width:35px;height:35px;
       box-shadow:0 0 0 4px rgba(233,103,38,.24),0 4px 12px #0004}
    .bm-pin-label {position:absolute;top:32px;left:-9px;min-width:52px;text-align:center;background:white;color:#12675f;border:1px solid #95d0c8;border-radius:7px;padding:2px 4px;font:800 10px/1.3 'Noto Sans KR',sans-serif;white-space:nowrap;box-shadow:0 2px 5px #0002}
    .bm-existing {height:31px;min-width:31px;border-radius:11px;background:#fff;border:2px solid #264D6C;
       display:flex;align-items:center;justify-content:center;font-size:21px;box-shadow:0 2px 8px #28415a55}
    </style>"""))
    for p in DS.existing:
        icon=DivIcon(icon_size=(31,31),icon_anchor=(16,17),html='<div class="bm-existing" title="기존 B마트 PPC">🏬</div>')
        folium.Marker([float(p['lat']),float(p['lon'])],icon=icon,
          tooltip=f"🏬 기존 B마트 · {p['name']}",popup=folium.Popup(f"<b>🏬 기존 B마트 PPC · {p['name']}</b><br>일 처리 용량 {p['capacity_per_day']}건",max_width=260)).add_to(m)
    candidate_layer_refs={}
    if not existing_only and view != '기존 PPC만':
        chosen_set=set(int(x) for x in chosen)
        all_cluster=MarkerCluster(name='전체 신규 후보지 탐색',options={'maxClusterRadius':42,'disableClusteringAtZoom':14,'spiderfyOnMaxZoom':True}).add_to(m) if show_all else None
        for k,c in enumerate(DS.candidates):
            if view=='선택 후보지 단독' and focus_candidate is not None and not show_all and k!=focus_candidate:continue
            if not show_all and (k not in chosen_set and k!=focus_candidate or (focus_candidate is not None and k!=focus_candidate)):continue
            selected=k in chosen_set and (focus_candidate is None or k==focus_candidate);focus=k==focus_candidate
            contrast=k in emphasize_candidates
            classes='bm-pin'+(' bm-selected' if selected else '')+(' bm-active' if focus else '')+(' bm-contrast' if contrast else '')
            marker_html=f'<div class="{classes}" title="신규 후보지 · {c["gu"]} {c["dong"]}">{"🛵" if selected or focus or contrast else "B"}{"<span class=bm-pin-label>선정</span>" if selected or focus or contrast else ""}</div>'
            mark=folium.Marker([float(c['lat']),float(c['lon'])],icon=DivIcon(icon_size=(36,36),icon_anchor=(18,18),html=marker_html),
                 tooltip=f"신규 후보지 · {c['gu']} {c['dong']}").add_to(m if (selected or focus or contrast or not show_all) else all_cluster)
            candidate_layer_refs[k]=mark.get_name()
            if focus:
                folium.Circle([float(c['lat']),float(c['lon'])],radius=radius*1000,
                   color=comparison_color if pmedian_mode and contrast else '#DD673C',weight=2.4 if pmedian_mode and contrast else 1.5,fill=False,opacity=.8 if pmedian_mode else .5,
                   tooltip=f'{c["dong"]} · 직선 반경 {radius:g}km').add_to(m)
    if allocations:
        # All lines are straight connection illustrations; no road routing is inferred.
        rows=sorted(allocations,key=lambda r:-r[2])
        for i,j,q,dist in rows[:110 if pmedian_mode else 90]:
            idx=int(j); new=idx>=len(DS.existing)
            if pmedian_mode and not new:continue  # main comparison is about tied new facilities
            loc=DS.existing[idx] if not new else DS.candidates[idx-len(DS.existing)]
            d=DS.demand[int(i)]
            strong=not pmedian_mode or idx-len(DS.existing) in emphasize_candidates
            folium.PolyLine([(float(loc['lat']),float(loc['lon'])),(float(d['lat']),float(d['lon']))],
               color=comparison_color if new else '#46728E',
               weight=max(3.2,min(6.5,2.6+q/65)) if pmedian_mode else max(1.5,min(4,1+q/90)),
               opacity=.87 if strong else .43,
               tooltip=f"{loc.get('name',loc.get('dong'))} → {d['dong']} · {q:.1f}건/일 · {dist:.2f}km").add_to(m)
    # Compact, explicit legend; no reference to unrelated global optimal combination.
    if pmedian_mode:
        legend='<b>p-median 거리 비교</b><br>🛵 동률 후보지 &nbsp; 🏬 기존 PPC<br><span style="color:'+comparison_color+';font-weight:900">━━━━</span> 수요지까지의 직선거리'
    elif view=='기존 PPC만':
        legend='<b>기존 PPC 커버</b><br><span style="color:#00A991">■</span> 기존 커버 &nbsp; <span style="color:#CCD4DB">■</span> 미커버'
    elif view=='선택 후보지 단독':
        legend='<b>선택 후보지 단독 커버</b><br><span style="color:#F4B400">■</span> 해당 후보지 커버 &nbsp; <span style="color:#CCD4DB">■</span> 미커버'
    else:
        legend='<b>기존 PPC + 선택 후보지</b><br><span style="color:#00A991">■</span> 기존 PPC 커버<br><span style="color:#F4B400">■</span> 선택 후보지의 신규 추가 커버'
    m.get_root().html.add_child(folium.Element('<div class="bmart-map-legend" style="position:fixed;left:14px;bottom:22px;z-index:9999;background:#fff;border-radius:14px;border:1px solid #dce6eb;padding:10px 13px;font-size:12px;box-shadow:0 3px 11px #0002;line-height:1.9">'+legend+'</div>'))

    # The right-bottom card is INSIDE the leaflet map. Build the same numbers used
    # for the left Streamlit report; no double counting across existing PPCs.
    pop,orders,dc,de=engine.basis(DS,unit)
    ids=DS.oa_dong_ix if unit=='집계구(OA)' else np.arange(len(DS.demand))
    oldmask=(de<=radius+1e-9).any(axis=1)
    oldpop_by_dong=np.bincount(ids,weights=pop*oldmask,minlength=len(DS.demand))
    total_by_dong=np.bincount(ids,weights=pop,minlength=len(DS.demand))
    all_old=float(np.sum(pop*oldmask))
    focus_data={}
    if focus_candidate is not None:
        focus_data=candidate_map_details(radius,unit)[int(focus_candidate)]
    local_data=[]
    for i,d in enumerate(DS.demand):
        total=float(total_by_dong[i]); old=float(oldpop_by_dong[i]); belongs=(ids==i)
        newmask=(dc[:,int(focus_candidate)]<=radius+1e-9) if focus_candidate is not None else np.zeros(len(pop),dtype=bool)
        raw=float(np.sum(pop[belongs & newmask])); overlap=float(np.sum(pop[belongs & newmask & oldmask]))
        extra=max(raw-overlap,0.)
        local_data.append({'title':f"{d['gu']} {d['dong']}",'total':round(total),'old':round(old),'raw':round(raw),
                           'overlap':round(overlap),'extra':round(extra),'combined':round(old+extra),
                           'old_rate':round(old/max(total,1),6),'combined_rate':round((old+extra)/max(total,1),6)})
    overall_local=[{'extra':round(float(a['추가'])),'combined':round(float(a['통합'])),'rate':round(float(a['커버율']),5)} for _,a in arr.iterrows()]
    initial_dong=('null' if highlight_dong is None else str(int(highlight_dong)))
    initial_candidate=('null' if focus_candidate is None else str(int(focus_candidate)))
    candidate_layers='{' + ','.join(f'{json.dumps(str(k))}:{v}' for k,v in candidate_layer_refs.items()) + '}'
    area_layers='[' + ','.join(layer_refs) + ']'
    candidate_coords=json.dumps([[float(c['lat']),float(c['lon'])] for c in DS.candidates])
    selected_combo_label=name_combo(chosen) if chosen else '선정된 신규 PPC 없음'
    script=r"""
    (function(){
      const map=__MAP__,areas=__AREAS__,markers=__MARKERS__,data=__DATA__,local=__LOCAL__,coords=__COORDS__;
      const radius=__RADIUS__,mode=__MODE__,overall=__OVERALL__,comboName=__COMBONAME__,allCombo=__ALLCOMBO__; 
      let chosen=__CAND__,dong=__DONG__,serviceCircle=null;
      const ctl=L.control({position:'bottomright'});
      ctl.onAdd=function(){const e=L.DomUtil.create('div','bmart-detail-panel');
        e.style.cssText='width:320px;max-width:43vw;max-height:360px;overflow:auto;padding:15px;border:2px solid #218f83;border-radius:17px;background:rgba(255,255,255,.99);color:#233844;box-shadow:0 5px 22px #0004;font:13px/1.55 Noto Sans KR,Arial,sans-serif';
        L.DomEvent.disableClickPropagation(e);L.DomEvent.disableScrollPropagation(e);return e;};
      ctl.addTo(map);const panel=ctl.getContainer();
      const fmt=n=>Number(n||0).toLocaleString('ko-KR');
      function box(label,value,bg='#f0f5f6'){return '<div style="background:'+bg+';padding:7px 9px;border-radius:10px"><div style="font-size:11px;color:#536772">'+label+'</div><b style="font-size:17px">'+value+'</b></div>';}
      function redraw(){
        if(serviceCircle){map.removeLayer(serviceCircle);serviceCircle=null;}
        let candidate=chosen!==null&&chosen!==undefined?data[chosen]:null;
        areas.forEach((area,i)=>{
          let color='#eef1f3',border='#b5c0c8',weight=1.3,alpha=.08;
          if(mode==='기존 PPC만'){
             if(local[i].old>0){color='#00A991';border='#08715f';weight=3.2;alpha=.48;}
          }else if(candidate){
             const r=candidate.ratios[i]||0;
             const inc=local[i].extra>0;
             if(mode==='선택 후보지 단독'){
                 if(r>0){color='#F4B400';border='#9e5900';weight=3.8;alpha=.45+.25*r;}
             }else{
                 if(inc){color='#F4B400';border='#9e5900';weight=3.8;alpha=.48;}
                 else if(local[i].old>0){color='#00A991';border='#08715f';weight=3.4;alpha=.52;}
             }
          }else if(allCombo && overall[i].extra>0 && mode!=='기존 PPC만'){color='#F4B400';border='#9e5900';weight=3.8;alpha=.48;}
          else if(local[i].old>0){color='#00A991';border='#08715f';weight=3.2;alpha=.45;}
          if(dong===i){border='#111f36';weight=6;alpha=Math.max(alpha,.35);}
          area.setStyle({fillColor:color,fillOpacity:alpha,color:border,weight:weight,opacity:1});
        });
        if(candidate && mode!=='기존 PPC만'){
           serviceCircle=L.circle(coords[chosen],{radius:radius,color:'#c37912',weight:2.5,fill:false,dashArray:'6 5',interactive:false}).addTo(map);
        }
        let html='';
        if(candidate&&mode!=='기존 PPC만'){
          html='<div style="font-weight:900;font-size:15px">🛵 '+candidate.title+'</div>'+
            '<div style="color:#67767b;font-size:11px;margin:3px 0 9px">직선 배송 반경 '+(radius/1000).toFixed(1)+'km · '+(mode==='선택 후보지 단독'?'단독 커버':'기존 대비 커버')+'</div>'+
            '<div style="display:grid;grid-template-columns:1fr 1fr;gap:6px">'+
             box('커버 행정동',fmt(candidate.count)+'개')+box('단독 커버 인구',fmt(candidate.pop)+'명')+
             box('기존 PPC 중복 인구',fmt(candidate.overlap)+'명','#fff1e4')+
             box('중복 제거 후 추가 인구',fmt(candidate.extra)+'명','#fff2c2')+'</div>';
        }else if(allCombo && mode!=='기존 PPC만'){
          html='<div style="font-weight:900;font-size:15px">🏬 기존 PPC + 최적화 신규 조합</div>'+
            '<div style="font-size:11px;color:#647985;margin:4px 0">'+comboName+'</div>'+
            '<div style="display:grid;grid-template-columns:1fr 1fr;gap:6px">'+box('기존 커버 인구',fmt(__OLD__)+'명','#e9f9f5')+
            box('신규 추가 인구',fmt(__COMBO_EXTRA__)+'명','#fff2c2')+'</div>';
        }else{
          html='<div style="font-weight:900;font-size:15px">🏬 기존 PPC 10곳</div>'+
            '<div style="color:#637781;font-size:11px;margin:4px 0">직선 배송 반경 '+(radius/1000).toFixed(1)+'km</div>'+
            '<div style="margin-top:8px">'+box('연구지역 기존 커버 인구',fmt(__OLD__)+'명','#e9f9f5')+'</div>';
        }
        if(dong!==null&&dong!==undefined&&local[dong]){
          const d=local[dong];const comp=((candidate||allCombo)&&mode!=='기존 PPC만');
          html+='<div style="border-top:1px solid #d6e3e5;margin:10px 0 8px;padding-top:9px"><b style="font-size:14px">🏘️ 선택 행정동 · '+d.title+'</b></div>'+
            '<div style="display:grid;grid-template-columns:1fr 1fr;gap:6px">'+
              box('행정동 전체 인구',fmt(d.total)+'명')+box('기존 커버 인구',fmt(d.old)+'명','#e9f9f5')+
              (comp?box(candidate?'후보지 단독 커버':'해당 동 추가 커버',fmt(candidate?d.raw:overall[dong].extra)+'명','#fff8df')+box('중복 제거 추가 인구',fmt(candidate?d.extra:overall[dong].extra)+'명','#fff2c2'):'')+'</div>'+
            '<div style="margin-top:7px;font-size:12px"><b>선택 동 커버율:</b> '+(100*(comp?(candidate?d.combined_rate:overall[dong].rate):d.old_rate)).toFixed(1)+'%</div>';
        }
        panel.innerHTML=html+'<div style="font-size:10px;color:#77898d;margin-top:8px">집계구 대표점과 인구 가중치 기반 추정치. 행정동 전체 배송 가능을 의미하지 않음.</div>';
      }
      Object.entries(markers).forEach(([id,mark])=>mark.on('click',()=>{chosen=Number(id);redraw();}));
      areas.forEach((layer,i)=>layer.on('click',()=>{dong=i;redraw();}));
      redraw();
    })();
    """
    script=(script.replace('__MAP__',m.get_name()).replace('__AREAS__',area_layers)
                  .replace('__MARKERS__',candidate_layers).replace('__DATA__',json.dumps(candidate_map_details(radius,unit),ensure_ascii=False))
                  .replace('__LOCAL__',json.dumps(local_data,ensure_ascii=False)).replace('__COORDS__',candidate_coords)
                  .replace('__MODE__',json.dumps(view,ensure_ascii=False)).replace('__RADIUS__',str(radius*1000))
                  .replace('__OVERALL__',json.dumps(overall_local,ensure_ascii=False)).replace('__COMBONAME__',json.dumps(selected_combo_label,ensure_ascii=False))
                  .replace('__ALLCOMBO__',str(view=='최적화 조합 전체').lower()).replace('__COMBO_EXTRA__',str(round(float(arr['추가'].sum()))))
                  .replace('__CAND__',initial_candidate).replace('__DONG__',initial_dong)
                  .replace('__OLD__',str(round(all_old))))
    if not pmedian_mode:
        m.get_root().script.add_child(folium.Element(script))
    folium.LayerControl(collapsed=True,position='topright').add_to(m)
    Fullscreen(position='topleft').add_to(m)
    return m


def map_display(m,key,allow_candidate_click=False):
    st_folium(m,height=650,width=None,returned_objects=[],key=key)
    st.caption('커버 인구는 집계구별 수요 대표점으로 계산하였습니다. 행정동 색상은 공간 분포를 요약한 것으로, 해당 행정동의 모든 주소가 배송 가능하다는 뜻은 아닙니다.')


def formulas(which):
    if which=='MCLP':
        st.latex(r'\max \sum_i h_i z_i')
        st.latex(r'z_i\le e_i+\sum_j a_{ij}x_j,\quad\sum_j x_j=p,\quad x_j,z_i\in\{0,1\}')
        st.caption('기존 PPC의 커버 인구는 중복 합산하지 않으며, 집계구별 인구 가중치를 적용하였습니다.')
    elif which=='p-median':
        st.latex(r'\min \sum_i\sum_j h_i d_{ij}y_{ij}')
        st.caption('MCLP 동률 최적 조합을 대상으로 주문량 가중 직선거리를 비교하였습니다.')
    else:
        st.latex(r'\max Z=\sum_i\sum_j h_i m^{net}y_{ij}-\sum_{j\in J_N}f_jx_j')
        st.latex(r'\sum_j y_{ij}\le1,\quad y_{ij}\le a_{ij}x_j,\quad \sum_i h_i y_{ij}\le v_jx_j')
        st.latex(r'\sum_{j\in J_N}x_j=p,\quad x_j\in\{0,1\},\quad0\le y_{ij}\le1')
        st.caption('기존 PPC 운영을 유지하고 미처리 수요를 허용하였습니다. 커버리지 하한을 적용하지 않았으며, 배송비가 반영된 순공헌이익을 사용하였습니다.')


def rank_mclp(radius,count,unit):
    r=run_m(radius,count,unit)
    if not r['solutions']:st.error('현재 시나리오 최적해를 찾지 못했어.');return None
    if r.get('warning'):st.warning(r['warning'])
    if not r['tie_complete']:st.warning('동률 최적해 탐색의 표시 상한에 도달하였습니다. 아래 목록은 전체 동률 조합이 아닐 수 있습니다.')
    return r

_brand_file=ROOT/'assets'/'bmart_user_reference.png'
_brand_src=('data:image/png;base64,'+base64.b64encode(_brand_file.read_bytes()).decode('ascii')) if _brand_file.exists() else ''
_brand_art=(f'<img class="brand-logo" src="{_brand_src}" alt="사용자가 제공한 B마트 디자인 참고 이미지" />' if _brand_src else '🛵')
st.markdown(f'<div class="banner"><div class="brand-topline"><div><span class="brand-pill">B MART · LOCATION INTELLIGENCE</span><h1>배달의 최적입지</h1><p>B마트 도심형 물류센터 · 입지 최적화 및 경제성 비교</p></div>{_brand_art}</div></div>',unsafe_allow_html=True)
st.caption(f"연구 지역 6개 구  ·  행정동 {len(DS.demand)}개  ·  집계구 {len(DS.oa):,}개  ·  신규 후보지 {len(DS.candidates)}곳  ·  기존 PPC {len(DS.existing)}곳")
NAV_OPTIONS=['① MCLP · 커버리지','② p-median · 동률 비교','③ CFLP · 수익성','④ 최적화 모형·솔버','⑤ 데이터·분석 자료']
VIEW=st.radio('분석 메뉴', NAV_OPTIONS, horizontal=True, key='active_view', label_visibility='collapsed')

if VIEW == '① MCLP · 커버리지':
    r=buttons('배송 반경 선택',[1.5,2.,2.5,3.],'mr',lambda x:f'{x:g} km')
    n=buttons('신규 설치 수 선택',[1,2,3],'mn',lambda x:f'{x}곳')
    unit='집계구(OA)'
    res=rank_mclp(r,n,unit)
    if res:
        solutions=res['solutions']
        best=solutions[0]
        aa,bb,cc=st.columns(3)
        aa.metric('현재 최적 조합의 커버율',f"{best['population_rate']:.2%}")
        bb.metric('기존 대비 추가 커버 인구',f"{best['increment']:,.0f}명")
        cc.metric('동률 최적 조합',f"{len(solutions)}개"+(' 이상' if not res['tie_complete'] else ''))
        st.markdown('### MCLP 최적 조합 및 동률')
        ranking=pd.DataFrame([{'순위':'공동 1위' if i>0 else '1위','최적 조합':name_combo(s['candidates']),
           '추가 커버 인구':fnum(s['increment'])+'명','총 커버율':f"{s['population_rate']:.2%}",
           '수요 가중 거리':fnum(s['distance_weighted'],1)+' 주문·km/일'} for i,s in enumerate(solutions[:15])])
        st.dataframe(ranking,hide_index=True,use_container_width=True)
        # Single-site ranking is distinct from globally optimal 1~3-site combinations.
        summary=cand_summary(r,unit)
        third=summary[min(2,len(summary)-1)]['신규 추가 인구']
        top_single=[x for x in summary if x['신규 추가 인구']>=third-1e-6]
        st.markdown('#### 개별 후보지 TOP 3 · 공동 순위 포함')
        st.dataframe(pd.DataFrame([{'개별 순위':1+sum(y['신규 추가 인구']>x['신규 추가 인구']+1e-6 for y in summary),
           '후보지':x['자치구']+' '+x['행정동'],
           '커버 행정동 수':x['커버 수요지 수'],
           '단독 신규 추가 커버 인구':fnum(x['신규 추가 인구'])+'명'} for x in top_single]),hide_index=True,use_container_width=True)
        if len(top_single)>=2:
            first,second=top_single[:2]
            st.markdown('<div class="card"><b>분석 결과 해석</b><br>'
              f'개별 후보지의 순위는 단일 신규 PPC 설치에 따른 <b>기존 PPC 대비 추가 커버 인구</b>를 기준으로 산정하였다. '
              f'1위 후보지({first["자치구"]} {first["행정동"]})의 추가 커버 인구는 {first["신규 추가 인구"]:,.0f}명이고, '
              f'2위 후보지({second["자치구"]} {second["행정동"]})는 {second["신규 추가 인구"]:,.0f}명이다. '
              '커버 행정동 수가 더 많더라도 행정동별 인구 규모와 기존 PPC 커버 지역과의 중복 정도에 따라 추가 커버 인구가 적을 수 있으므로 순위가 낮아질 수 있다. '
              '개별 후보지의 순위는 복수 거점을 동시에 설치한 MCLP 최적 조합과 구별하여 해석한다.</div>',unsafe_allow_html=True)
        sol_i=buttons('지도에 표시할 동률 조합',list(range(min(len(solutions),6))),'msol',lambda i:f'동률 {i+1}')
        chosen=solutions[sol_i]['candidates']
        info_col,map_col,pick_col=st.columns([1.02,2.65,1.20],gap='medium')
        with pick_col:
            st.markdown('#### 지도 선택')
            layer=buttons('표시 모드',['기존 PPC + 선택 후보지','기존 PPC만','선택 후보지 단독'],'mlayer',cols=1)
            selected_dong=gu_dong_picker('mdong','자치구별 행정동 선택')
            focus=st.session_state.get('mfocus_id')
            if selected_dong is not None and focus is None:
                focus=CAND_INDEX_BY_ID.get(DS.demand[selected_dong]['dong_id'])
                st.session_state['mfocus_id']=focus
            if focus is not None:
                c=DS.candidates[int(focus)]
                st.caption(f"선택 후보지: {c['gu']} {c['dong']}")
                st.button('선택 초기화',key='mclear',on_click=lambda:st.session_state.update({'mfocus_id':None,'mdong':None}))
            with st.expander('목적함수·제약조건'):formulas('MCLP')
        with info_col:
            st.markdown('#### 커버리지 핵심 정보')
            if selected_dong is not None:
                d=DS.demand[selected_dong]
                local=aggregates(r,[int(focus)] if focus is not None and layer!='기존 PPC만' else [],unit).iloc[selected_dong]
                st.markdown(f"**{d['gu']} {d['dong']}**")
                st.metric('행정동 총인구',f"{local['전체']:,.0f}명")
                st.metric('기존 PPC 커버 인구',f"{local['기존']:,.0f}명")
                if focus is not None and layer!='기존 PPC만':
                    st.metric('선택 후보지 단독 커버 인구',f"{local['신규']:,.0f}명")
                    st.metric('기존 중복 제거 후 추가 인구',f"{local['추가']:,.0f}명")
                    st.metric('기존 + 선택 후보지 커버율',f"{local['커버율']:.1%}")
                else:
                    st.metric('기존 PPC 커버율',f"{(local['기존']/max(local['전체'],1)):.1%}")
            else:
                st.info('오른쪽에서 행정동을 선택하면 선택 지역의 커버 인구·중복 제거 수치가 표시됩니다.')
            if focus is not None and layer!='기존 PPC만':
                d=candidate_map_details(r,unit)[int(focus)]
                st.markdown('#### 선택 후보지 전체 효과')
                st.metric('커버 행정동 수',f"{d['count']}개")
                st.metric('단독 커버 인구',f"{d['pop']:,}명")
                st.metric('기존 PPC 중복 인구',f"{d['overlap']:,}명")
                st.metric('중복 제거 추가 인구',f"{d['extra']:,}명")
        with map_col:
            st.markdown('#### 선택 행정동의 서비스 커버 지도')
            show_all=st.checkbox('전체 신규 후보지 지도에 표시',value=False,key='mall')
            displayed_focus=None if layer=='기존 PPC만' else focus
            map_display(draw_map(r,chosen,unit,view=layer,
                 highlight_dong=selected_dong,focus_candidate=displayed_focus,show_all=show_all),
                 f'mmap-v9-{r}-{n}-{tuple(chosen)}-{displayed_focus}-{selected_dong}-{layer}-{show_all}',allow_candidate_click=True)
        st.markdown('### 거리 민감도별 최적 커버율 비교')
        if st.button('현재 설치 수로 4개 거리 시나리오 비교',key='mcompare'):
            all_rows=[]
            for rr in RADII:
                ss=run_m(rr,n,unit,limit=5)
                if ss['solutions']:
                    s=ss['solutions'][0]
                    all_rows.append({'거리':f'{rr:g}km','추가 커버 인구':round(s['increment']),
                                     '총 커버율':f"{s['population_rate']:.2%}",
                                     '최적 조합':name_combo(s['candidates']),
                                     '표시된 동률 조합 수':len(ss['solutions'])})
            st.dataframe(pd.DataFrame(all_rows),hide_index=True,use_container_width=True)

if VIEW == '② p-median · 동률 비교':
    st.markdown('### MCLP 동률 조합의 배송거리 검증')
    pr=buttons('분석 배송 반경',RADII,'pr',lambda x:f'{x:g} km')
    st.markdown('#### 1 · MCLP 단계별 최적 조합 및 동률 발생 현황')
    stages=mclp_tie_stages(pr)
    stage_rows=[]
    for k,opt in enumerate(stages,1):
        if not opt['solutions']:
            stage_rows.append({'신규 설치':'%d곳'%k,'MCLP 최적 조합':'최적해 미확인','추가 커버 인구':'—', '동률 여부':'미확인','동률 조합 수':'—'})
            continue
        ss=opt['solutions'];status=('동률' if len(ss)>1 else '동률 없음')
        if not opt['tie_complete']:status+=' · 추가 가능'
        stage_rows.append({'신규 설치':f'{k}곳',
           'MCLP 최적 조합':name_combo(ss[0]['candidates']),
           '추가 커버 인구':f"{ss[0]['increment']:,.0f}명",
           '동률 여부':status,'동률 조합 수':f'{len(ss)}개'+(' 이상' if not opt['tie_complete'] else '')})
    st.dataframe(pd.DataFrame(stage_rows),hide_index=True,use_container_width=True)
    st.markdown('#### 2 · 동률을 비교할 설치 단계 선택')
    pn=buttons('신규 PPC 설치 수',[1,2,3],'pn',lambda x:f'{x}곳',cols=3)
    pres=stages[pn-1]
    if not pres['solutions']:
        st.error('해당 조건에서 MCLP 결과를 확인하지 못했습니다.')
    else:
        sols=sorted(pres['solutions'],key=lambda s:s['distance_weighted'])
        if not pres['tie_complete']:
            st.warning('동률 조합 탐색 상한에 도달하여 표시된 조합이 전체 동률 집합은 아닐 수 있습니다. 순위는 확인된 조합에 한정됩니다.')
        stage_label=f'신규 {pn}곳 · 직선거리 {pr:g}km'
        if len(sols)==1:
            st.info(f'{stage_label}: 확인된 MCLP 최적 조합은 1개이므로 p-median 동률 비교 대상이 없습니다.')
        else:
            st.markdown(f'<div class="pmedian-winner">🏆 {stage_label} · 수요 가중 총거리가 가장 짧은 조합: {name_combo(sols[0]["candidates"])} · {sols[0]["distance_weighted"]:,.1f} 주문·km/일</div>',unsafe_allow_html=True)
        st.markdown('#### 3 · p-median 비교 결과 · 전체 조합 한눈에')
        results=[]
        for i,sol in enumerate(sols):
            parts=[DS.candidates[int(x)] for x in sol['candidates']]
            entry={'거리 순위':f'{i+1}위',
                  'MCLP 추가 커버 인구':f"{sol['increment']:,.0f}명",
                  '수요 가중 총 배송거리':f"{sol['distance_weighted']:,.2f} 주문·km/일",
                  '평균 배송거리':f"{sol['mean_km']:.3f} km",
                  '1번째 신규 입지':f"{parts[0]['gu']} {parts[0]['dong']}"}
            if pn>=2:entry['2번째 신규 입지']=f"{parts[1]['gu']} {parts[1]['dong']}"
            if pn>=3:entry['3번째 신규 입지']=f"{parts[2]['gu']} {parts[2]['dong']}"
            entry['1위 대비 거리 차이']=f"+{(sol['distance_weighted']-sols[0]['distance_weighted']):,.2f} 주문·km/일"
            results.append(entry)
        st.dataframe(pd.DataFrame(results),hide_index=True,use_container_width=True)
        if len(sols)>1:
            st.markdown(f'<div class="card"><b>분석 결과</b><br>동일한 MCLP 최대 커버 인구를 확보한 {len(sols)}개 조합을 대상으로 수요 가중 총 배송거리를 비교하였다. '
              f'거리 기준 1위는 <b>{name_combo(sols[0]["candidates"])}</b>이며, 2위 조합보다 '
              f'<b>{sols[1]["distance_weighted"]-sols[0]["distance_weighted"]:,.2f} 주문·km/일</b> 낮다. '
              '거리는 집계구별 대표 좌표와 시설 사이의 직선거리를 사용하였으며 실제 도로 운행거리를 의미하지 않는다.</div>',unsafe_allow_html=True)
        st.markdown('#### 4 · 동률 후보지 및 배송 연결선 비교 지도')
        common=set(sols[0]['candidates'])
        for sol in sols[1:]:common &= set(sol['candidates'])
        differing=set().union(*(set(sol['candidates']) for sol in sols))-common
        if len(sols)>1:
            diff_names=' / '.join(f"{DS.candidates[x]['gu']} {DS.candidates[x]['dong']}" for x in sorted(differing))
            st.markdown(f'**동률 비교 대상 신규 후보지:** {diff_names if diff_names else "같은 후보지 조합"}')
        map_colors=['#E4662D','#1565A6','#7E57C2','#A66D00','#138C78','#B0445A']
        # All tied solutions are visible together, without navigating one by one.
        for begin in range(0,min(len(sols),6),2):
            cols=st.columns(2,gap='large')
            for side in range(2):
                ix=begin+side
                if ix>=min(len(sols),6):continue
                sol=sols[ix];combo=sol['candidates']
                color=map_colors[ix%len(map_colors)]
                with cols[side]:
                    st.markdown(f'<div class="card"><b style="color:{color};font-size:16px">{ix+1}위 조합</b><br><b>{name_combo(combo)}</b><br>'
                        f'수요 가중 총거리 <b>{sol["distance_weighted"]:,.1f} 주문·km/일</b><br>'
                        f'평균 배송거리 <b>{sol["mean_km"]:.3f} km</b></div>',unsafe_allow_html=True)
                    routes=pmedian_lines(pr,combo)
                    chart=draw_map(pr,combo,'집계구(OA)',allocations=routes,
                                   pmedian_mode=True,emphasize_candidates=differing,comparison_color=color)
                    st.components.v1.html(chart._repr_html_(),height=510,scrolling=False)
        if len(sols)>6:
            st.caption('지도는 거리 순위 1~6위까지 표시하였습니다. 모든 확인된 동률 조합의 거리 수치는 위 표에 수록하였습니다.')
        with st.expander('p-median 목적함수 및 적용 제약조건'):
            formulas('p-median')

if VIEW == '③ CFLP · 수익성':
    cr=buttons('CFLP 배송 반경',[1.5,2.,2.5,3.],'cr',lambda x:f'{x:g} km')
    cn=buttons('신규 PPC 설치 수',[1,2,3],'cn',lambda x:f'{x}곳')
    sc=buttons('배송비 차감 후 주문당 공헌이익',[
        '1,843.75원/건 · 객단가 대비 5%',
        '4,793.75원/건 · 객단가 대비 13%'
    ],'csc',cols=2)
    st.caption('금액은 배송비 차감 후 주문당 공헌이익에 대한 분석 시나리오입니다. 실제 B마트 실적이 아닌 입력 자료의 추정값이며, 배송비를 중복 차감하지 않습니다.')
    if st.button('💰 선택 조건으로 수익 TOP 5 최적화 실행',key='c_run',type='primary',use_container_width=True):
        st.session_state['last_cflp']=(cr,cn,'13%' if '13%' in sc else '5%','인구가중 중심점')
    par=st.session_state.get('last_cflp')
    if par:
        if par[:3]!=(cr,cn,'13%' if '13%' in sc else '5%'):st.warning('시나리오 설정이 변경되었습니다. 수정된 조건을 적용하려면 최적화를 다시 실행해야 합니다.')
        cres=run_c(*par)
        results=cres['results']
        if results:
            base=cres['baseline_profit']
            table=pd.DataFrame([{'순위':f'{x["rank"]}위','신규 PPC 조합':name_combo(x['candidates']),
              '전체 모델 운영이익(원/일)':round(x['operating']),
              '기존 대비 증분(원/일)':round(x['increment']) if x['increment'] is not None else None,
              '커버율':f"{x['coverage_rate']:.2%}",
              '미처리 주문(건/일)':round(x['unserved'],1),
              '최적해 인증':'예' if x['status']==0 else '미확인'} for x in results])
            st.markdown('### 예상 이익 상위 5개 조합')
            st.dataframe(table,hide_index=True,use_container_width=True)
            choice=buttons('지도에 표시할 CFLP 조합',list(range(len(results))),'crank',lambda i:f'{i+1}위',cols=5)
            sol=results[choice]
            summary_col,map_col,selector_col=st.columns([1.08,2.65,1.2],gap='medium')
            with summary_col:
                st.markdown('#### 선택 조합 수익·커버 요약')
                st.metric('전체 모델 운영이익',f"{sol['operating']/10000:,.1f}만원/일")
                st.metric('기존 대비 증분이익',f"{sol['increment']/10000:,.1f}만원/일")
                st.metric('커버 인구 비율',f"{sol['coverage_rate']:.2%}")
                st.metric('미처리 주문',f"{sol['unserved']:,.1f}건/일")
                st.markdown('#### 기존 PPC 대비 수익')
                graph=go.Figure()
                xs=['기존 PPC만']+[f'{i+1}위' for i in range(len(results))]
                ys=[base/10000]+[q['operating']/10000 for q in results]
                graph.add_bar(x=xs,y=ys,marker_color=['#6b8399']+['#e58545']+['#9aaec1']*(len(results)-1))
                graph.add_hline(y=0,line_color='#343b43',line_width=1)
                graph.update_layout(height=265,yaxis_title='만원/일',margin=dict(l=5,r=5,t=10,b=10),paper_bgcolor='#ffffff')
                st.plotly_chart(graph,use_container_width=True)
                bm=run_m(par[0],par[1],'집계구(OA)',1)
                if bm['solutions']:
                    drop=(bm['solutions'][0]['population_rate']-sol['coverage_rate'])*100
                    st.metric('MCLP 대비 커버율 차이',f'{drop:+.2f}%p')
            with selector_col:
                st.markdown('#### 지도 표시 및 수요지 선택')
                mode=buttons('표시 모드',['최적화 조합 전체','기존 PPC만'],'cview',cols=1)
                sel=gu_dong_picker('cdong','6개 자치구별 행정동')
                d=DS.demand[sel]
                st.markdown('#### 선택 행정동')
                st.markdown(f"**{d['gu']} {d['dong']}**")
                st.metric('일 예상 주문량',f"{float(d['daily_orders']):,.1f}건")
                st.metric('실제 배정',f"{float(sol['served_by_dong'][sel]):,.1f}건")
                st.metric('미처리 주문',f"{float(d['daily_orders'])-float(sol['served_by_dong'][sel]):,.1f}건")
                details=buttons('상세 분석',['수익','시설별 주문','연령·가구','수학적 모형'],'cinfo',cols=2)
                if details=='수익':
                    st.write(f'기존만 운영: **{base:,.0f}원/일**')
                    st.write(f'신규 조합 포함: **{sol["operating"]:,.0f}원/일**')
                    st.write(f'증분: **{sol["increment"]:,.0f}원/일**')
                    st.caption('기존 PPC 고정비를 제외한 모델상 운영이익')
                elif details=='시설별 주문':
                    ids=list(range(len(DS.existing)))+[len(DS.existing)+k for k in sol['candidates']]
                    names=[DS.existing[k]['name'] if k<len(DS.existing) else DS.candidates[k-len(DS.existing)]['dong'] for k in ids]
                    cap=[float(DS.existing[k]['capacity_per_day']) if k<len(DS.existing) else float(DS.params['capacity_per_day']) for k in ids]
                    used=[sol['served_by_facility'][k] for k in ids]
                    st.dataframe(pd.DataFrame({'PPC':names,'배정/일':used,'용량/일':cap,'가동률(%)':[round(100*a/b,1) for a,b in zip(used,cap)]}),hide_index=True,use_container_width=True,height=310)
                elif details=='연령·가구':
                    st.write(f"1인 세대 비율: **{float(d['one_person_ratio']):.1%}**")
                    st.write(f"추정 퀵커머스 이용률: **{float(d['qc_rate']):.2%}**")
                    ages=['r_0_19','r_20s','r_30s','r_40s','r_50s','r_60s','r_70plus']
                    st.bar_chart(pd.DataFrame({'연령대':['0-19','20대','30대','40대','50대','60대','70+'],
                     '인구비율(%)':[100*float(d[v]) for v in ages]}).set_index('연령대'))
                else:formulas('CFLP')
                with st.expander('모형 최적성·계산 가정'):
                    st.write(sol['solver_message']);st.write('최적성 갭',sol['gap'])
            with map_col:
                st.markdown('#### PPC별 수요 배분·커버리지 지도')
                show_lines=st.checkbox('PPC에서 담당 수요지까지 직선 연결선 표시',value=False,key='c_lines')
                map_display(draw_map(par[0],sol['candidates'],'집계구(OA)',view=mode,highlight_dong=sel,
                      allocations=sol['allocations'] if show_lines and par[3]!='집계구(OA)' else None),
                      f'cmap-v9-{par[0]}-{par[1]}-{choice}-{mode}-{sel}-{show_lines}')
        else:st.error('현재 조건에서 CFLP 해가 반환되지 않았어. 용량과 솔버 상태를 확인해 줘.')
    else:st.caption('배송 반경과 신규 PPC 설치 수를 선택한 후 최적화를 실행합니다.')

# Corporate-facing model documentation, not an undefined validation/assumption catch-all.
if VIEW == '④ 최적화 모형·솔버':
    st.subheader('최적화 엔진 및 연구 모형')
    st.markdown("""<div class='card'><b>사용 솔버: HiGHS (SciPy MILP 인터페이스)</b><br>
    Python SciPy의 scipy.optimize.milp로 혼합정수선형계획법을 풉니다. Gurobi·OR-Tools는 현재 실행 코드에 사용하지 않습니다.
    계산은 후보지 설치 결정 및 수요지 배분 변수에 대한 목적함수와 제약조건을 충족하는 최적해를 탐색합니다.</div>""",unsafe_allow_html=True)
    for item,explain in [
        ('MCLP','기존 PPC의 커버 인구를 중복 차감한 상태에서, 정해진 신규 설치 수 안에 추가로 커버되는 집계구 인구를 최대화합니다.'),
        ('p-median','MCLP에서 동일한 최대 커버 인구를 달성한 후보 조합에 대해서만, 예상 주문량으로 가중한 직선 배송거리를 최소화하는 조합을 비교합니다.'),
        ('CFLP','기존 PPC 10곳을 유지하면서 신규 거점 1~3곳의 설치 여부와 주문 배분 비율을 동시 결정하여, 배송비 차감 후 모델상 운영 이익을 최대화합니다. MCLP의 최대 커버율은 강제하지 않습니다.')]:
        with st.expander(f'{item} · 목적함수·제약조건',expanded=item=='MCLP'):
            st.write(explain)
            formulas(item)
    st.markdown('#### 방법론 연계')
    st.markdown('**기초 인구·집계구·거리 데이터 → MCLP 커버리지 최적화 → 동률 해의 p-median 비교 → 동일 조건의 독립 CFLP 수익 최대화 → 커버율·거리·운영이익 비교**')
    st.markdown('#### 계산 결과 해석 기준')
    st.write('MCLP의 순위는 추가 커버 인구, p-median의 순위는 수요 가중 총거리, CFLP의 순위는 배송비 차감 후 예상 모델 운영 이익을 각각 기준으로 합니다. 서로 다른 목적함수의 최적 입지가 일치해야 하는 것은 아닙니다.')
    st.write('직선거리 반경은 서비스 가능 지역을 정의한 분석상 가정이며, 지도 연결선은 실제 도로 배송 경로가 아닙니다. 행정동 커버 비율은 집계구 인구 가중 결과를 경계에 투영한 값입니다.')
    st.markdown('#### 최적화 입력 파라미터')
    parameters=[{'구분':k,'값':float(v)} for k,v in DS.params.items()]
    st.dataframe(pd.DataFrame(parameters),hide_index=True,use_container_width=True)

if VIEW == '⑤ 데이터·분석 자료':
    st.subheader('연구 기초자료 및 계산 결과')
    gu_rows=[]
    for g in GU:
        ix=GU_DONG[g]
        pop=sum(float(DS.demand[i]['population']) for i in ix)
        daily=sum(float(DS.demand[i]['daily_orders']) for i in ix)
        oapop=float(DS.oa_pop[np.isin(DS.oa_dong_ix,ix)].sum())
        gu_rows.append({'자치구':g,'행정동 수':len(ix),'주민등록 인구(명)':round(pop),
                        '집계구 인구가중치 합산(명)':round(oapop),'일 예상 주문(건)':round(daily,1)})
    totals={'자치구':'6개 구 합계','행정동 수':len(DS.demand),
            '주민등록 인구(명)':round(float(DS.dong_pop.sum())),
            '집계구 인구가중치 합산(명)':round(float(DS.oa_pop.sum())),
            '일 예상 주문(건)':round(float(DS.dong_orders.sum()),1)}
    totals_df=pd.DataFrame(gu_rows+[totals])
    a,b,c=st.columns(3)
    a.metric('총 주민등록 인구',f'{float(DS.dong_pop.sum()):,.0f}명')
    b.metric('분석 행정동 수',f'{len(DS.demand)}개')
    c.metric('집계구 수',f'{len(DS.oa):,}개')
    st.markdown('#### 자치구별 인구·집계구 가중 현황')
    st.dataframe(totals_df,hide_index=True,use_container_width=True)
    with st.expander('집계구 인구가중치 및 행정동별 원본 통계',expanded=False):
        dong_cols=['dong_id','gu','dong','population','households','one_person_ratio','qc_rate','daily_orders']
        st.dataframe(pd.DataFrame(DS.demand)[dong_cols],hide_index=True,use_container_width=True,height=360)
        st.dataframe(pd.DataFrame(DS.oa)[['oa_cd','dong_id','share_in_dong','daily_orders']].head(150),hide_index=True,use_container_width=True,height=300)
        st.download_button('자치구별 인구·집계구 가중 현황 CSV',data=totals_df.to_csv(index=False).encode('utf-8-sig'),
                           file_name='6gu_population_summary.csv',mime='text/csv')
    st.markdown('#### MCLP 커버리지 0·1 행렬')
    xr=buttons('커버 행렬 배송 반경',RADII,'data_r',lambda x:f'{x:g} km')
    old=(DS.oa_existing<=xr+1e-9).any(axis=1)
    cov=(DS.oa_candidate<=xr+1e-9).astype(np.uint8)
    rowids=np.array([r['dong_id'] for r in DS.oa])
    dd=pd.DataFrame(cov,columns=[r['cand_id'] for r in DS.candidates])
    dd.insert(0,'기존 PPC 커버(0/1)',old.astype(int))
    dd.insert(0,'행정동 ID',rowids)
    dd.insert(0,'집계구 ID',[r['oa_cd'] for r in DS.oa])
    st.dataframe(dd.head(100),hide_index=True,use_container_width=True,height=300)
    st.caption('행정동 전체를 0 또는 1로 판정하지 않고, 집계구 4,589개에 대해 각 신규 후보지의 거리별 커버 여부를 계산한 행렬입니다.')
    st.download_button('MCLP 집계구×후보지 커버행렬 다운로드 (CSV)',data=dd.to_csv(index=False).encode('utf-8-sig'),
                       file_name=f'MCLP_OA_coverage_{xr:g}km.csv',mime='text/csv')
    st.markdown('#### p-median 동률 비교 결과')
    p_r=buttons('p-median 분석 반경',RADII,'data_pr',lambda x:f'{x:g} km')
    p_n=buttons('p-median 설치 수',[1,2,3],'data_pn',lambda x:f'{x}곳')
    if st.button('해당 조건의 MCLP 동률 및 p-median 결과 조회',key='data_p_go'):
        st.session_state['data_p_scenario']=(p_r,p_n)
    if 'data_p_scenario' in st.session_state:
        pr,pn=st.session_state['data_p_scenario']
        sols=run_m(pr,pn,'집계구(OA)',limit=15)['solutions']
        cmp=pd.DataFrame([{'MCLP 최적 조합':name_combo(row['candidates']),
            '추가 커버 인구(명)':round(row['increment']),
            'p-median 수요가중 거리(주문·km/일)':round(row['distance_weighted'],3),
            '평균 직선거리(km)':round(row['mean_km'],4)} for row in sols])
        st.dataframe(cmp,hide_index=True,use_container_width=True)
        st.download_button('p-median 결과 CSV 다운로드',cmp.to_csv(index=False).encode('utf-8-sig'),
            file_name=f'pmedian_tie_{pr:g}km_{pn}sites.csv',mime='text/csv')
    st.markdown('#### CFLP 최적화 결과')
    if st.session_state.get('last_cflp'):
        par=st.session_state['last_cflp']
        cresult=run_c(*par)
        out=pd.DataFrame([{'순위':sol['rank'],'입지 3곳 조합':name_combo(sol['candidates']),
            '전체 모델 운영이익(원/일)':round(sol['operating']),
            '기존 대비 증분이익(원/일)':round(sol['increment']) if sol['increment'] is not None else None,
            '커버 인구 비율':sol['coverage_rate'],'미처리 주문(건/일)':round(sol['unserved'],2)} for sol in cresult['results']])
        st.dataframe(out,hide_index=True,use_container_width=True)
        st.download_button('CFLP 결과 CSV 다운로드',out.to_csv(index=False).encode('utf-8-sig'),
            file_name=f'CFLP_TOP5_{par[0]:g}km_{par[1]}sites.csv',mime='text/csv')
    else:
        st.info('CFLP 분석 화면에서 최적화를 실행하면 이곳에 실제 계산 결과를 표시하고 다운로드할 수 있습니다.')
    st.markdown('#### 원본 데이터 파일')
    for file in ['demand(1).csv','oa_population.csv','dong_popweighted.csv','candidates.csv','existing_ppc(1).csv',
                 'dist_oa_candidate_km.csv','dist_oa_ppc_km.csv','params(1).csv']:
        f=ROOT/'data'/file
        if f.exists():
            st.download_button(file,f.read_bytes(),file_name=file,mime='text/csv',key='raw_'+file)
    st.caption('CSV 파일은 Excel에서 열 수 있습니다. 표에 표시된 커버리지와 분석 결과는 입력 자료를 바탕으로 계산한 추정치입니다.')
