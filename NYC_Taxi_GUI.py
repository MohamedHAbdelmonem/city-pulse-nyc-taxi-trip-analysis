"""NYC Yellow Taxi - January 2024 | run:  streamlit run NYC_Taxi_GUI.py
One file. Cleaning + core analyses come from Project_DA_1.ipynb; extra analyses use the same dataset columns.
Charts are clickable: click a bar / point / cell to open its detailed statistics (needs Streamlit >= 1.35)."""
from pathlib import Path
import numpy as np, pandas as pd, plotly.graph_objects as go, streamlit as st
from scipy.stats import ttest_ind, f_oneway, pearsonr
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# ---- EDIT HERE if your dataset is somewhere else (or upload it from the sidebar) ----
DATA_PATHS = ["yellow_tripdata_2024-01.parquet", r"C:\Users\lenovo\Desktop\yellow_tripdata_2024-01.parquet"]
PEAK = [7, 8, 9, 16, 17, 18, 19]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
PAY = {0: "Flex fare", 1: "Credit card", 2: "Cash", 3: "No charge", 4: "Dispute", 5: "Unknown", 6: "Voided"}   # TLC data dictionary
RATE = {1: "Standard", 2: "JFK", 3: "Newark", 4: "Nassau/Westchester", 5: "Negotiated", 6: "Group ride"}      # TLC data dictionary
VENDORS = {1: "Creative Mobile Tech", 2: "VeriFone Inc."}
RULES = {"Raw dataset": "The original Parquet file, before any cleaning.",
         "Drop rows with missing values": "Rows with a missing value in congestion_surcharge, Airport_fee, passenger_count, RatecodeID or store_and_fwd_flag are removed.",
         "Drop duplicate rows": "Exact duplicate rows are removed.",
         "Pickups in January 2024": "Only trips whose pickup time falls in January 2024 are kept.",
         "Duration 1 - 180 min": "Duration = drop-off minus pickup. Trips shorter than 1 minute or longer than 180 minutes (including negative durations) are removed.",
         "Distance <= 100 mi": "Trips longer than 100 miles are treated as data errors and removed.",
         "Speed <= 100 mph": "Average speed = distance / duration. Speeds above 100 mph are impossible and removed.",
         "Fare per mile <= 100": "Fare per mile above $100 (usually tiny distances with normal fares) is removed.",
         "Exclude negative fares": "Optional filter: drops rows where fare_amount < 0 or total_amount < 0."}
NAVY, NAVY2, BLUE, ACC, GRAY = "#172B46", "#294B73", "#5B7DB1", "#8FC1FF", "#9AA9BF"
SCALE = [[0, NAVY2], [1, ACC]]

st.set_page_config(page_title="NYC Taxi Analysis", page_icon="🚖", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800;900&display=swap');
:root{--bg:#0A1424;--navy:#172B46;--navy2:#294B73;--blue:#5B7DB1;--acc:#8FC1FF;--txt:#E6EDF7;--mut:#9AA9BF;--line:rgba(143,193,255,.16)}
html,body,.stApp{font-family:'Inter',sans-serif}
.stApp{background:radial-gradient(1100px 600px at 90% -10%,rgba(91,125,177,.30),transparent 60%),
 radial-gradient(900px 520px at -10% 105%,rgba(41,75,115,.40),transparent 55%),var(--bg)}
header[data-testid="stHeader"]{background:transparent}
#MainMenu,footer{visibility:hidden}
.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp p,.stApp li,.stApp label,.stApp span,.stApp small,.stApp [data-testid="stCaptionContainer"]{color:var(--txt)}
.block-container{animation:fade .7s ease;padding-top:2.2rem}
@keyframes fade{from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:none}}
@keyframes rise{from{opacity:0;transform:translateY(24px) scale(.96)}to{opacity:1;transform:none}}
@keyframes flow{0%{background-position:0% 50%}50%{background-position:100% 50%}100%{background-position:0% 50%}}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0F1D31,#08111F);border-right:1px solid var(--line)}
[data-testid="stFileUploaderDropzone"]{background:rgba(255,255,255,.05);border:1px dashed rgba(143,193,255,.35)}
[data-testid="stSidebar"] button,.stButton button{background:var(--navy2);border:1px solid var(--line);color:#fff!important;border-radius:10px}
.stButton button:hover{border-color:var(--acc);box-shadow:0 0 14px rgba(143,193,255,.3)}
.brand{font-size:1.5rem;font-weight:900;background:linear-gradient(90deg,#fff,var(--acc));-webkit-background-clip:text;-webkit-text-fill-color:transparent}
.chip{background:rgba(143,193,255,.12);border:1px solid var(--line);border-radius:999px;padding:6px 14px;font-size:.82rem;color:var(--acc)!important;display:inline-block;margin-top:8px}
.banner{background:radial-gradient(circle at 88% 15%,rgba(143,193,255,.40) 0,transparent 42%),
 linear-gradient(120deg,#0F1D31,#172B46,#294B73,#172B46);background-size:100% 100%,300% 300%;animation:flow 12s ease infinite;
 padding:40px 44px;border-radius:22px;margin-bottom:26px;border:1px solid var(--line);box-shadow:0 14px 40px rgba(0,0,0,.45)}
.banner h1{margin:0;font-weight:900;font-size:2.6rem;letter-spacing:-.025em;background:linear-gradient(90deg,#fff 30%,var(--acc));
 -webkit-background-clip:text;-webkit-text-fill-color:transparent}
.banner p{color:#C9D5E8!important;margin:10px 0 0;font-size:1.08rem}
.badges{display:flex;flex-wrap:wrap;gap:8px;margin-top:14px}
.badge{background:rgba(143,193,255,.14);border:1px solid rgba(143,193,255,.28);border-radius:999px;padding:4px 12px;font-size:.78rem;font-weight:600;color:#E6EDF7!important}
.icard{background:linear-gradient(145deg,rgba(255,255,255,.07),rgba(255,255,255,.02));border:1px solid var(--line);border-top:3px solid var(--acc);border-radius:16px;padding:18px 20px;margin-bottom:14px;height:100%}
.icard h4{margin:0 0 8px;font-size:1.02rem;font-weight:800;color:var(--acc)!important}
.icard p{margin:0;font-size:.9rem;line-height:1.55;color:#DCE6F5!important}
.sec{font-size:1.35rem;font-weight:800;margin:30px 0 14px;padding-left:14px;border-left:5px solid var(--acc);color:var(--txt)}
.drill{border:1px solid var(--acc);border-radius:18px;padding:6px 18px 4px;margin:6px 0 22px;background:rgba(143,193,255,.05);box-shadow:0 0 30px rgba(143,193,255,.10)}
.kpi{background:linear-gradient(145deg,rgba(255,255,255,.08),rgba(255,255,255,.02));border:1px solid var(--line);border-radius:16px;
 padding:16px 18px;margin-bottom:12px;backdrop-filter:blur(8px);transition:.25s;animation:rise .6s both}
.kpi:hover{transform:translateY(-5px);border-color:var(--acc);box-shadow:0 10px 30px rgba(143,193,255,.22)}
.kpi small{color:var(--mut)!important;text-transform:uppercase;letter-spacing:.07em;font-size:.7rem;font-weight:600}
.kpi div{font-size:1.7rem;font-weight:900;background:linear-gradient(90deg,#fff,var(--acc));-webkit-background-clip:text;-webkit-text-fill-color:transparent}
.kpi em{display:block;font-style:normal;font-size:.74rem;color:var(--mut);margin-top:2px}
.note{background:rgba(255,255,255,.05);border:1px solid var(--line);border-left:5px solid var(--acc);border-radius:12px;padding:12px 16px;margin:2px 0 22px;color:#DCE6F5}
.wf{display:flex;gap:30px;margin:6px 0 10px}
.wfs{flex:1;position:relative;background:linear-gradient(145deg,rgba(41,75,115,.55),rgba(23,43,70,.55));border:1px solid var(--line);border-radius:16px;
 padding:18px 16px;text-align:center;animation:rise .6s both}
.wfs:not(:last-child)::after{content:"";position:absolute;right:-30px;top:50%;width:30px;border-top:2px dashed var(--acc)}
.wfs .num{width:38px;height:38px;border-radius:50%;background:linear-gradient(135deg,#8FC1FF,#5B7DB1);color:#0A1424;font-weight:900;
 display:flex;align-items:center;justify-content:center;margin:0 auto 10px}
.wfs b{display:block;font-size:1.05rem}
.wfs span{display:block;color:var(--mut);font-size:.8rem;margin-top:6px;line-height:1.35}
@media(max-width:900px){.wf{flex-direction:column}.wfs::after{display:none}}
[data-testid="stPlotlyChart"]{background:rgba(255,255,255,.04);border:1px solid var(--line);border-radius:18px;padding:10px;margin-bottom:10px;backdrop-filter:blur(6px)}
[data-testid="stDataFrame"]{border-radius:12px;overflow:hidden;border:1px solid var(--line)}
[data-testid="stAlert"]{border-radius:12px}
.stTabs [data-baseweb="tab-list"]{gap:8px}
.stTabs [data-baseweb="tab"]{background:rgba(255,255,255,.05);border-radius:12px 12px 0 0;padding:8px 20px;font-weight:600}
.stTabs [aria-selected="true"]{background:rgba(143,193,255,.16)}.stTabs [aria-selected="true"] p{color:var(--acc)!important}
.stTabs [data-baseweb="tab-highlight"]{background:var(--acc)}
</style>""", unsafe_allow_html=True)

if "ver" not in st.session_state: st.session_state.ver = 0   # bumping it resets every chart's click state


# ---------------- small UI helpers ----------------
def banner(t, s, badges=None):
    b_html = ('<div class="badges">' + "".join(f'<span class="badge">{b}</span>' for b in badges) + '</div>') if badges else ""
    st.markdown(f'<div class="banner"><h1>{t}</h1><p>{s}</p>{b_html}</div>', unsafe_allow_html=True)
def sec(t): st.markdown(f'<div class="sec">{t}</div>', unsafe_allow_html=True)
def note(t): st.markdown(f'<div class="note">{t}</div>', unsafe_allow_html=True)
def fp(p): return "< 1e-300" if p < 1e-300 else f"{p:.2e}"
def kpis(items):  # items: (label, value) or (label, value, small text)
    for i, (c, it) in enumerate(zip(st.columns(len(items)), items)):
        sub = f"<em>{it[2]}</em>" if len(it) > 2 and it[2] else ""
        c.markdown(f'<div class="kpi" style="animation-delay:{i * .08}s"><small>{it[0]}</small><div>{it[1]}</div>{sub}</div>', unsafe_allow_html=True)
def kk(key): return f"{key}_{st.session_state.ver}"
def hix(opts, v): return opts.index(v) if v in opts else None


def show(fig, title, x="", y="", h=380, where=st, key=None):
    """Draw a chart. With key=..., the chart is clickable (a click reruns the app and is read by listen())."""
    fig.update_layout(title=dict(text=title, font=dict(size=16)), xaxis_title=x, yaxis_title=y, height=h, template="plotly_dark",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#E6EDF7", family="Inter"),
                      margin=dict(l=10, r=10, t=55, b=10), hoverlabel=dict(bgcolor=NAVY, font_color="white"))
    fig.update_xaxes(gridcolor="rgba(255,255,255,.06)"); fig.update_yaxes(gridcolor="rgba(255,255,255,.06)")
    if key:
        try: where.plotly_chart(fig, key=kk(key), on_select="rerun", selection_mode="points", use_container_width=True); return
        except TypeError: pass   # older Streamlit: chart is shown but not clickable
    where.plotly_chart(fig, use_container_width=True)
def bars(x, y, colors=None, hi=None, **kw):  # gradient bars; hi = index of the selected bar (highlighted)
    m = dict(color=colors) if colors else dict(color=x if kw.get("orientation") == "h" else y, colorscale=SCALE)
    if hi is not None:
        n = len(list(y)); m["opacity"] = [1 if i == hi else .4 for i in range(n)]
        m["line"] = dict(color=["#FFFFFF" if i == hi else "rgba(0,0,0,0)" for i in range(n)], width=[3 if i == hi else 0 for i in range(n)])
    return go.Figure(go.Bar(x=x, y=y, marker=m, **kw))
def hbars(labels, values, fmt="{:,.0f}", hi=None):
    fig = bars(values, labels, orientation="h", hi=hi, text=[fmt.format(v) for v in values], textposition="outside")
    fig.update_yaxes(autorange="reversed"); fig.update_xaxes(range=[0, max(values) * 1.18]); return fig
def hist_fig(h, hi=None): c, e = h; return bars((e[:-1] + e[1:]) / 2, c, hi=hi, width=e[1] - e[0])
def peak_zones(fig):  # shade the notebook's peak hours (7-9 and 16-19)
    for a, b in [(6.5, 9.5), (15.5, 19.5)]: fig.add_vrect(x0=a, x1=b, fillcolor=ACC, opacity=.10, line_width=0)
    return fig
def glow_line(x, y, color=ACC, sel=None):
    fig = go.Figure()
    fig.add_scatter(x=x, y=y, mode="lines", line=dict(color=color, width=14), opacity=.12, hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=x, y=y, mode="lines+markers", line=dict(color=color, width=3), showlegend=False, fill="tozeroy", fillcolor="rgba(143,193,255,.09)",
                    marker=dict(size=9, color="#fff", line=dict(color=color, width=2)))
    if sel is not None: fig.add_vline(x=sel, line_color="#fff", line_dash="dot")
    fig.update_xaxes(dtick=1); fig.update_yaxes(rangemode="tozero"); return peak_zones(fig)
def heat(z, x, y, fmt=".2f", zmin=None, zmax=None, diverging=False):
    sc = [[0, "#8A94A6"], [.5, "#0F1D31"], [1, ACC]] if diverging else [[0, "#0F1D31"], [1, ACC]]
    fig = go.Figure(go.Heatmap(z=z, x=x, y=y, zmin=zmin, zmax=zmax, colorscale=sc, texttemplate=("%{z:" + fmt + "}") if fmt else None))
    fig.update_yaxes(autorange="reversed"); return fig


# ---------------- click handling ----------------
def listen(name, keys, conv):
    """Look for a NEW click on any chart in `keys` and store what was clicked in session_state[name]."""
    for k in keys:
        try:
            pts = st.session_state.get(kk(k))["selection"]["points"]
            if not pts or st.session_state.get("sig_" + kk(k)) == str(pts[0]): continue
            st.session_state["sig_" + kk(k)] = str(pts[0]); v = conv(pts[0])
            if v is not None: st.session_state[name] = v
        except Exception: pass
def drill(name, options, render, nav=True):
    """Detail panel for the clicked item, with Previous / Next / Clear buttons."""
    cur = st.session_state.get(name)
    if cur is None or (options is not None and cur not in options):
        st.caption("Click a bar, point or cell in the chart above to open its detailed statistics."); return
    def go_to(v): st.session_state[name] = v; st.session_state.ver += 1; st.rerun()
    i = options.index(cur) if options is not None else 0
    st.markdown('<div class="drill">', unsafe_allow_html=True)
    b = st.columns([1, 1, 1, 7])
    if nav and options is not None:
        if b[0].button("‹ Previous", key=f"{name}_p", disabled=i == 0): go_to(options[i - 1])
        if b[1].button("Next ›", key=f"{name}_n", disabled=i == len(options) - 1): go_to(options[i + 1])
    if b[2].button("Clear", key=f"{name}_c"): go_to(None)
    render(cur)
    st.markdown('</div>', unsafe_allow_html=True)
def panel(f, title, by="hour", extra=None):
    """Statistics of one group of trips (f = rows of the slim table) compared with all trips."""
    A = R["ref"]; sec(title)
    if f.empty: st.warning("No trips in this selection."); return
    d = lambda v, ref: f"{(v - ref) / abs(ref):+.1%} vs all trips" if ref else ""
    fa, di, du, sp, ti, pa = f.fare_amount.mean(), f.trip_distance.mean(), f.trip_duration_min.mean(), f.speed.mean(), f.tip.mean(), f.pax.mean()
    kpis([("Trips", f"{len(f):,}", f"{len(f) / len(R['slim']):.2%} of all trips"), ("Avg Fare", f"${fa:.2f}", d(fa, A["fare"])),
          ("Avg Distance", f"{di:.2f} mi", d(di, A["dist"])), ("Avg Duration", f"{du:.1f} min", d(du, A["dur"])), ("Avg Speed", f"{sp:.1f} mph", d(sp, A["speed"]))])
    pk, we = f.hour.isin(PEAK).mean(), f.day.isin(DAYS[5:]).mean()
    kpis([("Avg Tip", f"${ti:.2f}", d(ti, A["tip"])), ("Peak-Hour Trips", f"{pk:.1%}", f"{pk - A['peak']:+.1%} pts vs all"),
          ("Weekend Trips", f"{we:.1%}", f"{we - A['we']:+.1%} pts vs all"), ("Top Payment", f.pay.value_counts().idxmax()), ("Avg Passengers", f"{pa:.2f}", d(pa, A["pax"]))])
    l, r = st.columns(2) if by else (st, None)
    if by == "hour":
        s = f.hour.value_counts().reindex(range(24), fill_value=0); show(bars(s.index, s.values), "Trips by Pickup Hour (this selection)", "Pickup Hour", "Trips", 300, l)
        r_ = f"Busiest hour here: {s.idxmax()}:00."
    elif by == "day":
        s = f.day.value_counts().reindex(DAYS, fill_value=0); show(bars(s.index, s.values), "Trips by Day of Week (this selection)", "Day", "Trips", 300, l)
        r_ = f"Busiest day here: {s.idxmax()}."
    else: r_ = ""
    f_vals = f.fare_amount[f.fare_amount.between(0, 100)]
    if len(f_vals) > 0:
        show(hist_fig(np.histogram(f_vals, bins=40)), "Fare Distribution (this selection, $0-$100)", "Fare ($)", "Trips", 300, r or st)
    else:
        (r or st).info("No fares between $0 and $100 in this selection.")
    if extra: extra(f)
    note(f"{r_} Average fare is ${fa:.2f} ({d(fa, A['fare'])}).".strip())
def trips_drill(name, options, title, mask, by="hour", extra=None, nav=True):
    drill(name, options, lambda cur: panel(R["slim"][mask(cur)], title(cur), by, extra), nav)


# ---------------- Load + clean + analyse (cleaning = same steps/order as the notebook). Runs ONCE ----------------
@st.cache_resource(show_spinner="Loading, cleaning and analysing 3M trips (only once)...")
def analyse(key, _src, exclude_neg=False):
    df = pd.read_parquet(_src)
    miss_cols = ["congestion_surcharge", "Airport_fee", "passenger_count", "RatecodeID", "store_and_fwd_flag"]
    R = {
        "raw_cols": df.shape[1],
        "columns": list(df.columns),
        "steps": [("Raw dataset", len(df))],
        "missing": df[miss_cols].isnull().sum().sort_values(ascending=False),
    }
    def keep(name, d): R["steps"].append((name, len(d))); return d
    df = keep("Drop rows with missing values", df.dropna(subset=miss_cols))
    df = keep("Drop duplicate rows", df.drop_duplicates())
    p = df["tpep_pickup_datetime"]
    df = keep("Pickups in January 2024", df[(p.dt.year == 2024) & (p.dt.month == 1)].copy())
    df["trip_duration_min"] = (df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]).dt.total_seconds() / 60
    df = keep("Duration 1 - 180 min", df[df["trip_duration_min"].between(1, 180)].copy())
    df["pickup_hour"] = df["tpep_pickup_datetime"].dt.hour
    df["day_of_week"] = df["tpep_pickup_datetime"].dt.day_name()
    df["is_peak"] = np.where(df["pickup_hour"].isin(PEAK), "Peak", "Off-Peak")
    df["is_weekend"] = df["tpep_pickup_datetime"].dt.dayofweek.isin([5, 6])
    df["fare_per_mile"] = np.where(df["trip_distance"] > 0, df["fare_amount"] / df["trip_distance"], 0)
    df["speed_mph"] = np.where(df["trip_duration_min"] > 0, df["trip_distance"] / (df["trip_duration_min"] / 60), 0)
    df["distance_category"] = pd.cut(df["trip_distance"], bins=[0, 2, 5, float("inf")], labels=["Short", "Medium", "Long"])
    df = keep("Distance <= 100 mi", df[df["trip_distance"] <= 100].copy())
    df = keep("Speed <= 100 mph", df[df["speed_mph"] <= 100].copy())
    df = keep("Fare per mile <= 100", df[df["fare_per_mile"] <= 100].copy())
    if exclude_neg:
        df = keep("Exclude negative fares", df[(df["fare_amount"] >= 0) & (df["total_amount"] >= 0)].copy())

    R["kpi"] = dict(trips=len(df), fare=df.fare_amount.mean(), mfare=df.fare_amount.median(), dist=df.trip_distance.mean(),
                    mdist=df.trip_distance.median(), dur=df.trip_duration_min.mean(), mdur=df.trip_duration_min.median(), speed=df.speed_mph.mean(),
                    fpm=df.fare_per_mile.mean(), peak=(df.is_peak == "Peak").mean() * 100, long=(df.distance_category == "Long").mean() * 100,
                    weekend=df.is_weekend.mean() * 100, revenue=df.total_amount.sum(), tips_sum=df.tip_amount.sum(),
                    avg_total=df.total_amount.mean(), airport_pct=(df.Airport_fee > 0).mean() * 100, neg_total=int((df.fare_amount < 0).sum()))
    sl = {"All days": df, "Weekdays": df[~df.is_weekend], "Weekends": df[df.is_weekend]}
    R["hourly"] = {k: d.groupby("pickup_hour").agg(trips=("fare_amount", "count"), fare=("fare_amount", "mean"), dur=("trip_duration_min", "mean"),
                   speed=("speed_mph", "mean")) for k, d in sl.items()}
    R["hist"] = {k: {"Trip Duration (Minutes)": np.histogram(d.trip_duration_min, 50),
                     "Fare Amount ($) - between $0 and $100": np.histogram(d.fare_amount[d.fare_amount.between(0, 100)], 50),
                     "Trip Distance (Miles) - up to 30": np.histogram(d.trip_distance[d.trip_distance <= 30], 50)} for k, d in sl.items()}
    R["neg"] = {k: int((d.fare_amount < 0).sum()) for k, d in sl.items()}
    R["dur"] = dict(skew=df.trip_duration_min.skew(), mean=df.trip_duration_min.mean(), median=df.trip_duration_min.median(),
                    min=df.trip_duration_min.min(), max=df.trip_duration_min.max())
    q = df.trip_distance.quantile([0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.999])
    iqr = float(q[0.75] - q[0.25]); ub = float(q[0.75] + 1.5 * iqr)
    R["quantiles"] = q
    R["iqr"] = dict(q1=float(q[0.25]), q3=float(q[0.75]), iqr=iqr, upper=ub, outliers=int((df.trip_distance > ub).sum()))
    R["top_dist"] = df.nlargest(10, "trip_distance")[["tpep_pickup_datetime", "trip_distance", "trip_duration_min", "fare_amount", "total_amount"]]
    R["peak_tbl"] = df.groupby("is_peak").agg(Trip_Count=("fare_amount", "count"), Average_Fare=("fare_amount", "mean"),
                    Median_Fare=("fare_amount", "median"), Average_Distance=("trip_distance", "mean"), Average_Duration=("trip_duration_min", "mean"))
    day = df["tpep_pickup_datetime"].dt.floor("D")
    R["daily"] = df.groupby(day).agg(trips=("fare_amount", "count"), fare=("fare_amount", "mean"))
    R["weekly"] = df.groupby("day_of_week").agg(trips=("fare_amount", "count"), fare=("fare_amount", "mean"), dur=("trip_duration_min", "mean")).reindex(DAYS)
    R["heat"] = df.groupby(["day_of_week", "pickup_hour"]).size().unstack(fill_value=0).reindex(index=DAYS, columns=range(24), fill_value=0)
    R["cat"] = df.groupby("distance_category", observed=True).agg(trips=("fare_amount", "count"), fare=("fare_amount", "mean"), dur=("trip_duration_min", "mean"))
    R["zero_dist"] = int(df.distance_category.isna().sum())
    sub = df[(df.trip_distance <= 20) & df.fare_amount.between(0, 80)]
    H, xe, ye = np.histogram2d(sub.trip_distance, sub.fare_amount, bins=[60, 60]); R["density"] = (np.log10(H.T + 1), xe, ye)
    R["comp"] = df[["fare_amount", "extra", "mta_tax", "tip_amount", "tolls_amount", "improvement_surcharge", "congestion_surcharge", "Airport_fee"]].mean()
    R["corr"] = df[["trip_distance", "fare_amount", "tip_amount", "tolls_amount", "extra", "mta_tax", "improvement_surcharge",
                    "congestion_surcharge", "Airport_fee", "trip_duration_min", "speed_mph", "fare_per_mile"]].corr()
    R["corr_s"] = df[list(R["corr"].columns)].sample(min(5000, len(df)), random_state=1)
    R["desc"] = df[list(R["corr"].columns)].describe().T
    R["pay"] = df.groupby(df.payment_type.map(PAY).fillna("Other")).agg(trips=("fare_amount", "count"), fare=("fare_amount", "mean"), tip=("tip_amount", "mean")).sort_values("trips", ascending=False)
    R["vendor"] = df.groupby(df.VendorID.map(VENDORS).fillna("Other")).agg(trips=("fare_amount", "count"), fare=("fare_amount", "mean"), tip=("tip_amount", "mean"), dur=("trip_duration_min", "mean")).sort_values("trips", ascending=False)
    R["airport"] = df.groupby(np.where(df.Airport_fee > 0, "Airport Trip", "City Trip")).agg(trips=("fare_amount", "count"), fare=("fare_amount", "mean"), dist=("trip_distance", "mean"), dur=("trip_duration_min", "mean"), tolls=("tolls_amount", "mean"))
    card = df[(df.payment_type == 1) & (df.fare_amount > 0)]
    R["tip_hour"] = card.groupby("pickup_hour").tip_amount.sum() / card.groupby("pickup_hour").fare_amount.sum() * 100
    R["tip_all"] = card.tip_amount.sum() / card.fare_amount.sum() * 100
    R["pax"] = df.passenger_count.astype(int).value_counts().sort_index()
    R["rate"] = df.groupby(df.RatecodeID.astype(int).map(RATE).fillna("Other")).agg(trips=("fare_amount", "count"), fare=("fare_amount", "mean")).sort_values("trips", ascending=False)
    R["pu"], R["do"] = df.PULocationID.value_counts().head(10), df.DOLocationID.value_counts().head(10)
    rt = (df.PULocationID.astype("int64") * 1000 + df.DOLocationID).value_counts().head(10)
    R["routes"] = pd.DataFrame({"Pickup Zone": rt.index // 1000, "Drop-off Zone": rt.index % 1000, "Trips": rt.values})
    # slim copy of the cleaned data: used by every click-through detail panel and the Trip Explorer
    R["slim"] = pd.DataFrame({"hour": df.pickup_hour.astype("int8"), "day": pd.Categorical(df.day_of_week, DAYS), "dom": df.tpep_pickup_datetime.dt.day.astype("int8"),
        "pay": pd.Categorical(df.payment_type.map(PAY).fillna("Other")), "rate": pd.Categorical(df.RatecodeID.astype(int).map(RATE).fillna("Other")),
        "vendor": pd.Categorical(df.VendorID.map(VENDORS).fillna("Other")), "airport": df.Airport_fee.gt(0),
        "dist_cat": df.distance_category.cat.add_categories("Zero distance").fillna("Zero distance"),
        "pax": df.passenger_count.astype("int8"), "pu": df.PULocationID.astype("int16"), "do": df.DOLocationID.astype("int16"),
        "fare_amount": df.fare_amount.astype("float32"), "total_amount": df.total_amount.astype("float32"),
        "trip_distance": df.trip_distance.astype("float32"), "trip_duration_min": df.trip_duration_min.astype("float32"),
        "speed": df.speed_mph.astype("float32"), "tip": df.tip_amount.astype("float32")})
    S = R["slim"]; R["ref"] = dict(fare=S.fare_amount.mean(), dist=S.trip_distance.mean(), dur=S.trip_duration_min.mean(), speed=S.speed.mean(),
                                   tip=S.tip.mean(), pax=S.pax.mean(), peak=S.hour.isin(PEAK).mean(), we=S.day.isin(DAYS[5:]).mean())
    # probabilities (name, boolean series, meaning)
    pk, off, wk, we = df[df.is_peak == "Peak"], df[df.is_peak == "Off-Peak"], df[~df.is_weekend], df[df.is_weekend]
    ev = [("P(Peak Trip)", df.is_peak == "Peak", "A random trip starts in a peak hour (7-9 AM or 4-7 PM)."),
          ("P(Fare > $20)", df.fare_amount > 20, "A random trip has a fare above $20."),
          ("P(Fare > $20 | Peak)", pk.fare_amount > 20, "Among peak-hour trips, the fare is above $20."),
          ("P(Fare > $20 | Off-Peak)", off.fare_amount > 20, "Among off-peak trips, the fare is above $20."),
          ("P(Long Trip)", df.distance_category == "Long", "A random trip is longer than 5 miles."),
          ("P(Weekend Trip)", df.is_weekend, "A random trip starts on a Saturday or Sunday."),
          ("P(Fare > $20 | Weekday)", wk.fare_amount > 20, "Among weekday trips, the fare is above $20."),
          ("P(Fare > $20 | Weekend)", we.fare_amount > 20, "Among weekend trips, the fare is above $20."),
          ("P(Paid by Credit Card)", df.payment_type == 1, "A random trip is paid by credit card."),
          ("P(Tip > 0 | Credit Card)", card.tip_amount > 0, "Among credit-card trips with a positive fare, the rider left a tip.")]
    R["prob"] = pd.DataFrame({"Event": [e[0] for e in ev], "Probability": [e[1].mean() for e in ev], "Count": [int(e[1].sum()) for e in ev],
                              "Total": [len(e[1]) for e in ev], "Meaning": [e[2] for e in ev]}); R["prob"]["Percentage"] = R["prob"].Probability * 100
    # hypothesis tests
    def welch(name, a, b, la, lb, h0):
        a, b = a.dropna(), b.dropna(); t, pv = ttest_ind(a, b, equal_var=False)
        sd = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
        return dict(Test=name, H0=h0, Statistic=t, P=pv, Effect=(a.mean() - b.mean()) / sd, EffectName="Cohen's d", A=a.mean(), B=b.mean(), la=la, lb=lb)
    R["tests"] = [welch("Fare: Peak vs Off-Peak", pk.fare_amount, off.fare_amount, "Peak", "Off-Peak", "Mean fare is the same in peak and off-peak hours"),
                  welch("Duration: Peak vs Off-Peak", pk.trip_duration_min, off.trip_duration_min, "Peak", "Off-Peak", "Mean duration is the same in peak and off-peak hours"),
                  welch("Fare: Weekday vs Weekend", wk.fare_amount, we.fare_amount, "Weekday", "Weekend", "Mean fare is the same on weekdays and weekends")]
    groups = [g.fare_amount for _, g in df.groupby("distance_category", observed=True)]
    F, pv = f_oneway(*groups); k, N = len(groups), sum(len(g) for g in groups)
    R["tests"].append(dict(Test="Fare across Short / Medium / Long trips (ANOVA)", H0="Mean fare is the same for all distance categories", Statistic=F, P=pv,
                           Effect=F * (k - 1) / (F * (k - 1) + N - k), EffectName="eta-squared", A=None, B=None))
    r, pv = pearsonr(df.trip_distance, df.fare_amount)
    R["tests"].append(dict(Test="Correlation: Distance vs Fare (Pearson)", H0="There is no linear correlation between distance and fare", Statistic=r, P=pv,
                           Effect=r, EffectName="r", A=None, B=None))
    R["overlay"] = {n: np.histogram(d.fare_amount[d.fare_amount.between(0, 80)], bins=60, range=(0, 80), density=True) for n, d in [("Peak", pk), ("Off-Peak", off)]}
    # PCA
    R["pca_feats"] = ["trip_distance", "trip_duration_min", "fare_amount", "tip_amount", "tolls_amount", "extra", "mta_tax", "improvement_surcharge"]
    scaled = StandardScaler().fit_transform(df[R["pca_feats"]]); pca = PCA().fit(scaled); r_ = pca.explained_variance_ratio_
    R["pca"] = pd.DataFrame({"Principal Component": [f"PC{i+1}" for i in range(len(r_))], "Explained Variance %": r_ * 100, "Cumulative Variance %": r_.cumsum() * 100})
    R["n80"] = int((R["pca"]["Cumulative Variance %"] >= 80).idxmax() + 1)
    R["load"] = pd.DataFrame(pca.components_.T, index=R["pca_feats"], columns=[f"PC{i+1}" for i in range(len(r_))])
    n_pca = min(5000, len(scaled))
    idx = np.random.default_rng(42).choice(len(scaled), n_pca, replace=False)
    R["pca_s"] = pd.DataFrame(pca.transform(scaled[idx])[:, :2], columns=["PC1", "PC2"]); R["pca_s"]["is_peak"] = df.is_peak.values[idx]
    return R


# ---------------- Sidebar + data source ----------------
st.sidebar.markdown('<div class="brand">🚖 NYC Taxi Analytics</div>', unsafe_allow_html=True)
page = st.sidebar.radio("Navigate", ["Project Overview", "Exploratory Data Analysis", "Statistical Analysis", "Executive Summary"])
exclude_neg = st.sidebar.checkbox("Exclude negative fares (< $0)", value=False, help="Optional extra filter to drop negative fare_amount / total_amount rows")
up = st.sidebar.file_uploader("Or upload the Parquet file", type="parquet")
src = up or next((p for p in DATA_PATHS if Path(p).exists()), None)
if src is None:
    st.error("Dataset not found. Put `yellow_tripdata_2024-01.parquet` next to this file, edit `DATA_PATHS` at the top, or upload it from the sidebar."); st.stop()
try: R = analyse(f"{getattr(up, 'name', src)}:{getattr(up, 'size', '')}:neg={exclude_neg}", src, exclude_neg=exclude_neg)
except Exception as e: st.error(f"Could not load the dataset: {e}"); st.stop()
K, steps, SL = R["kpi"], R["steps"], R["slim"]
st.sidebar.markdown(f'<span class="chip">{K["trips"] / 1e6:.2f}M trips · ${K["revenue"] / 1e6:.1f}M revenue</span>', unsafe_allow_html=True)
st.sidebar.caption(f"Retained {steps[-1][1] / steps[0][1]:.1%} of {steps[0][1]:,} raw rows · Jan 2024")
if st.sidebar.button("↺ Reset chart selections", use_container_width=True):
    st.session_state.ver += 1; st.rerun()

# ================= PAGE 1 =================
if page == "Project Overview":
    banner("NYC Yellow Taxi Trips — January 2024", "Cleaning, exploring and statistically analysing one month of NYC taxi trips.",
           [f"{K['trips']:,} Clean Trips", f"{steps[-1][1] / steps[0][1]:.1%} Data Retained", f"${K['revenue'] / 1e6:.1f}M Total Revenue", "8 Engineered Features"])
    st.write(f"The raw data has **{steps[0][1]:,} trips** and **{R['raw_cols']} columns**. After cleaning, **{steps[-1][1]:,} trips** "
             f"remain (**{steps[-1][1] / steps[0][1]:.1%}**).")
    kpis([("Total Trips", f"{K['trips']:,}"), ("Total Revenue", f"${K['revenue'] / 1e6:.2f}M", f"Avg total ${K['avg_total']:.2f}"),
          ("Avg Fare", f"${K['fare']:.2f}", f"Median ${K['mfare']:.2f}"), ("Avg Distance", f"{K['dist']:.2f} mi", f"Median {K['mdist']:.2f} mi"),
          ("Avg Duration", f"{K['dur']:.1f} min", f"Median {K['mdur']:.1f} min")])
    kpis([("Avg Speed", f"{K['speed']:.1f} mph"), ("Peak Trips", f"{K['peak']:.1f}%"), ("Long Trips (>5 mi)", f"{K['long']:.1f}%"),
          ("Airport Trips", f"{K['airport_pct']:.2f}%"), ("Total Tips", f"${K['tips_sum'] / 1e6:.2f}M", f"{K['neg_total']:,} negative fares")])
    h, c, t = R["hourly"]["All days"], R["corr"], R["tests"][0]
    sec("Quick Insights")
    kpis([("Busiest Hour", f"{h.trips.idxmax()}:00"), ("Highest Avg Fare", f"{h.fare.idxmax()}:00 · ${h.fare.max():.0f}"),
          ("Slowest Hour", f"{h.speed.idxmin()}:00 · {h.speed.min():.1f} mph"), ("Fare vs Duration (r)", f"{c.loc['fare_amount', 'trip_duration_min']:.2f}"),
          ("Peak vs Off-Peak Fare", "Significant" if t["P"] < .05 else "Not significant")])
    sec("Project Workflow")
    rem = steps[0][1] - steps[-1][1]
    wf = [("Load", f"Parquet file<br>{steps[0][1]:,} rows × {R['raw_cols']} columns"),
          ("Clean", f"{len(steps) - 1} cleaning steps<br>{rem:,} records removed ({rem / steps[0][1]:.1%})"),
          ("Explore (EDA)", "7 analysis tabs with clickable charts and a live trip explorer"),
          ("Engineer Features", "8 new columns: duration, hour, day of week, peak and weekend flags, speed, fare per mile, distance category"),
          ("Analyse", f"{len(R['prob'])} probabilities, {len(R['tests'])} hypothesis tests and PCA")]
    st.markdown('<div class="wf">' + "".join(f'<div class="wfs" style="animation-delay:{i * .1}s"><div class="num">{i + 1}</div><b>{a}</b><span>{b}</span></div>'
                for i, (a, b) in enumerate(wf)) + '</div>', unsafe_allow_html=True)

    sec("1 · Data Cleaning: Records Before and After")
    st.caption("Click a bar to see what that cleaning step does and how many records it removed.")
    listen("step", ["f_steps"], lambda p: int(p["point_index"]))
    n, v = [s[0] for s in steps], [s[1] for s in steps]
    l, r = st.columns([3, 2])
    fig = bars(v, n, hi=hix(list(range(len(v))), st.session_state.get("step")), orientation="h", text=[f"{x:,}" for x in v], textposition="inside", textfont_color="white")
    fig.update_yaxes(autorange="reversed"); fig.update_xaxes(range=[min(v) * .9, max(v) * 1.02])
    show(fig, "Records Remaining After Each Cleaning Step", "Number of Trips", "", 400, l, key="f_steps")
    r.dataframe(pd.DataFrame({"Step": n, "Records": v, "Removed": [0] + [v[i-1] - v[i] for i in range(1, len(v))]})
                .style.format({"Records": "{:,}", "Removed": "{:,}"}), hide_index=True)
    def step_panel(i):
        sec(n[i]); rm = 0 if i == 0 else v[i - 1] - v[i]
        kpis([("Records After This Step", f"{v[i]:,}", f"{v[i] / v[0]:.1%} of the raw data"), ("Removed By This Step", f"{rm:,}", f"{rm / v[0]:.2%} of the raw data"),
              ("Total Removed So Far", f"{v[0] - v[i]:,}", f"{(v[0] - v[i]) / v[0]:.2%} of the raw data")])
        note(f"<b>Rule:</b> {RULES[n[i]]}")
    drill("step", list(range(len(v))), step_panel)
    with st.expander("Missing values in raw file & dataset columns"):
        m_df = pd.DataFrame({"Column": R["missing"].index, "Missing Rows": R["missing"].values,
                             "Share of Raw": [f"{v / steps[0][1]:.2%}" for v in R["missing"].values]})
        st.dataframe(m_df.style.format({"Missing Rows": "{:,}"}), hide_index=True, use_container_width=True)
        st.write("**All raw columns:** " + ", ".join(f"`{c}`" for c in R["columns"]))

    sec("2 · Exploratory Data Analysis: a First Look")
    l, r = st.columns([3, 2])
    fig = bars(h.index, h.trips); fig.update_xaxes(dtick=1); peak_zones(fig)
    show(fig, "Trips by Pickup Hour (shaded = peak hours 7-9 and 16-19)", "Pickup Hour", "Number of Trips", where=l)
    pt = R["peak_tbl"]
    fig = go.Figure(go.Pie(labels=pt.index, values=pt.Trip_Count, hole=.65, marker_colors=[NAVY2, ACC], textinfo="percent", sort=False))
    fig.add_annotation(text=f"<b>{K['peak']:.0f}%</b><br>Peak", showarrow=False, font=dict(size=26, color="#fff"))
    show(fig, "Peak vs Off-Peak Share of Trips", where=r)
    note("The full, clickable EDA is on the next page: Exploratory Data Analysis.")

    sec("3 · Feature Engineering: New Columns Created")
    cs = R["cat"]; tot = cs.trips.sum()
    feats = [("trip_duration_min", "Drop-off time minus pickup time, in minutes", f"Average {K['dur']:.1f} min"),
             ("pickup_hour", "Hour of the pickup time (0-23)", f"Busiest: {h.trips.idxmax()}:00"),
             ("day_of_week", "Day name of the pickup time", "Monday - Sunday"),
             ("is_peak", "Peak if the pickup hour is 7, 8, 9, 16, 17, 18 or 19, otherwise Off-Peak", f"{K['peak']:.1f}% Peak"),
             ("is_weekend", "True for Saturday and Sunday", f"{K['weekend']:.1f}% weekend trips"),
             ("speed_mph", "Trip distance divided by duration in hours", f"Average {K['speed']:.1f} mph"),
             ("fare_per_mile", "Fare amount divided by trip distance (0 if distance is 0)", f"Average ${K['fpm']:.2f} per mile"),
             ("distance_category", "Short (up to 2 mi), Medium (2-5 mi), Long (over 5 mi)", " / ".join(f"{i} {x / tot:.0%}" for i, x in cs.trips.items()))]
    st.dataframe(pd.DataFrame(feats, columns=["New Column", "How It Is Calculated", "Summary"]), hide_index=True)

# ================= PAGE 2 =================
elif page == "Exploratory Data Analysis":
    banner("Exploratory Data Analysis", "Click any chart to drill into the numbers behind it.")
    st.caption("Tip: click a bar, line point or heatmap cell to open its detailed statistics. Use Previous / Next to move between items.")
    day = st.radio("Day filter (applies to the Hourly tab and the distribution charts):", ["All days", "Weekdays", "Weekends"], horizontal=True)
    DM = SL.day.isin(DAYS[:5] if day == "Weekdays" else DAYS[5:]) if day != "All days" else pd.Series(True, index=SL.index)
    h, dd, wk, ct, pay, rt, pax = R["hourly"][day], R["daily"], R["weekly"], R["cat"], R["pay"], R["rate"], R["pax"]
    HB, ss = R["hist"][day], st.session_state
    listen("hour", ["h_trips", "h_fare", "h_dur", "h_speed"], lambda p: int(p["x"]))
    listen("wday", ["w_trips", "w_fare"], lambda p: DAYS[p["point_index"]])
    listen("date", ["d_trips"], lambda p: int(dd.index[p["point_index"]].day))
    listen("cell", ["hm"], lambda p: (str(p["y"]), int(str(p["x"]).split(":")[0])))
    listen("dcat", ["c_trips", "c_fare"], lambda p: str(ct.index[p["point_index"]]))
    for nm in ("dur", "fare", "dist"): listen("bin_" + nm, ["hb_" + nm], lambda p: int(p["point_index"]))
    listen("pay", ["p_trips", "p_tip"], lambda p: pay.index[p["point_index"]])
    listen("rate", ["r_trips", "r_fare"], lambda p: rt.index[p["point_index"]])
    listen("pax", ["x_pax"], lambda p: int(pax.index[p["point_index"]]))
    listen("puz", ["z_pu"], lambda p: int(R["pu"].index[p["point_index"]]))
    listen("doz", ["z_do"], lambda p: int(R["do"].index[p["point_index"]]))
    listen("pk", ["pk_fare", "pk_dur"], lambda p: ["Off-Peak", "Peak"][p["point_index"]])
    listen("cc", ["cm"], lambda p: (str(p["x"]), str(p["y"])))
    t1, t2, t3, t4, t5, t6, t7 = st.tabs(["Hourly", "Daily & Weekly", "Fares & Distance", "Payments & Tips", "Locations", "Correlations", "Trip Explorer"])

    with t1:
        st.caption(f"Showing: {day}"); HO = list(h.index); sh = ss.get("hour")
        fig = bars(h.index, h.trips, hi=hix(HO, sh)); fig.update_xaxes(dtick=1); peak_zones(fig)
        show(fig, "Number of Trips by Pickup Hour (shaded = peak) — click a bar", "Pickup Hour", "Number of Trips", key="h_trips")
        trips_drill("hour", HO, lambda x: f"Pickup hour {x}:00 - {x + 1}:00 ({day.lower()})", lambda x: (SL.hour == x) & DM, by="day")
        note(f"Busiest hour: {h.trips.idxmax()}:00 ({h.trips.max():,} trips). Quietest: {h.trips.idxmin()}:00 ({h.trips.min():,} trips).")
        show(glow_line(h.index, h.fare, ACC, sh), "Average Taxi Fare by Pickup Hour — click a point", "Pickup Hour", "Average Fare ($)", key="h_fare")
        show(glow_line(h.index, h.dur, "#C9D5E8", sh), "Average Trip Duration by Pickup Hour — click a point", "Pickup Hour", "Average Duration (Minutes)", key="h_dur")
        note(f"Highest average fare at {h.fare.idxmax()}:00 (${h.fare.max():.2f}); lowest at {h.fare.idxmin()}:00 (${h.fare.min():.2f}). "
             f"Longest trips start at {h.dur.idxmax()}:00 ({h.dur.max():.1f} min).")
        show(glow_line(h.index, h.speed, BLUE, sh), "Average Speed by Pickup Hour — click a point", "Pickup Hour", "Average Speed (mph)", key="h_speed")
        note(f"Traffic is slowest at {h.speed.idxmin()}:00 ({h.speed.min():.1f} mph) and fastest at {h.speed.max()}:00 ({h.speed.max():.1f} mph). "
             "Clicking any of these four charts selects the same hour.")
        sec("Peak vs Off-Peak"); s = R["peak_tbl"].loc[["Off-Peak", "Peak"]]; hp = hix(["Off-Peak", "Peak"], ss.get("pk"))
        for c, (col, ylab, k) in zip(st.columns(2), [("Average_Fare", "Average Fare ($)", "pk_fare"), ("Average_Duration", "Average Duration (Minutes)", "pk_dur")]):
            show(bars(s.index, s[col], [NAVY2, ACC], hi=hp, text=[f"{x:.2f}" for x in s[col]], textposition="outside"),
                 f"{ylab.split(' (')[0]}: Peak vs Off-Peak — click a bar", "Period", ylab, where=c, key=k)
        trips_drill("pk", ["Off-Peak", "Peak"], lambda x: f"{x} trips (whole month)", lambda x: SL.hour.isin(PEAK) if x == "Peak" else ~SL.hour.isin(PEAK), by="hour")
        note(f"Peak: ${s.Average_Fare['Peak']:.2f} and {s.Average_Duration['Peak']:.2f} min. Off-Peak: ${s.Average_Fare['Off-Peak']:.2f} and "
             f"{s.Average_Duration['Off-Peak']:.2f} min (whole month). Significance is tested on the Statistical Analysis page.")

    with t2:
        dom = [int(x.day) for x in dd.index]; sd_ = ss.get("date")
        show(bars(dd.index, dd.trips, [ACC if d.dayofweek >= 5 else NAVY2 for d in dd.index], hi=hix(dom, sd_)),
             "Trips per Day in January 2024 (light = weekend) — click a day", "Date", "Number of Trips", key="d_trips")
        trips_drill("date", dom, lambda x: f"{pd.Timestamp(2024, 1, x):%A, %d January 2024}", lambda x: SL.dom == x, by="hour")
        note(f"Busiest day: {dd.trips.idxmax():%a %d %b} ({dd.trips.max():,} trips). Quietest day: {dd.trips.idxmin():%a %d %b} ({dd.trips.min():,} trips).")
        l, r = st.columns(2); hw = hix(DAYS, ss.get("wday"))
        show(bars(wk.index, wk.trips, hi=hw), "Trips by Day of Week — click a bar", "Day", "Number of Trips", where=l, key="w_trips")
        show(bars(wk.index, wk.fare, hi=hw), "Average Fare by Day of Week — click a bar", "Day", "Average Fare ($)", where=r, key="w_fare")
        trips_drill("wday", DAYS, lambda x: f"{x}s (whole month)", lambda x: SL.day == x, by="hour")
        note(f"{wk.trips.idxmax()} has the most trips; {wk.fare.idxmax()} has the highest average fare (${wk.fare.max():.2f}).")
        H = R["heat"]; show(heat(H.values, [f"{i}:00" for i in H.columns], H.index, fmt=None), "Trips by Day of Week and Hour — click a cell", "Pickup Hour", "", 420, key="hm")
        trips_drill("cell", None, lambda x: f"{x[0]}s at {x[1]}:00", lambda x: (SL.day == x[0]) & (SL.hour == x[1]), by=None, nav=False)
        note("Brighter cells = more trips. Click a cell to see that exact day-and-hour combination.")

    with t3:
        for (name, hh), nm in zip(HB.items(), ("dur", "fare", "dist")):
            lab = name.split(" - ")[0]; sb = ss.get("bin_" + nm)
            show(hist_fig(hh, sb), lab + " Distribution — click a bar", lab, "Number of Trips", key="hb_" + nm)
            col = {"dur": "trip_duration_min", "fare": "fare_amount", "dist": "trip_distance"}[nm]; e = hh[1]; n_bins = len(hh[0])
            trips_drill("bin_" + nm, list(range(n_bins)), lambda b, e=e, lab=lab: f"{lab.split(' (')[0]} from {e[b]:.1f} to {e[b + 1]:.1f} ({day.lower()})",
                        lambda b, e=e, col=col, n_bins=n_bins: (SL[col] >= e[b]) & ((SL[col] <= e[b + 1]) if b == n_bins - 1 else (SL[col] < e[b + 1])) & DM)
        d = R["dur"]
        note(f"Durations are right-skewed (skewness {d['skew']:.2f}): mean {d['mean']:.2f} min > median {d['median']:.2f} min "
             f"(range {d['min']:.0f}–{d['max']:.0f} min, all trips). Fares above $100 and distances above 30 mi are hidden for readability; "
             f"{R['neg'][day]:,} negative fares are not drawn.")
        sec("Distance Categories (Short ≤ 2 mi, Medium ≤ 5 mi, Long > 5 mi)")
        CO = [str(i) for i in ct.index]; hc = hix(CO, ss.get("dcat")); l, r = st.columns(2)
        show(bars(CO, ct.trips, hi=hc), "Trips by Distance Category — click a bar", "Category", "Number of Trips", where=l, key="c_trips")
        show(bars(CO, ct.fare, hi=hc, text=[f"${x:.2f}" for x in ct.fare], textposition="outside"), "Average Fare by Distance Category — click a bar", "Category", "Average Fare ($)", where=r, key="c_fare")
        trips_drill("dcat", CO, lambda x: f"{x} trips", lambda x: SL.dist_cat == x)
        note(f"{R['zero_dist']:,} trips with zero distance are not in any category (as in the notebook's binning).")
        Z, xe, ye = R["density"]
        fig = go.Figure(go.Heatmap(z=Z, x=(xe[:-1] + xe[1:]) / 2, y=(ye[:-1] + ye[1:]) / 2, colorscale=[[0, "#0A1424"], [1, ACC]], colorbar=dict(title="log10(trips)")))
        show(fig, "Distance vs Fare (trip density)", "Trip Distance (Miles, up to 20)", "Fare Amount ($, 0-80)", 460)
        note("Brighter = more trips. The bright diagonal band shows fare rising with distance.")
        cp = R["comp"].sort_values(ascending=False)
        fig = go.Figure(go.Pie(labels=[c.replace("_", " ") for c in cp.index], values=cp.values, hole=.55, textinfo="percent",
                               marker_colors=["#E6EDF7", ACC, "#7BA7DB", BLUE, "#456A99", NAVY2, "#34517A", "#22385A"]))
        show(fig, "Where the Average Fare Goes (average of each charge)", h=420)
        sec("Distance Quantiles, IQR Outliers & Longest Trips")
        iq = R["iqr"]
        kpis([("Q1 (25%)", f"{iq['q1']:.2f} mi"), ("Q3 (75%)", f"{iq['q3']:.2f} mi"), ("IQR", f"{iq['iqr']:.2f} mi"),
              ("Upper Fence (Q3+1.5×IQR)", f"{iq['upper']:.2f} mi"), ("Trips Above Fence", f"{iq['outliers']:,}", f"{iq['outliers'] / K['trips']:.1%} of trips")])
        ql, qr = st.columns([1, 2])
        qdf = pd.DataFrame({"Quantile": [f"{int(q * 1000) / 10:g}%" for q in R["quantiles"].index], "Distance (mi)": R["quantiles"].values})
        ql.markdown("**Distance Quantiles**"); ql.dataframe(qdf.style.format({"Distance (mi)": "{:.2f}"}), hide_index=True, use_container_width=True)
        qr.markdown("**Top 10 Longest Cleaned Trips**")
        qr.dataframe(R["top_dist"].style.format({"trip_distance": "{:.2f}", "trip_duration_min": "{:.1f}", "fare_amount": "${:.2f}", "total_amount": "${:.2f}"}),
                     hide_index=True, use_container_width=True)

    with t4:
        PO = list(pay.index); hp = hix(PO, ss.get("pay")); l, r = st.columns(2)
        show(bars(pay.index, pay.trips, hi=hp), "Trips by Payment Type — click a bar", "Payment Type", "Number of Trips", where=l, key="p_trips")
        show(bars(pay.index, pay.tip, hi=hp, text=[f"${x:.2f}" for x in pay.tip], textposition="outside"), "Average Tip by Payment Type — click a bar", "Payment Type", "Average Tip ($)", where=r, key="p_tip")
        trips_drill("pay", PO, lambda x: f"Payment type: {x}", lambda x: SL.pay == x)
        note(f"{pay.index[0]} is the most common payment type ({pay.trips.iloc[0] / pay.trips.sum():.1%} of trips). Cash tips are generally not recorded in this dataset.")
        tp = R["tip_hour"]
        show(glow_line(tp.index, tp.values, ACC), "Tips as % of Fare by Pickup Hour (credit card trips)", "Pickup Hour", "Tip (% of fare)")
        note(f"Overall, credit-card riders tip {R['tip_all']:.1f}% of the fare. The highest share is at {tp.idxmax()}:00 ({tp.max():.1f}%).")
        XO = [int(i) for i in pax.index]
        show(bars(pax.index.astype(str), pax.values, hi=hix(XO, ss.get("pax"))), "Trips by Passenger Count — click a bar", "Passengers", "Number of Trips", key="x_pax")
        trips_drill("pax", XO, lambda x: f"Trips with {x} passenger(s)", lambda x: SL.pax == x)
        RO = list(rt.index); hr = hix(RO, ss.get("rate")); l, r = st.columns(2)
        fig = bars(rt.index, rt.trips, hi=hr); fig.update_yaxes(type="log")
        show(fig, "Trips by Rate Code (log scale) — click a bar", "Rate Code", "Number of Trips", where=l, key="r_trips")
        show(bars(rt.index, rt.fare, hi=hr, text=[f"${x:.2f}" for x in rt.fare], textposition="outside"), "Average Fare by Rate Code — click a bar", "Rate Code", "Average Fare ($)", where=r, key="r_fare")
        trips_drill("rate", RO, lambda x: f"Rate code: {x}", lambda x: SL.rate == x)
        note(f"Most trips carry {pax.idxmax()} passenger(s). Rate codes: {', '.join(rt.index[:3])} are the most common.")
        sec("Vendors & Airport vs City Trips")
        vl, vr = st.columns(2); vn, ap = R["vendor"], R["airport"]
        show(bars(vn.index, vn.trips, [ACC, NAVY2], text=[f"{x:,}" for x in vn.trips], textposition="outside"), "Trips by Taxi Vendor", "Vendor", "Trips", 340, where=vl)
        show(bars(ap.index, ap.fare, [NAVY2, ACC], text=[f"${x:.2f}" for x in ap.fare], textposition="outside"), "Average Fare: Airport vs City Trips", "Trip Type", "Average Fare ($)", 340, where=vr)
        vl.dataframe(vn.round(2).style.format({"trips": "{:,}", "fare": "${:.2f}", "tip": "${:.2f}", "dur": "{:.1f} min"}), use_container_width=True)
        vr.dataframe(ap.round(2).style.format({"trips": "{:,}", "fare": "${:.2f}", "dist": "{:.2f} mi", "dur": "{:.1f} min", "tolls": "${:.2f}"}), use_container_width=True)

    with t5:
        l, r = st.columns(2); PU, DO = [int(i) for i in R["pu"].index], [int(i) for i in R["do"].index]
        show(hbars([f"Zone {z}" for z in PU], R["pu"].values, hi=hix(PU, ss.get("puz"))), "Top 10 Pickup Zones — click a bar", "Number of Trips", "", where=l, key="z_pu")
        show(hbars([f"Zone {z}" for z in DO], R["do"].values, hi=hix(DO, ss.get("doz"))), "Top 10 Drop-off Zones — click a bar", "Number of Trips", "", where=r, key="z_do")
        def top_to(f): sec("Most common destinations from this zone"); x = f["do"].value_counts().head(5); st.dataframe(pd.DataFrame({"Drop-off Zone": x.index, "Trips": x.values}), hide_index=True)
        def top_from(f): sec("Most common origins of these trips"); x = f["pu"].value_counts().head(5); st.dataframe(pd.DataFrame({"Pickup Zone": x.index, "Trips": x.values}), hide_index=True)
        trips_drill("puz", PU, lambda x: f"Pickups in Zone {x}", lambda x: SL.pu == x, extra=top_to)
        trips_drill("doz", DO, lambda x: f"Drop-offs in Zone {x}", lambda x: SL["do"] == x, extra=top_from)
        st.markdown("**Top 10 routes (pickup zone → drop-off zone) — select a row for its statistics**")
        st.dataframe(R["routes"].style.format({"Trips": "{:,}"}), hide_index=True, on_select="rerun", selection_mode="single-row", key=kk("rt"))
        try: rows = ss[kk("rt")]["selection"]["rows"]
        except Exception: rows = []
        if rows:
            a, b = R["routes"].iloc[rows[0]][["Pickup Zone", "Drop-off Zone"]]
            panel(SL[(SL.pu == a) & (SL["do"] == b)], f"Route: Zone {a} → Zone {b}")
        note("Zone numbers follow the official NYC TLC taxi-zone lookup table (zone names are not included in the dataset).")

    with t6:
        c = R["corr"]; cols = list(c.columns)
        show(heat(c.values, cols, cols, zmin=-1, zmax=1, diverging=True), "Feature Correlation Matrix — click a cell", h=660, key="cm")
        def corr_panel(cur):
            a, b = cur; sec(f"{a} vs {b}")
            if a not in c.columns or b not in c.columns: return
            r_ = c.loc[a, b]; cs = R["corr_s"]
            s_ = "Very strong" if abs(r_) > .8 else "Strong" if abs(r_) > .6 else "Moderate" if abs(r_) > .4 else "Weak" if abs(r_) > .2 else "Very weak"
            kpis([("Correlation (r)", f"{r_:.3f}"), ("Strength", s_ if a != b else "Same feature"), ("Direction", "Positive" if r_ > 0 else "Negative")])
            if a != b:
                lx, hx = cs[a].quantile([.005, .995]); ly, hy = cs[b].quantile([.005, .995])
                c2 = cs[cs[a].between(lx, hx) & cs[b].between(ly, hy)]; fig = go.Figure()
                fig.add_scattergl(x=c2[a], y=c2[b], mode="markers", marker=dict(size=5, color=ACC, opacity=.5), name="Trips")
                try: m = np.polyfit(c2[a], c2[b], 1); xs = np.array([lx, hx]); fig.add_scatter(x=xs, y=m[0] * xs + m[1], mode="lines", line=dict(color="#fff", width=3), name="Trend")
                except Exception: pass
                show(fig, f"{b} vs {a} (random sample of 5,000 trips, extreme 1% hidden)", a, b, 420)
            note(f"r = {r_:.3f}: a {s_.lower()} {'positive' if r_ > 0 else 'negative'} relationship. Correlation shows features move together; it does not prove one causes the other.")
        drill("cc", None, corr_panel, nav=False)
        pairs = c.where(np.triu(np.ones(c.shape), 1).astype(bool)).stack().rename("Correlation").reset_index()
        pairs.columns = ["Feature 1", "Feature 2", "Correlation"]; pairs = pairs.reindex(pairs.Correlation.abs().sort_values(ascending=False).index).head(8)
        st.markdown("**Strongest relationships**"); st.dataframe(pairs.style.format({"Correlation": "{:.3f}"}), hide_index=True)

    with t7:
        a, b, c2, d2 = st.columns(4)
        hr = a.slider("Pickup hour", 0, 23, (0, 23)); days = b.multiselect("Day of week", DAYS, DAYS)
        pays = c2.multiselect("Payment type", list(SL.pay.cat.categories), list(SL.pay.cat.categories))
        cats = d2.multiselect("Distance category", list(SL.dist_cat.cat.categories), list(SL.dist_cat.cat.categories))
        e2, f2, g2, h2 = st.columns(4)
        wk_opt = e2.radio("Day type", ["All", "Weekdays", "Weekends"], horizontal=True)
        ap_opt = f2.radio("Trip location", ["All", "Airport", "City"], horizontal=True)
        vends = g2.multiselect("Vendor", list(SL.vendor.cat.categories), list(SL.vendor.cat.categories))
        min_f, max_f = int(np.floor(SL.fare_amount.min())), int(np.ceil(SL.fare_amount.max()))
        fare_rng = h2.slider("Fare range ($)", min_f, max_f, (min_f, max_f))
        mask = (SL.hour.between(*hr) & SL.day.isin(days) & SL.pay.isin(pays) & SL.dist_cat.isin(cats)
                & SL.vendor.isin(vends) & SL.fare_amount.between(*fare_rng))
        if wk_opt == "Weekdays": mask &= ~SL.day.isin(DAYS[5:])
        elif wk_opt == "Weekends": mask &= SL.day.isin(DAYS[5:])
        if ap_opt == "Airport": mask &= SL.airport
        elif ap_opt == "City": mask &= ~SL.airport
        f = SL[mask]
        if f.empty: st.warning("No trips match these filters.")
        else:
            kpis([("Matching Trips", f"{len(f):,}", f"{len(f) / len(SL):.1%} of all trips"),
                  ("Total Revenue", f"${f.total_amount.sum() / 1e6:.2f}M", f"Avg total ${f.total_amount.mean():.2f}"),
                  ("Avg Fare", f"${f.fare_amount.mean():.2f}", f"Avg tip ${f.tip.mean():.2f}"),
                  ("Avg Distance", f"{f.trip_distance.mean():.2f} mi"), ("Avg Duration", f"{f.trip_duration_min.mean():.1f} min")])
            hs = f.groupby("hour", observed=True).agg(trips=("fare_amount", "count"), avg_fare=("fare_amount", "mean")).reindex(range(24), fill_value=0)
            l, r = st.columns(2)
            show(bars(hs.index, hs.trips), "Trips by Hour (filtered)", "Pickup Hour", "Number of Trips", where=l)
            f_hist = f.fare_amount[f.fare_amount.between(0, 100)]
            if len(f_hist) > 0:
                show(hist_fig(np.histogram(f_hist, bins=50)), "Fare Distribution (filtered, $0-$100)", "Fare Amount ($)", "Number of Trips", where=r)
            else:
                r.info("No fares between $0 and $100 in this filtered slice.")
            l2, r2 = st.columns(2)
            p_sub = f.pay.value_counts(); p_sub = p_sub[p_sub > 0]
            show(go.Figure(go.Pie(labels=p_sub.index, values=p_sub.values, hole=.55, textinfo="percent")), "Payment Mix (filtered)", h=320, where=l2)
            rt_sub = (f.pu.astype("int64") * 1000 + f["do"]).value_counts().head(5)
            r2.markdown("**Top 5 Routes in Filtered Slice**")
            r2.dataframe(pd.DataFrame({"Pickup Zone": rt_sub.index // 1000, "Drop-off Zone": rt_sub.index % 1000, "Trips": rt_sub.values}).style.format({"Trips": "{:,}"}),
                         hide_index=True, use_container_width=True)
            sec("Sample Matching Trips")
            s1, s2 = st.columns([2, 1])
            sort_col = s1.selectbox("Sort sample by", ["fare_amount", "trip_distance", "trip_duration_min", "speed", "tip"])
            n_rows = s2.slider("Rows to display", 10, 100, 20, 10)
            sample_df = f.nlargest(n_rows, sort_col)[["day", "hour", "vendor", "pay", "pu", "do", "trip_distance", "trip_duration_min", "fare_amount", "tip", "total_amount"]]
            st.dataframe(sample_df, hide_index=True, use_container_width=True)
            dl1, dl2 = st.columns(2)
            dl1.download_button("Download hourly summary (CSV)", hs.round(2).to_csv().encode(), "hourly_summary.csv", "text/csv", use_container_width=True)
            dl2.download_button("Download sample trips (CSV)", sample_df.to_csv(index=False).encode(), "sample_trips.csv", "text/csv", use_container_width=True)

# ================= PAGE 3 =================
elif page == "Statistical Analysis":
    banner("Statistical Analysis", "Probabilities, hypothesis tests and PCA — click a bar or select a row for the details.")
    P, A, ss = R["prob"], R["pca"], st.session_state
    listen("prob", ["pr"], lambda p: P.Event.iloc[p["point_index"]])
    listen("pc", ["pca_bar"], lambda p: int(p["point_index"]))
    sec("1 · Probability Calculations"); PE = list(P.Event); l, r = st.columns([3, 2])
    show(hbars(P.Event, P.Percentage, "{:.2f}%", hi=hix(PE, ss.get("prob"))), "Probability of Each Event (%) — click a bar", "Probability (%)", "", 440, l, key="pr")
    r.dataframe(P[["Event", "Probability", "Percentage"]].style.format({"Probability": "{:.4f}", "Percentage": "{:.2f}"}), hide_index=True, height=420)
    def prob_panel(ev):
        x = P.set_index("Event").loc[ev]; sec(ev)
        kpis([("Probability", f"{x.Percentage:.2f}%"), ("Matching Trips", f"{int(x.Count):,}"), ("Out Of", f"{int(x.Total):,}")])
        l2, r2 = st.columns(2)
        fig = go.Figure(go.Pie(labels=["Event happens", "Does not"], values=[x.Count, x.Total - x.Count], hole=.65, marker_colors=[ACC, NAVY2], textinfo="percent", sort=False))
        show(fig, "Event vs Rest", h=300, where=l2); r2.write(""); r2.markdown(f"**Meaning:** {x.Meaning}"); r2.markdown(f"**Calculation:** {int(x.Count):,} ÷ {int(x.Total):,} = {x.Probability:.4f}")
    drill("prob", PE, prob_panel)
    p = P.set_index("Event").Probability * 100
    note(f"{p['P(Peak Trip)']:.2f}% of trips are peak trips. {p['P(Fare > $20)']:.2f}% of fares exceed $20 — {p['P(Fare > $20 | Peak)']:.2f}% "
         f"among peak trips vs {p['P(Fare > $20 | Off-Peak)']:.2f}% off-peak, and {p['P(Fare > $20 | Weekday)']:.2f}% on weekdays vs {p['P(Fare > $20 | Weekend)']:.2f}% on weekends. "
         f"Long trips (>5 mi): {p['P(Long Trip)']:.2f}%. Credit cards pay {p['P(Paid by Credit Card)']:.1f}% of trips and {p['P(Tip > 0 | Credit Card)']:.1f}% of those include a tip.")
    sec("2 · Descriptive Statistics")
    st.dataframe(R["desc"].style.format("{:,.3f}"))
    S = R["peak_tbl"].round(2); S.columns = ["Trip Count", "Average Fare ($)", "Median Fare ($)", "Average Distance (mi)", "Average Duration (min)"]
    st.markdown("**Peak vs Off-Peak summary**"); st.dataframe(S.style.format({"Trip Count": "{:,}"}))
    sec("3 · Hypothesis Test: Is the Peak vs Off-Peak Fare Difference Real?"); t = R["tests"][0]
    st.write("**H0:** mean peak fare = mean off-peak fare.  **H1:** they are different.  **Test:** Welch's t-test, α = 0.05.")
    kpis([("Peak Mean Fare", f"${t['A']:.2f}"), ("Off-Peak Mean Fare", f"${t['B']:.2f}"), ("T-statistic", f"{t['Statistic']:.2f}"), ("P-value", fp(t["P"]))])
    l, r = st.columns([3, 2]); fig = go.Figure()
    for (n_, (dens, e)), col in zip(R["overlay"].items(), [ACC, NAVY2]):
        fig.add_scatter(x=(e[:-1] + e[1:]) / 2, y=dens, name=n_, mode="lines", line=dict(color=col, width=3), fill="tozeroy")
    fig.update_layout(legend=dict(orientation="h", y=-0.2))
    show(fig, "Fare Distribution: Peak vs Off-Peak (density, $0-$80)", "Fare Amount ($)", "Density", where=l)
    size = lambda e: "negligible" if abs(e) < .2 else "small" if abs(e) < .5 else "medium" if abs(e) < .8 else "large"
    with r:
        if t["P"] < 0.05: st.success("Reject H0 — the difference is statistically significant.")
        else: st.info("Fail to reject H0 — no statistically significant difference.")
        st.write(f"p-value = **{fp(t['P'])}**. Peak fares are {'lower' if t['A'] < t['B'] else 'higher'} by about **${abs(t['A'] - t['B']):.2f}**, "
                 f"and the effect size (Cohen's d = {t['Effect']:.2f}) is **{size(t['Effect'])}**. With millions of trips even a tiny difference is statistically significant, "
                 "so always read the p-value together with the effect size.")
    sec("4 · More Hypothesis Tests (α = 0.05) — select a row for the details")
    T = pd.DataFrame([{"Test": x["Test"], "Statistic": round(x["Statistic"], 2), "P-value": fp(x["P"]), "Effect size": f"{x['EffectName']} = {x['Effect']:.3f}",
                       "Decision": "Reject H0" if x["P"] < .05 else "Fail to reject H0"} for x in R["tests"]])
    st.dataframe(T, hide_index=True, on_select="rerun", selection_mode="single-row", key=kk("tt"))
    try: rows = ss[kk("tt")]["selection"]["rows"]
    except Exception: rows = []
    if rows:
        x = R["tests"][rows[0]]; rej = x["P"] < .05; sec(x["Test"]); st.write(f"**H0:** {x['H0']}")
        kpis([("Statistic", f"{x['Statistic']:.2f}"), ("P-value", fp(x["P"])), (x["EffectName"], f"{x['Effect']:.3f}"), ("Decision", "Reject H0" if rej else "Fail to reject H0")])
        if x["A"] is not None: st.write(f"Mean {x['la']} = **{x['A']:.2f}**, mean {x['lb']} = **{x['B']:.2f}** (difference {x['A'] - x['B']:+.2f}). Effect size is **{size(x['Effect'])}**.")
        elif x["EffectName"] == "eta-squared": st.write(f"Distance category explains **{x['Effect']:.0%}** of the variation in fare.")
        else: st.write(f"r = **{x['Statistic']:.3f}**: a {'strong' if abs(x['Statistic']) > .6 else 'moderate' if abs(x['Statistic']) > .3 else 'weak'} {'positive' if x['Statistic'] > 0 else 'negative'} relationship.")
        note(f"p = {fp(x['P'])} is {'below' if rej else 'above'} 0.05, so we {'reject' if rej else 'fail to reject'} H0: the data {'do' if rej else 'do not'} show a real effect. "
             "A significant p-value only says an effect exists; the effect size tells you whether it is large enough to matter.")
    else: st.caption("Select a row in the table above to see the explanation of that test.")
    sec("5 · Principal Component Analysis (PCA)")
    st.write("**Features (standardised):** " + ", ".join(R["pca_feats"])); l, r = st.columns([3, 2])
    fig = bars(A["Principal Component"], A["Explained Variance %"], hi=ss.get("pc"), name="Explained variance")
    fig.add_scatter(x=A["Principal Component"], y=A["Cumulative Variance %"], name="Cumulative", mode="lines+markers", line=dict(color="#fff", width=3))
    fig.add_hline(y=80, line_dash="dash", line_color=GRAY, annotation_text="80%"); fig.update_layout(legend=dict(orientation="h", y=-0.2))
    show(fig, "PCA Scree Plot — click a component", "Principal Component", "Explained Variance (%)", where=l, key="pca_bar")
    kept = A.iloc[R["n80"] - 1, 2]
    g = go.Figure(go.Indicator(mode="gauge+number", value=kept, number=dict(suffix="%", valueformat=".1f"),
        gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=ACC), bgcolor="rgba(255,255,255,.06)", threshold=dict(line=dict(color="#fff", width=4), value=80))))
    show(g, f"Variance kept by {R['n80']} components", h=260, where=r)
    r.dataframe(A.style.format({"Explained Variance %": "{:.2f}", "Cumulative Variance %": "{:.2f}"}), hide_index=True)
    def pc_panel(i):
        sec(f"PC{i + 1}"); ld = R["load"][f"PC{i + 1}"].sort_values(key=abs, ascending=False)
        kpis([("Explained Variance", f"{A.iloc[i, 1]:.2f}%"), ("Cumulative Variance", f"{A.iloc[i, 2]:.2f}%"), ("Needed for 80%?", "Yes" if i < R["n80"] else "No")])
        fig = bars(ld.index, ld.values, [ACC if v > 0 else GRAY for v in ld.values]); show(fig, f"What PC{i + 1} is made of (loadings)", "Feature", "Loading", 320)
        note(f"PC{i + 1} is driven mostly by {', '.join(ld.index[:3])}. Positive and negative loadings pull the component in opposite directions.")
    drill("pc", list(range(len(A))), pc_panel)
    note(f"PC1 alone explains {A.iloc[0, 1]:.2f}%. {R['n80']} components keep ≥ 80% of the information ({kept:.2f}%), reducing {len(R['pca_feats'])} features to {R['n80']}.")
    L = R["load"].iloc[:, :3]; l, r = st.columns(2)
    show(heat(L.values, L.columns, L.index, zmin=-1, zmax=1, diverging=True), "PCA Loadings (how each feature builds PC1-PC3)", h=420, where=l)
    S2 = R["pca_s"]; fig = go.Figure()
    for n_, col in [("Off-Peak", NAVY2), ("Peak", ACC)]:
        d = S2[S2.is_peak == n_]; fig.add_scattergl(x=d.PC1, y=d.PC2, mode="markers", name=n_, marker=dict(size=5, color=col, opacity=.6))
    fig.update_layout(legend=dict(orientation="h", y=-0.2))
    show(fig, "Trips in PCA Space (random sample of 5,000)", "PC1", "PC2", 420, r)

# ================= PAGE 4 =================
else:
    banner("Executive Summary & Report", "Key findings synthesized from 2.79M cleaned NYC Yellow Taxi trips (January 2024).",
           [f"{K['trips']:,} Trips", f"${K['revenue'] / 1e6:.1f}M Revenue", f"{R['n80']} PCs = {R['pca'].iloc[R['n80'] - 1, 2]:.1f}% Variance"])
    h, c, t, p = R["hourly"]["All days"], R["corr"], R["tests"][0], R["prob"].set_index("Event").Probability * 100
    kept = R["pca"].iloc[R['n80'] - 1, 2]
    cards = [
        ("1. Demand & Rush-Hour Dynamics",
         f"Evening peak demand dominates NYC taxi activity: <b>{h.trips.idxmax()}:00</b> is the busiest hour ({h.trips.max():,} trips), while <b>{h.trips.idxmin()}:00</b> is the quietest. "
         f"Overall, <b>{K['peak']:.1f}%</b> of all trips occur during defined peak hours (7–9 AM & 4–7 PM)."),
        ("2. Peak vs Off-Peak Fare Paradox",
         f"Mean peak fare (<b>${t['A']:.2f}</b>) is slightly lower than off-peak (<b>${t['B']:.2f}</b>) by ${abs(t['A'] - t['B']):.2f}. "
         f"Although Welch's t-test is statistically significant (p = {fp(t['P'])}), the effect size is negligible (Cohen's d = {t['Effect']:.2f}) — driven by short weekday commutes vs longer off-peak/airport rides."),
        ("3. Distance Drives Fares",
         f"Trip distance shows a near-linear correlation with fare amount (<b>r = {c.loc['trip_distance', 'fare_amount']:.2f}</b>), while trip duration also correlates strongly "
         f"(<b>r = {c.loc['fare_amount', 'trip_duration_min']:.2f}</b>). Airport trips ({K['airport_pct']:.2f}%) average <b>${R['airport'].loc['Airport Trip', 'fare']:.2f}</b> vs ${R['airport'].loc['City Trip', 'fare']:.2f} in the city."),
        ("4. Payments & Tipping",
         f"Credit cards account for <b>{p['P(Paid by Credit Card)']:.1f}%</b> of trips, with <b>{p['P(Tip > 0 | Credit Card)']:.1f}%</b> leaving a recorded tip "
         f"(averaging <b>{R['tip_all']:.1f}%</b> of the fare). Total recorded tips reached <b>${K['tips_sum'] / 1e6:.2f}M</b>."),
        ("5. Skewed Durations & Outliers",
         f"Trip duration is strongly right-skewed (skewness <b>{R['dur']['skew']:.2f}</b>; mean {K['dur']:.1f} min > median {K['mdur']:.1f} min). "
         f"Using the IQR rule (upper fence {R['iqr']['upper']:.2f} mi), <b>{R['iqr']['outliers']:,}</b> long-tail rides exceed the fence."),
        ("6. PCA Dimensionality Reduction",
         f"Standardizing 8 numeric trip features shows that <b>{R['n80']} principal components</b> capture <b>{kept:.2f}%</b> of total variance "
         f"(PC1 alone explains {R['pca'].iloc[0, 1]:.2f}%), compressing 8 dimensions to {R['n80']} with minimal information loss."),
    ]
    for row in (cards[:3], cards[3:]):
        for col, (title, body) in zip(st.columns(3), row):
            col.markdown(f'<div class="icard"><h4>{title}</h4><p>{body}</p></div>', unsafe_allow_html=True)

    sec("Download Full Summary Report")
    report_md = f"""# NYC Yellow Taxi Trips — January 2024 Executive Report

- **Raw records:** {steps[0][1]:,} ({R['raw_cols']} columns)
- **Cleaned records:** {K['trips']:,} ({steps[-1][1] / steps[0][1]:.2%} retained)
- **Total Revenue:** ${K['revenue']:,.2f} (Avg total ${K['avg_total']:.2f})
- **Total Tips:** ${K['tips_sum']:,.2f}
- **Average / Median Fare:** ${K['fare']:.2f} / ${K['mfare']:.2f}
- **Average / Median Distance:** {K['dist']:.2f} mi / {K['mdist']:.2f} mi
- **Average / Median Duration:** {K['dur']:.2f} min / {K['mdur']:.2f} min
- **Average Speed:** {K['speed']:.2f} mph

## Key Statistical Findings
- **Busiest Hour:** {h.trips.idxmax()}:00 ({h.trips.max():,} trips) | **Quietest Hour:** {h.trips.idxmin()}:00 ({h.trips.min():,} trips)
- **Peak vs Off-Peak Fare (Welch's t-test):** Peak = ${t['A']:.2f}, Off-Peak = ${t['B']:.2f}, t = {t['Statistic']:.2f}, p = {fp(t['P'])}, Cohen's d = {t['Effect']:.3f}
- **Distance vs Fare Correlation:** r = {c.loc['trip_distance', 'fare_amount']:.3f}
- **Credit Card Usage & Tipping:** {p['P(Paid by Credit Card)']:.1f}% credit card; {p['P(Tip > 0 | Credit Card)']:.1f}% tipped (avg {R['tip_all']:.1f}% of fare)
- **PCA:** {R['n80']} components retain {kept:.2f}% of variance across {len(R['pca_feats'])} standardized features
"""
    st.download_button("Download Executive Report (.md)", report_md.encode("utf-8"), "NYC_Taxi_Jan2024_Report.md", "text/markdown")
