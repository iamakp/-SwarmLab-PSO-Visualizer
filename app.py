import time
import numpy as np
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(page_title="SwarmLab | PSO Dashboard", page_icon="🟣", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
:root{--bg:#090a13;--panel:#171923;--panel2:#1d1f2c;--line:#2b2e40;--muted:#a3a6b8;--purple:#9b5cff;--pink:#d5a0ff}
html,body,[class*="css"]{font-family:'Manrope',sans-serif}
.stApp{
 background:
 radial-gradient(ellipse at 16% 3%,rgba(142,76,255,.28),transparent 34%),
 radial-gradient(ellipse at 88% 16%,rgba(91,54,180,.25),transparent 32%),
 linear-gradient(145deg,#101225 0%,#080a12 48%,#17102b 100%);
 color:#f5f3ff;
}
.block-container{max-width:1450px;padding-top:1.2rem;padding-bottom:2.5rem}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#141526,#0c0e19);border-right:1px solid #292b40}
[data-testid="stSidebar"] .block-container{padding-top:1.4rem}
.hero{
 border:1px solid rgba(190,153,255,.25);border-radius:22px;padding:25px 30px;
 background:linear-gradient(105deg,rgba(49,35,89,.85),rgba(26,25,48,.92) 52%,rgba(69,37,107,.65));
 box-shadow:0 20px 55px rgba(0,0,0,.25);position:relative;overflow:hidden
}
.hero:after{content:"";position:absolute;width:330px;height:330px;right:-80px;top:-170px;border-radius:50%;background:radial-gradient(circle,rgba(183,124,255,.30),transparent 68%)}
.kicker{font:500 10px 'DM Mono';letter-spacing:2px;color:#c9a5ff;text-transform:uppercase}
.hero h1{font-size:clamp(32px,4vw,48px);font-weight:800;letter-spacing:-1.5px;margin:8px 0;color:#fff}
.hero p{color:#c1bfd1;font-size:14px;max-width:760px;line-height:1.65;margin:0}
.chips{display:flex;gap:8px;flex-wrap:wrap;margin-top:16px}
.chip{font:10px 'DM Mono';color:#e5d5ff;border:1px solid #5b477d;background:#241b39;border-radius:30px;padding:6px 10px}
.section{margin:20px 0 10px}
.section h2{font-size:20px;font-weight:800;color:#f7f3ff;margin:0}
.section p{font-size:12px;color:#a5a4b8;margin:4px 0 0}
.metric{background:linear-gradient(145deg,#1b1d29,#151722);border:1px solid #303244;border-radius:16px;padding:15px 17px;min-height:103px;box-shadow:0 8px 24px rgba(0,0,0,.18)}
.metric-label{font:10px 'DM Mono';letter-spacing:1.2px;color:#aaa9ba}
.metric-value{font-size:26px;font-weight:800;color:#fff;margin-top:8px}
.metric-note{font-size:10px;color:#c4a0ff;margin-top:3px}
.panel{background:linear-gradient(145deg,#1b1d2a,#151722);border:1px solid #303244;border-radius:17px;padding:17px 18px}
.panel h3{font-size:14px;font-weight:800;color:#f4efff;margin:0 0 7px}
.panel p{font-size:12px;line-height:1.65;color:#b0afc1;margin:0}
div.stButton>button{background:linear-gradient(100deg,#8b43ef,#b45cff);color:white;border:1px solid #b88aff;border-radius:11px;font-weight:800;min-height:42px;box-shadow:0 6px 18px rgba(139,67,239,.22)}
div.stButton>button:hover{color:white;border-color:#e0c5ff;box-shadow:0 0 20px rgba(177,112,255,.35)}
.stTabs [data-baseweb="tab-list"]{gap:8px;border-bottom:1px solid #343044}
.stTabs [data-baseweb="tab"]{color:#aaa8bd;padding:10px 14px}
.stTabs [aria-selected="true"]{color:#d7b8ff!important}
div[data-testid="stSlider"] label,div[data-testid="stSelectbox"] label{color:#d7d2e6!important;font-weight:600}
hr{border-color:#343044}
footer{visibility:hidden}
</style>
""", unsafe_allow_html=True)

# PSO functions
def objective(points, name):
    x, y = points[..., 0], points[..., 1]
    if name == "Sphere": return x*x + y*y
    if name == "Rastrigin": return 20 + x*x - 10*np.cos(2*np.pi*x) + y*y - 10*np.cos(2*np.pi*y)
    return (x*x+y-11)**2 + (x+y*y-7)**2

def run_pso(n, iterations, w, c1, c2, name, seed):
    rng = np.random.default_rng(seed)
    lim = {"Sphere":5.0,"Rastrigin":5.12,"Himmelblau":6.0}[name]
    pos = rng.uniform(-lim,lim,(n,2))
    vel = rng.uniform(-1,1,(n,2))
    pbest = pos.copy()
    pfit = objective(pos,name)
    idx = int(np.argmin(pfit))
    gbest = pbest[idx].copy()
    gfit = float(pfit[idx])
    frames=[pos.copy()]; bests=[gfit]; best_positions=[gbest.copy()]
    for _ in range(iterations):
        r1,r2=rng.random((n,2)),rng.random((n,2))
        vel=w*vel+c1*r1*(pbest-pos)+c2*r2*(gbest-pos)
        vel=np.clip(vel,-lim*.35,lim*.35)
        pos=np.clip(pos+vel,-lim,lim)
        scores=objective(pos,name)
        improved=scores<pfit
        pbest[improved]=pos[improved]; pfit[improved]=scores[improved]
        idx=int(np.argmin(pfit))
        if pfit[idx]<gfit:
            gfit=float(pfit[idx]); gbest=pbest[idx].copy()
        frames.append(pos.copy()); bests.append(gfit); best_positions.append(gbest.copy())
    return frames,np.array(bests),np.array(best_positions),gbest,gfit,lim

def landscape(name, lim, positions, best, iteration, total):
    axis=np.linspace(-lim,lim,115); xx,yy=np.meshgrid(axis,axis)
    zz=objective(np.stack([xx,yy],axis=-1),name)
    fig=go.Figure()
    fig.add_trace(go.Heatmap(
        x=axis,y=axis,z=zz,
        colorscale=[[0,"#30145a"],[.25,"#56318b"],[.5,"#8050c5"],[.75,"#b16af0"],[1,"#f0b7ff"]],
        opacity=.96,showscale=False
    ))
    # grid-like particle glow
    fig.add_trace(go.Scatter(x=positions[:,0],y=positions[:,1],mode="markers",name="Particles",
        marker=dict(size=11,color="#f2eaff",line=dict(color="#a66aff",width=1.4),opacity=.96),
        hovertemplate="x₁ %{x:.3f}<br>x₂ %{y:.3f}<extra>Particle</extra>"))
    fig.add_trace(go.Scatter(x=[best[0]],y=[best[1]],mode="markers",name="Global best",
        marker=dict(size=20,color="#ff77bd",symbol="star",line=dict(color="white",width=1.5))))
    fig.update_layout(height=520,margin=dict(l=10,r=10,t=35,b=10),
        paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#c9c2d8",family="Manrope"),
        title=dict(text=f"PARTICLE SEARCH MAP  ·  ITERATION {iteration}/{total}",x=.02,font=dict(size=11,color="#c9a5ff")),
        xaxis=dict(title="Position X₁",gridcolor="rgba(255,255,255,.08)",zerolinecolor="#6d5b88"),
        yaxis=dict(title="Position X₂",gridcolor="rgba(255,255,255,.08)",zerolinecolor="#6d5b88",scaleanchor="x"),
        legend=dict(orientation="h",y=1.08,x=0))
    return fig

def convergence(curve):
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=np.arange(len(curve)),y=curve,mode="lines",
        line=dict(color="#bd83ff",width=3),fill="tozeroy",fillcolor="rgba(169,103,255,.13)"))
    fig.update_layout(height=320,margin=dict(l=10,r=10,t=15,b=10),
        paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#c9c2d8"),xaxis=dict(title="Iteration",gridcolor="rgba(255,255,255,.07)"),
        yaxis=dict(title="Best fitness",type="log" if np.all(curve>0) else "linear",gridcolor="rgba(255,255,255,.07)"))
    return fig

# Sidebar
st.sidebar.markdown("## 🟣 SwarmLab")
st.sidebar.markdown("<div class='kicker'>PSO OPTIMIZATION STUDIO</div>",unsafe_allow_html=True)
st.sidebar.markdown("---")
st.sidebar.markdown("### Simulation controls")
func=st.sidebar.selectbox("Objective function",["Sphere","Rastrigin","Himmelblau"])
n=st.sidebar.slider("Particle population",8,70,28,2)
iterations=st.sidebar.slider("Iterations",20,120,60,5)
w=st.sidebar.slider("Inertia weight · w",.10,1.20,.72,.01)
c1=st.sidebar.slider("Cognitive coefficient · c₁",0.0,3.0,1.55,.05)
c2=st.sidebar.slider("Social coefficient · c₂",0.0,3.0,1.75,.05)
seed=st.sidebar.number_input("Random seed",0,9999,9)
st.sidebar.markdown("---")
st.sidebar.markdown("<div class='panel'><h3>✨ Presentation tip</h3><p>Switch to Rastrigin to show multiple local minima. Use Play Animation to demonstrate how the swarm searches the landscape.</p></div>",unsafe_allow_html=True)

config=(func,n,iterations,w,c1,c2,int(seed))
if st.session_state.get("config")!=config:
    st.session_state.result=run_pso(n,iterations,w,c1,c2,func,int(seed))
    st.session_state.config=config
frames,curve,best_history,best_pos,best_fit,lim=st.session_state.result

# Header
st.markdown("""
<div class="hero">
 <div class="kicker">COMPUTATIONAL INTELLIGENCE · INTERACTIVE LAB</div>
 <h1>Swarm<span style="color:#c18aff">Lab</span> <span style="font-size:22px;color:#a5a0b9">/ PARTICLE SWARM OPTIMIZATION</span></h1>
 <p>A visual playground for nature-inspired optimization. Tune the swarm, explore mathematical landscapes, and watch particles collaborate to discover better solutions.</p>
 <div class="chips"><span class="chip">● SYSTEM READY</span><span class="chip">2D SEARCH SPACE</span><span class="chip">LIVE PARTICLE SIMULATION</span><span class="chip">INTERACTIVE PARAMETERS</span></div>
</div>
""",unsafe_allow_html=True)

st.markdown("<div style='height:16px'></div>",unsafe_allow_html=True)
m1,m2,m3,m4=st.columns(4)
for col,label,value,note in [
    (m1,"BEST FITNESS",f"{best_fit:.5g}","Lower value is better"),
    (m2,"BEST X₁",f"{best_pos[0]:.4f}","Best coordinate"),
    (m3,"BEST X₂",f"{best_pos[1]:.4f}","Best coordinate"),
    (m4,"ACTIVE PARTICLES",str(n),f"{iterations} iterations")
]:
    col.markdown(f"<div class='metric'><div class='metric-label'>{label}</div><div class='metric-value'>{value}</div><div class='metric-note'>{note}</div></div>",unsafe_allow_html=True)

tab1,tab2,tab3=st.tabs(["🟣  Simulation dashboard","📈  Analytics & results","🧠  PSO learning zone"])
with tab1:
    st.markdown("<div class='section'><h2>Swarm activity</h2><p>Inspect particle positions or play the optimization sequence.</p></div>",unsafe_allow_html=True)
    cplay,cspeed,cinfo=st.columns([1.1,1,2])
    with cplay: play=st.button("▶  PLAY ANIMATION",use_container_width=True)
    with cspeed: speed=st.selectbox("Animation speed",["Fast","Normal","Slow"],index=1)
    with cinfo: st.markdown("<div style='padding:12px;color:#b5a9ca;font-size:12px'>● Lavender dots: particles &nbsp; ★ Pink star: global best</div>",unsafe_allow_html=True)
    chart=st.empty(); state=st.empty(); progress=st.empty()
    if play:
        wait={"Fast":.04,"Normal":.09,"Slow":.18}[speed]
        bar=progress.progress(0,text="Starting particle swarm...")
        for i in range(len(frames)):
            chart.plotly_chart(landscape(func,lim,frames[i],best_history[i],i,iterations),
                use_container_width=True,config={"displayModeBar":False},key=f"motion_{i}")
            state.markdown(f"<div class='panel'><div class='kicker'>LIVE ITERATION</div><h3 style='font-size:22px;margin:5px 0'>{i} / {iterations}</h3><p>Best fitness so far: <b style='color:#d4aaff'>{curve[i]:.7g}</b></p></div>",unsafe_allow_html=True)
            bar.progress((i+1)/len(frames),text=f"Optimization progress · {i}/{iterations}")
            time.sleep(wait)
        progress.success("Optimization completed.")
    else:
        frame=st.slider("Explore iteration",0,iterations,iterations)
        chart.plotly_chart(landscape(func,lim,frames[frame],best_history[frame],frame,iterations),
            use_container_width=True,config={"displayModeBar":False})
        state.markdown(f"<div class='panel'><div class='kicker'>SELECTED ITERATION</div><h3 style='font-size:22px;margin:5px 0'>{frame} / {iterations}</h3><p>Best fitness so far: <b style='color:#d4aaff'>{curve[frame]:.7g}</b></p></div>",unsafe_allow_html=True)
    st.caption("The colour map represents the objective function. Particle positions are recalculated by the PSO velocity and position equations.")
with tab2:
    st.markdown("<div class='section'><h2>Optimization analytics</h2><p>See how the best-known fitness changes throughout the run.</p></div>",unsafe_allow_html=True)
    st.plotly_chart(convergence(curve),use_container_width=True,config={"displayModeBar":False})
    a,b=st.columns(2)
    with a: st.markdown(f"<div class='panel'><h3>🏆 Best solution</h3><p>Objective: <b>{func}</b><br>Coordinates: <b>({best_pos[0]:.5f}, {best_pos[1]:.5f})</b><br>Fitness: <b>{best_fit:.8g}</b></p></div>",unsafe_allow_html=True)
    with b: st.markdown(f"<div class='panel'><h3>📉 Improvement</h3><p>Starting best: <b>{curve[0]:.7g}</b><br>Final best: <b>{curve[-1]:.7g}</b><br>Absolute improvement: <b>{curve[0]-curve[-1]:.7g}</b></p></div>",unsafe_allow_html=True)
    st.info("Experiment: change particle population or PSO coefficients and compare the final fitness and convergence curve.")
with tab3:
    st.markdown("<div class='section'><h2>Understand the algorithm</h2><p>Particle Swarm Optimization is inspired by collective movement in bird flocks and fish schools.</p></div>",unsafe_allow_html=True)
    cols=st.columns(3)
    for col,title,desc in [
        (cols[0],"🐦 Particle","A candidate solution whose position is a point in the search space."),
        (cols[1],"🧠 PBest","The best position an individual particle has visited."),
        (cols[2],"🌍 GBest","The best position discovered by the complete swarm.")
    ]:
        col.markdown(f"<div class='panel'><h3>{title}</h3><p>{desc}</p></div>",unsafe_allow_html=True)
    st.markdown("### Velocity equation")
    st.latex(r"v_i^{t+1}=wv_i^t+c_1r_1(pbest_i-x_i^t)+c_2r_2(gbest-x_i^t)")
    st.markdown("### Position equation")
    st.latex(r"x_i^{t+1}=x_i^t+v_i^{t+1}")
    st.markdown("<div class='panel'><h3>What do the parameters mean?</h3><p><b>Inertia (w):</b> retains previous movement.<br><b>Cognitive (c₁):</b> attraction to personal best.<br><b>Social (c₂):</b> attraction to global best.<br><b>Random factors (r₁, r₂):</b> add stochastic exploration.</p></div>",unsafe_allow_html=True)
    st.markdown("### Algorithm steps")
    st.code("1. Initialize random particle positions and velocities.\\n2. Evaluate fitness for every particle.\\n3. Update personal best (PBest).\\n4. Update global best (GBest).\\n5. Update velocity and position.\\n6. Repeat until the iteration limit.\\n7. Return the best solution found.",language="text")

st.markdown("---")
st.markdown("<div style='text-align:center;color:#8d849f;font:10px DM Mono;letter-spacing:1.5px'>SWARMLAB · PSO INTERACTIVE DASHBOARD · PYTHON / STREAMLIT / PLOTLY</div>",unsafe_allow_html=True)
