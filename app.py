import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['figure.facecolor'] = '#0f1117'
matplotlib.rcParams['axes.facecolor']   = '#1a1d2e'
matplotlib.rcParams['text.color']       = 'white'
matplotlib.rcParams['axes.labelcolor']  = 'white'
matplotlib.rcParams['xtick.color']      = 'white'
matplotlib.rcParams['ytick.color']      = 'white'
import seaborn as sns

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

html, body, [class*="css"] { font-family: 'Outfit', sans-serif !important; }

.stApp {
    background: linear-gradient(135deg, #0f1117 0%, #1a1d2e 50%, #0d1526 100%);
    min-height: 100vh;
}
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1.5rem !important; max-width: 1100px; }

/* Hero */
.hero {
    background: linear-gradient(135deg, #1e3a5f 0%, #0f2744 40%, #1a1040 100%);
    border: 1px solid rgba(99,179,237,0.2);
    border-radius: 20px; padding: 2.2rem 2.8rem; margin-bottom: 2rem;
    position: relative; overflow: hidden;
}
.hero::before {
    content: ''; position: absolute; top: -60px; right: -60px;
    width: 200px; height: 200px;
    background: radial-gradient(circle, rgba(99,179,237,0.15) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-badge {
    display: inline-block;
    background: rgba(99,179,237,0.15); border: 1px solid rgba(99,179,237,0.3);
    color: #63b3ed; font-size: 0.75rem; font-weight: 600;
    padding: 3px 12px; border-radius: 20px; margin-bottom: 0.8rem;
    letter-spacing: 0.08em; text-transform: uppercase;
}
.hero-title {
    font-size: 2.4rem; font-weight: 800;
    background: linear-gradient(90deg, #63b3ed, #a06eff, #f093fb);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text; margin: 0 0 0.4rem 0; line-height: 1.1;
}
.hero-sub { color: rgba(200,220,255,0.65); font-size: 0.98rem; font-weight: 300; margin: 0; }

/* Section header */
.section-header {
    font-size: 1.15rem; font-weight: 700; color: white;
    margin: 1.5rem 0 1rem 0; display: flex; align-items: center; gap: 0.6rem;
}
.section-header::after {
    content: ''; flex: 1; height: 1px;
    background: linear-gradient(90deg, rgba(99,179,237,0.3), transparent);
}

/* Input card */
.input-card {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 16px; padding: 1.4rem 1.6rem; height: 100%;
}
.input-card-title {
    font-size: 0.82rem; font-weight: 600; color: #63b3ed;
    text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 1.1rem;
    padding-bottom: 0.6rem; border-bottom: 1px solid rgba(99,179,237,0.15);
}

/* Button */
.stButton > button {
    background: linear-gradient(135deg, #4299e1 0%, #a06eff 100%) !important;
    color: white !important; border: none !important; border-radius: 12px !important;
    padding: 0.75rem 2rem !important; font-size: 1.05rem !important;
    font-weight: 700 !important; font-family: 'Outfit', sans-serif !important;
    box-shadow: 0 4px 20px rgba(66,153,225,0.3) !important; width: 100% !important;
    transition: all 0.3s ease !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 30px rgba(66,153,225,0.45) !important;
}

/* Metric row */
.metric-row { display: flex; gap: 1rem; margin: 1.2rem 0; flex-wrap: wrap; }
.metric-card {
    flex: 1; min-width: 120px;
    background: rgba(255,255,255,0.04); border: 1px solid rgba(255,255,255,0.08);
    border-radius: 14px; padding: 1rem 1.2rem; text-align: center;
    position: relative; overflow: hidden;
}
.metric-card::before {
    content: ''; position: absolute; top: 0; left: 0; right: 0;
    height: 3px; border-radius: 14px 14px 0 0;
}
.metric-card.blue::before   { background: linear-gradient(90deg,#63b3ed,#4299e1); }
.metric-card.purple::before { background: linear-gradient(90deg,#a06eff,#805ad5); }
.metric-card.green::before  { background: linear-gradient(90deg,#68d391,#38a169); }
.metric-card.orange::before { background: linear-gradient(90deg,#f6ad55,#ed8936); }
.metric-num   { font-size: 1.8rem; font-weight: 800; font-family:'JetBrains Mono',monospace; color:white; }
.metric-label { font-size: 0.75rem; color:rgba(200,220,255,0.5); margin-top:3px; }

/* Result */
.result-pass {
    background: linear-gradient(135deg,rgba(56,161,105,0.2),rgba(56,161,105,0.04));
    border: 1px solid rgba(72,187,120,0.4); border-radius: 16px;
    padding: 1.6rem 2rem; text-align: center;
}
.result-fail {
    background: linear-gradient(135deg,rgba(229,62,62,0.2),rgba(229,62,62,0.04));
    border: 1px solid rgba(252,129,74,0.4); border-radius: 16px;
    padding: 1.6rem 2rem; text-align: center;
}
.result-title { font-size: 1.9rem; font-weight: 800; }
.result-pass .result-title { color:#68d391; }
.result-fail .result-title { color:#fc8181; }

/* Guidance */
.guidance-card {
    background: rgba(99,179,237,0.07); border-left: 3px solid #63b3ed;
    border-radius: 0 12px 12px 0; padding: 0.8rem 1rem; margin: 0.45rem 0;
    color: rgba(200,230,255,0.9); font-size: 0.9rem;
}
.warning-card {
    background: rgba(246,173,85,0.08); border-left: 3px solid #f6ad55;
    border-radius: 0 12px 12px 0; padding: 0.8rem 1rem; margin: 0.45rem 0;
    color: rgba(255,220,160,0.9); font-size: 0.9rem;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: rgba(255,255,255,0.04) !important; border-radius: 12px !important;
    padding: 4px !important; gap: 4px !important;
    border: 1px solid rgba(255,255,255,0.07) !important;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 9px !important; color: rgba(200,220,255,0.6) !important;
    font-family: 'Outfit',sans-serif !important; font-weight: 600 !important;
    font-size: 0.88rem !important; padding: 0.45rem 1.1rem !important;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg,#4299e1,#a06eff) !important; color:white !important;
}

/* Labels */
.stSelectbox label, .stSlider label, .stFileUploader label, .stNumberInput label {
    color: rgba(200,220,255,0.8) !important; font-size: 0.86rem !important; font-weight: 500 !important;
}
hr { border-color: rgba(99,179,237,0.12) !important; }

.footer {
    text-align:center; padding:1.2rem;
    color:rgba(200,220,255,0.25); font-size:0.78rem;
    margin-top:2.5rem; border-top:1px solid rgba(255,255,255,0.05);
}
.empty-state { text-align:center; padding:3rem; color:rgba(200,220,255,0.35); }
.empty-state .icon { font-size:2.8rem; }
.empty-state .msg  { font-size:1rem; margin-top:0.8rem; }
</style>
""", unsafe_allow_html=True)

# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    with open('best_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('feature_names.pkl', 'rb') as f:
        features = pickle.load(f)
    return model, features

model, feature_names = load_model()

def encode(val, mapping):
    return mapping.get(val, 0)

def make_full_input(overrides):
    """Build a full feature vector with defaults, then apply overrides."""
    defaults = {
        'school':0,'sex':1,'age':17,'address':1,'famsize':0,'Pstatus':1,
        'Medu':2,'Fedu':2,'Mjob':2,'Fjob':2,'reason':0,'guardian':1,
        'traveltime':1,'studytime':2,'failures':0,'schoolsup':0,'famsup':1,
        'paid':0,'activities':0,'nursery':1,'higher':1,'internet':1,
        'romantic':0,'famrel':3,'freetime':3,'goout':2,'Dalc':1,'Walc':1,
        'health':3,'absences':4,'G1':10,'G2':10
    }
    defaults.update(overrides)
    df = pd.DataFrame([defaults])
    for col in feature_names:
        if col not in df.columns:
            df[col] = 0
    return df[feature_names]

# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="hero-badge">🎓 AI/ML Project · BTech</div>
    <h1 class="hero-title">Student Performance<br>Prediction System</h1>
    <p class="hero-sub">
        Predicts academic results using marks, attendance & study behavior.
        Identifies at-risk students early with personalized guidance.
    </p>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["🔍  Predict Student", "📊  Class Analytics", "📋  Risk Report"])

# ════════════════════════════════════════════════════════════════════════════
# TAB 1 — PREDICT (only 8 key inputs)
# ════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-header">📌 Enter Student Details</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown('<div class="input-card"><div class="input-card-title">📝 Previous Marks</div>', unsafe_allow_html=True)
        G1 = st.slider("Period 1 Marks (G1) — out of 20", 0, 20, 10)
        G2 = st.slider("Period 2 Marks (G2) — out of 20", 0, 20, 10)
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="input-card"><div class="input-card-title">🏫 School Behavior</div>', unsafe_allow_html=True)
        absences  = st.slider("Number of Absences", 0, 93, 4)
        studytime = st.selectbox("Weekly Study Time", [
            "1 — Less than 2 hours",
            "2 — 2 to 5 hours",
            "3 — 5 to 10 hours",
            "4 — More than 10 hours"
        ])
        studytime = int(studytime[0])
        failures  = st.selectbox("Past Class Failures", ["0 — None", "1 — One", "2 — Two", "3 — Three or more"])
        failures  = int(failures[0])
        st.markdown('</div>', unsafe_allow_html=True)

    with col3:
        st.markdown('<div class="input-card"><div class="input-card-title">👤 Student Profile</div>', unsafe_allow_html=True)
        sex    = st.selectbox("Sex", ["Male", "Female"])
        sex    = "M" if sex == "Male" else "F"
        higher = st.selectbox("Wants Higher Education?", ["Yes", "No"])
        higher = "yes" if higher == "Yes" else "no"
        internet = st.selectbox("Has Internet at Home?", ["Yes", "No"])
        internet = "yes" if internet == "Yes" else "no"
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    predict_btn = st.button("⚡ Predict Student Performance", use_container_width=True)

    if predict_btn:
        input_df = make_full_input({
            'G1': G1, 'G2': G2,
            'absences': absences,
            'studytime': studytime,
            'failures': failures,
            'sex': encode(sex, {"F":0,"M":1}),
            'higher': encode(higher, {"no":0,"yes":1}),
            'internet': encode(internet, {"no":0,"yes":1}),
        })

        prediction  = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0]

        st.markdown("---")
        st.markdown('<div class="section-header">📊 Prediction Result</div>', unsafe_allow_html=True)

        st.markdown(f"""
        <div class="metric-row">
            <div class="metric-card blue">
                <div class="metric-num">{G1}/20</div>
                <div class="metric-label">Period 1 Marks</div>
            </div>
            <div class="metric-card purple">
                <div class="metric-num">{G2}/20</div>
                <div class="metric-label">Period 2 Marks</div>
            </div>
            <div class="metric-card orange">
                <div class="metric-num">{absences}</div>
                <div class="metric-label">Absences</div>
            </div>
            <div class="metric-card green">
                <div class="metric-num">{studytime}/4</div>
                <div class="metric-label">Study Time</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        r1, r2 = st.columns(2)
        with r1:
            if prediction == 1:
                st.markdown(f"""
                <div class="result-pass">
                    <div class="result-title">✅ PASS</div>
                    <p style="color:rgba(200,255,220,0.7);margin:0.5rem 0 0 0;">
                        Predicted to pass with <b>{probability[1]*100:.1f}%</b> confidence
                    </p>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-fail">
                    <div class="result-title">❌ AT RISK</div>
                    <p style="color:rgba(255,200,200,0.7);margin:0.5rem 0 0 0;">
                        At risk of failing — <b>{probability[0]*100:.1f}%</b> fail probability
                    </p>
                </div>""", unsafe_allow_html=True)

        with r2:
            fig, ax = plt.subplots(figsize=(5,3))
            bars = ax.barh(["Fail","Pass"],
                           [probability[0]*100, probability[1]*100],
                           color=["#fc8181","#68d391"], height=0.45)
            ax.set_xlim(0,100)
            ax.set_xlabel("Probability (%)")
            ax.set_title("Prediction Confidence", fontweight='bold')
            ax.spines[['top','right']].set_visible(False)
            ax.spines[['bottom','left']].set_color((1, 1, 1, 0.15))
            for bar, val in zip(bars,[probability[0]*100,probability[1]*100]):
                ax.text(val+1, bar.get_y()+bar.get_height()/2,
                        f'{val:.1f}%', va='center', color='white', fontsize=11, fontweight='bold')
            plt.tight_layout()
            st.pyplot(fig)

        # Personalized Guidance
        st.markdown("---")
        st.markdown('<div class="section-header">💡 Personalized Guidance</div>', unsafe_allow_html=True)

        warnings, tips = [], []
        if absences > 10:
            warnings.append("⚠️ High absences — attendance needs urgent improvement")
            tips.append("📌 Maintain at least 85% attendance for better results")
        if studytime <= 1:
            warnings.append("⚠️ Very low study time — needs more dedicated hours")
            tips.append("📌 Aim for at least 2–3 focused study hours daily")
        if failures > 0:
            warnings.append(f"⚠️ {failures} past failure(s) — academic support needed")
            tips.append("📌 Consider extra tutoring or counseling sessions")
        if G1 < 10 or G2 < 10:
            warnings.append("⚠️ Below-average previous marks — performance is concerning")
            tips.append("📌 Focus on weak subjects and seek teacher help early")
        if higher == "no":
            warnings.append("⚠️ No higher education goal — motivation may be low")
            tips.append("📌 Career counseling recommended to set academic goals")
        if internet == "no":
            tips.append("📌 No internet access — provide study materials offline")

        wc, tc = st.columns(2)
        with wc:
            if warnings:
                for w in warnings:
                    st.markdown(f'<div class="warning-card">{w}</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="guidance-card">✅ No major risk factors detected!</div>', unsafe_allow_html=True)
        with tc:
            if tips:
                for t in tips:
                    st.markdown(f'<div class="guidance-card">{t}</div>', unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════
# TAB 2 — CLASS ANALYTICS
# ════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-header">📊 Class-Level Analytics</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader("Upload student-mat.csv", type=["csv"])

    if uploaded:
        df = pd.read_csv(uploaded)
        df['result'] = df['G3'].apply(lambda x: 'Pass' if x >= 10 else 'Fail')
        pass_count = len(df[df['result']=='Pass'])
        fail_count = len(df[df['result']=='Fail'])

        st.markdown(f"""
        <div class="metric-row">
            <div class="metric-card blue"><div class="metric-num">{len(df)}</div><div class="metric-label">Total Students</div></div>
            <div class="metric-card green"><div class="metric-num">{pass_count}</div><div class="metric-label">Passed</div></div>
            <div class="metric-card orange"><div class="metric-num">{fail_count}</div><div class="metric-label">Failed</div></div>
            <div class="metric-card purple"><div class="metric-num">{pass_count/len(df)*100:.1f}%</div><div class="metric-label">Pass Rate</div></div>
        </div>
        """, unsafe_allow_html=True)

        colors = {'Pass':'#68d391','Fail':'#fc8181'}
        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots(figsize=(5,4))
            ax.pie([pass_count,fail_count], labels=["Pass","Fail"],
                   colors=["#68d391","#fc8181"], autopct='%1.1f%%',
                   textprops={'color':'white','fontsize':12},
                   wedgeprops={'edgecolor':'#1a1d2e','linewidth':2})
            ax.set_title('Pass vs Fail', color='white', fontweight='bold', pad=12)
            plt.tight_layout(); st.pyplot(fig)
        with c2:
            fig, ax = plt.subplots(figsize=(5,4))
            sns.histplot(df['G3'], bins=20, kde=True, color='#63b3ed', ax=ax)
            ax.set_title('Final Grade Distribution', color='white', fontweight='bold')
            ax.set_xlabel('Grade (G3)'); ax.set_ylabel('Count')
            plt.tight_layout(); st.pyplot(fig)

        c3, c4 = st.columns(2)
        with c3:
            fig, ax = plt.subplots(figsize=(5,4))
            sns.boxplot(x='studytime', y='G3', data=df,
                        palette=['#63b3ed','#a06eff','#f093fb','#68d391'], ax=ax)
            ax.set_title('Study Time vs Grade', color='white', fontweight='bold')
            ax.set_xlabel('Study Time (1=low → 4=high)')
            plt.tight_layout(); st.pyplot(fig)
        with c4:
            fig, ax = plt.subplots(figsize=(5,4))
            for res, grp in df.groupby('result'):
                ax.scatter(grp['absences'], grp['G3'],
                           c=colors[res], label=res, alpha=0.7, s=40)
            ax.set_title('Absences vs Final Grade', color='white', fontweight='bold')
            ax.set_xlabel('Absences'); ax.set_ylabel('Grade'); ax.legend()
            plt.tight_layout(); st.pyplot(fig)

        st.markdown('<div class="section-header">📈 Previous Marks vs Final Grade</div>', unsafe_allow_html=True)
        fig, axes = plt.subplots(1,2,figsize=(12,4))
        for ax, col, label in zip(axes,['G1','G2'],['Period 1','Period 2']):
            for res, grp in df.groupby('result'):
                ax.scatter(grp[col], grp['G3'], c=colors[res], label=res, alpha=0.6, s=35)
            ax.set_title(f'{label} Marks vs Final Grade', color='white', fontweight='bold')
            ax.set_xlabel(col); ax.set_ylabel('G3'); ax.legend()
        plt.tight_layout(); st.pyplot(fig)
    else:
        st.markdown('<div class="empty-state"><div class="icon">📂</div><div class="msg">Upload <b>student-mat.csv</b> to see class analytics</div></div>', unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════
# TAB 3 — RISK REPORT
# ════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-header">📋 Batch Risk Report</div>', unsafe_allow_html=True)
    uploaded2 = st.file_uploader("Upload class CSV", type=["csv"], key="batch")

    if uploaded2:
        df2 = pd.read_csv(uploaded2)
        df_enc = df2.copy()
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        for col in df_enc.select_dtypes(include='object').columns:
            df_enc[col] = le.fit_transform(df_enc[col].astype(str))
        if 'G3' in df_enc.columns:
            df_enc = df_enc.drop(columns=['G3'])
        for col in feature_names:
            if col not in df_enc.columns:
                df_enc[col] = 0
        df_enc = df_enc[feature_names]

        preds = model.predict(df_enc)
        probs = model.predict_proba(df_enc)

        df2['Prediction']       = ['✅ Pass' if p==1 else '❌ Fail' for p in preds]
        df2['Pass Probability'] = [f"{p[1]*100:.1f}%" for p in probs]
        df2['Risk Level']       = ['🟢 Low' if p[1]>=0.7 else ('🟡 Medium' if p[1]>=0.4 else '🔴 High') for p in probs]

        at_risk   = df2[df2['Prediction']=='❌ Fail']
        high_risk = df2[df2['Risk Level']=='🔴 High']

        st.markdown(f"""
        <div class="metric-row">
            <div class="metric-card blue"><div class="metric-num">{len(df2)}</div><div class="metric-label">Total Students</div></div>
            <div class="metric-card orange"><div class="metric-num">{len(at_risk)}</div><div class="metric-label">At-Risk</div></div>
            <div class="metric-card purple"><div class="metric-num">{len(high_risk)}</div><div class="metric-label">High Risk</div></div>
            <div class="metric-card green"><div class="metric-num">{len(at_risk)/len(df2)*100:.1f}%</div><div class="metric-label">Failure Rate</div></div>
        </div>
        """, unsafe_allow_html=True)

        cols_show = [c for c in ['age','sex','absences','studytime','failures',
                                  'G1','G2','Prediction','Pass Probability','Risk Level'] if c in df2.columns]

        st.markdown('<div class="section-header">🔴 At-Risk Students</div>', unsafe_allow_html=True)
        st.dataframe(at_risk[cols_show], use_container_width=True)

        st.markdown('<div class="section-header">📊 Full Class Report</div>', unsafe_allow_html=True)
        st.dataframe(df2[cols_show], use_container_width=True)

        fig, ax = plt.subplots(figsize=(6,4))
        risk_counts = df2['Risk Level'].value_counts()
        bar_colors  = ['#fc8181' if '🔴' in k else '#f6ad55' if '🟡' in k else '#68d391'
                       for k in risk_counts.index]
        ax.bar(risk_counts.index, risk_counts.values, color=bar_colors, width=0.45)
        ax.set_title('Student Risk Distribution', color='white', fontweight='bold')
        ax.set_ylabel('Number of Students')
        ax.spines[['top','right']].set_visible(False)
        plt.tight_layout(); st.pyplot(fig)
    else:
        st.markdown('<div class="empty-state"><div class="icon">📋</div><div class="msg">Upload <b>student-mat.csv</b> to generate a risk report</div></div>', unsafe_allow_html=True)

st.markdown("""
<div class="footer">
    Student Performance Prediction System &nbsp;·&nbsp; Python · Scikit-learn · Streamlit &nbsp;·&nbsp; AI/ML BTech Project
</div>
""", unsafe_allow_html=True)