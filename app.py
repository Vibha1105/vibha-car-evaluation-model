import streamlit as st
import pickle
import numpy as np
import os
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

# ──────────────────────────────────────────────
# PAGE CONFIG
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="AutoInsight - Car Evaluation Analytics",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ──────────────────────────────────────────────
# CUSTOM CSS
# ──────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

    .stApp {
        background: linear-gradient(135deg, #0a0b10 0%, #12131a 50%, #0d0e15 100%);
    }

    .main-header {
        background: linear-gradient(135deg, rgba(108,92,231,0.1), rgba(0,206,201,0.05));
        border: 1px solid rgba(108,92,231,0.15);
        border-radius: 16px;
        padding: 28px 36px;
        margin-bottom: 28px;
        display: flex; align-items: center; justify-content: space-between;
    }
    .main-header h1 {
        font-family: 'Inter', sans-serif;
        font-size: 28px; font-weight: 800; margin: 0;
        background: linear-gradient(135deg, #6c5ce7, #00cec9);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    .main-header .badge {
        background: rgba(108,92,231,0.15); color: #6c5ce7;
        padding: 6px 16px; border-radius: 20px; font-size: 12px;
        font-weight: 600; border: 1px solid rgba(108,92,231,0.25);
    }

    .metric-card {
        background: linear-gradient(135deg, #181924, #1f2133);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 14px; padding: 22px 24px;
        position: relative; overflow: hidden;
    }
    .metric-card::before {
        content: ''; position: absolute; top: 0; left: 0; right: 0; height: 3px;
    }
    .metric-card.purple::before { background: linear-gradient(90deg, #6c5ce7, #8b7cf7); }
    .metric-card.teal::before { background: linear-gradient(90deg, #00cec9, #55efc4); }
    .metric-card.pink::before { background: linear-gradient(90deg, #fd79a8, #e17055); }
    .metric-card.gold::before { background: linear-gradient(90deg, #ffeaa7, #fdcb6e); }
    .metric-label { font-size: 11px; color: #8b8da3; font-weight: 600; text-transform: uppercase; letter-spacing: 1.2px; margin-bottom: 8px; }
    .metric-value { font-size: 32px; font-weight: 800; line-height: 1.1; margin-bottom: 4px; }
    .metric-value.purple { color: #6c5ce7; }
    .metric-value.teal { color: #00cec9; }
    .metric-value.pink { color: #fd79a8; }
    .metric-value.gold { color: #ffeaa7; }
    .metric-sub { font-size: 12px; color: #5e6078; }

    .pred-result {
        background: linear-gradient(135deg, rgba(108,92,231,0.12), rgba(0,206,201,0.08));
        border: 1px solid rgba(108,92,231,0.2);
        border-radius: 16px; padding: 32px; text-align: center;
    }
    .pred-class {
        font-size: 52px; font-weight: 900; text-transform: uppercase;
        background: linear-gradient(135deg, #6c5ce7, #00cec9);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        background-clip: text; margin: 12px 0;
    }
    .pred-confidence { font-size: 16px; color: #8b8da3; }

    .model-chip {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 10px; padding: 14px; text-align: center;
    }
    .model-chip .name { font-size: 10px; color: #5e6078; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; }
    .model-chip .value { font-size: 16px; font-weight: 700; color: #f0f1f7; margin-top: 4px; }

    .badge-unacc { background: rgba(225,112,85,0.15); color: #e17055; padding: 4px 12px; border-radius: 12px; font-size: 13px; font-weight: 700; }
    .badge-acc { background: rgba(0,184,148,0.15); color: #00b894; padding: 4px 12px; border-radius: 12px; font-size: 13px; font-weight: 700; }
    .badge-good { background: rgba(116,185,255,0.15); color: #74b9ff; padding: 4px 12px; border-radius: 12px; font-size: 13px; font-weight: 700; }
    .badge-vgood { background: rgba(108,92,231,0.15); color: #6c5ce7; padding: 4px 12px; border-radius: 12px; font-size: 13px; font-weight: 700; }

    .prob-row { margin: 8px 0; }
    .prob-label { display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 4px; }
    .prob-bar-bg { height: 8px; background: rgba(255,255,255,0.06); border-radius: 4px; overflow: hidden; }
    .prob-bar-fill { height: 100%; border-radius: 4px; }

    .cv-chip {
        display: inline-block; padding: 6px 14px; border-radius: 8px;
        background: rgba(108,92,231,0.1); border: 1px solid rgba(108,92,231,0.2);
        font-size: 13px; font-weight: 600; color: #6c5ce7; margin: 4px;
    }

    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    .stDeployButton { display: none; }
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────
# LOAD PICKLE FILES
# ──────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

try:
    classifiers = pickle.load(open(os.path.join(SCRIPT_DIR, "classifiers.pkl"), "rb"))
    label_encoders = pickle.load(open(os.path.join(SCRIPT_DIR, "label_encoders.pkl"), "rb"))
    model_results = pickle.load(open(os.path.join(SCRIPT_DIR, "model_results.pkl"), "rb"))
    feature_importance = pickle.load(open(os.path.join(SCRIPT_DIR, "feature_importance.pkl"), "rb"))
    feature_meta = pickle.load(open(os.path.join(SCRIPT_DIR, "feature_meta.pkl"), "rb"))
    df_original = pd.read_csv(os.path.join(SCRIPT_DIR, "cars.csv"))
except Exception as e:
    st.error(f"Error loading model files: {e}")
    st.stop()

# Extract metadata
feature_names = feature_meta["feature_names"]
feature_options = feature_meta["feature_options"]
encoded_class_names = feature_meta["encoded_class_names"]
class_distribution = feature_meta["class_distribution"]

CLASS_COLORS = {"unacc": "#e17055", "acc": "#00b894", "good": "#74b9ff", "vgood": "#6c5ce7"}
CHART_COLORS = ["#6c5ce7", "#00cec9", "#fd79a8", "#ffeaa7", "#74b9ff"]

def styled_plotly(fig):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#8b8da3"),
        margin=dict(l=20, r=20, t=40, b=20),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.04)", zerolinecolor="rgba(255,255,255,0.04)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.04)", zerolinecolor="rgba(255,255,255,0.04)")
    return fig

# ──────────────────────────────────────────────
# HEADER
# ──────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🚗 AutoInsight</h1>
    <span class="badge">Car Evaluation ML Dashboard</span>
</div>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────
# TABS
# ──────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Overview", "🤖 Model Comparison", "🔍 Data Exploration", "⚡ Predict"
])

# ═══════════════════════════════════════════════
# TAB 1: OVERVIEW
# ═══════════════════════════════════════════════
with tab1:
    best_model = max(model_results.items(), key=lambda x: x[1]["accuracy"])

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
        <div class="metric-card purple">
            <div class="metric-label">Total Samples</div>
            <div class="metric-value purple">{feature_meta["total_samples"]:,}</div>
            <div class="metric-sub">{len(feature_names)} features</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="metric-card teal">
            <div class="metric-label">Best Accuracy</div>
            <div class="metric-value teal">{best_model[1]["accuracy"]*100:.1f}%</div>
            <div class="metric-sub">{best_model[0]}</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="metric-card pink">
            <div class="metric-label">Models Trained</div>
            <div class="metric-value pink">{len(model_results)}</div>
            <div class="metric-sub">Classification models</div>
        </div>""", unsafe_allow_html=True)
    with c4:
        cv_mean = model_results["Random Forest"].get("cv_mean", 0)
        st.markdown(f"""
        <div class="metric-card gold">
            <div class="metric-label">CV Mean Accuracy</div>
            <div class="metric-value gold">{cv_mean*100:.1f}%</div>
            <div class="metric-sub">5-fold cross-validation</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("")
    col_a, col_b = st.columns(2)

    with col_a:
        fig = go.Figure(data=[go.Pie(
            labels=list(class_distribution.keys()),
            values=list(class_distribution.values()),
            hole=0.6,
            marker=dict(colors=[CLASS_COLORS.get(k, "#6c5ce7") for k in class_distribution.keys()]),
            textinfo="label+percent",
            textfont=dict(size=13, color="#f0f1f7"),
        )])
        fig.update_layout(title=dict(text="Class Distribution", font=dict(size=16, color="#f0f1f7")))
        st.plotly_chart(styled_plotly(fig), use_container_width=True)

    with col_b:
        sorted_models = sorted(model_results.items(), key=lambda x: x[1]["accuracy"], reverse=True)
        fig = go.Figure(data=[go.Bar(
            y=[m[0] for m in sorted_models],
            x=[m[1]["accuracy"] * 100 for m in sorted_models],
            orientation='h',
            marker=dict(color=CHART_COLORS[:len(sorted_models)], cornerradius=6),
            text=[f"{m[1]['accuracy']*100:.2f}%" for m in sorted_models],
            textposition='inside',
            textfont=dict(color="#fff", size=13, family="Inter"),
        )])
        fig.update_layout(title=dict(text="Model Accuracy Ranking", font=dict(size=16, color="#f0f1f7")),
                          xaxis=dict(range=[0, 100], title="Accuracy (%)"), height=350)
        st.plotly_chart(styled_plotly(fig), use_container_width=True)

    col_c, col_d = st.columns(2)
    with col_c:
        fi = dict(sorted(feature_importance.items(), key=lambda x: x[1], reverse=True))
        fig = go.Figure(data=[go.Bar(
            y=list(fi.keys()), x=list(fi.values()), orientation='h',
            marker=dict(color=CHART_COLORS[:len(fi)], cornerradius=6),
            text=[f"{v:.4f}" for v in fi.values()], textposition='inside',
            textfont=dict(color="#fff", size=12),
        )])
        fig.update_layout(title=dict(text="Feature Importance (Random Forest)", font=dict(size=16, color="#f0f1f7")),
                          height=350, yaxis=dict(autorange="reversed"))
        st.plotly_chart(styled_plotly(fig), use_container_width=True)

    with col_d:
        # Accuracy comparison bar
        fig = go.Figure()
        for i, (name, res) in enumerate(sorted_models):
            fig.add_trace(go.Bar(name=name, x=[name], y=[res["accuracy"]*100],
                                 marker=dict(color=CHART_COLORS[i % len(CHART_COLORS)], cornerradius=6),
                                 text=[f"{res['accuracy']*100:.1f}%"], textposition='outside'))
        fig.update_layout(title=dict(text="Accuracy Comparison", font=dict(size=16, color="#f0f1f7")),
                          showlegend=False, height=350, yaxis=dict(range=[0, 105]))
        st.plotly_chart(styled_plotly(fig), use_container_width=True)

# ═══════════════════════════════════════════════
# TAB 2: MODEL COMPARISON
# ═══════════════════════════════════════════════
with tab2:
    selected_model = st.selectbox("Select Model", list(model_results.keys()), index=4)

    col_cm, col_rp = st.columns(2)

    with col_cm:
        cm = np.array(model_results[selected_model]["confusion_matrix"])
        fig = px.imshow(
            cm, x=encoded_class_names, y=encoded_class_names,
            text_auto=True,
            color_continuous_scale=[[0, "#12131a"], [0.5, "#6c5ce7"], [1, "#00cec9"]],
            labels=dict(x="Predicted", y="Actual"),
        )
        fig.update_layout(title=dict(text=f"Confusion Matrix - {selected_model}", font=dict(size=16, color="#f0f1f7")), height=400)
        st.plotly_chart(styled_plotly(fig), use_container_width=True)

    with col_rp:
        report = model_results[selected_model]["report"]
        rows = []
        for cls in encoded_class_names:
            r = report.get(cls, {})
            rows.append({"Class": cls.upper(), "Precision": f"{r.get('precision',0):.3f}",
                          "Recall": f"{r.get('recall',0):.3f}", "F1-Score": f"{r.get('f1-score',0):.3f}",
                          "Support": int(r.get('support',0))})
        for k in ["macro avg", "weighted avg"]:
            r = report.get(k, {})
            rows.append({"Class": k.upper(), "Precision": f"{r.get('precision',0):.3f}",
                          "Recall": f"{r.get('recall',0):.3f}", "F1-Score": f"{r.get('f1-score',0):.3f}",
                          "Support": int(r.get('support',0))})
        st.markdown(f"##### Classification Report - {selected_model}")
        st.dataframe(pd.DataFrame(rows).set_index("Class"), use_container_width=True)

    st.markdown("---")
    st.markdown("##### Cross-Validation (Random Forest - 5-Fold)")
    rf = model_results["Random Forest"]
    cv_c1, cv_c2 = st.columns(2)
    with cv_c1:
        st.metric("Mean Accuracy", f"{rf['cv_mean']*100:.2f}%")
    with cv_c2:
        st.metric("Standard Deviation", f"+-{rf['cv_std']*100:.2f}%")
    chips = "".join([f'<span class="cv-chip">Fold {i+1}: {s*100:.2f}%</span>' for i, s in enumerate(rf["cv_scores"])])
    st.markdown(chips, unsafe_allow_html=True)

    st.markdown("---")
    col_r, col_f = st.columns(2)

    with col_r:
        model_names = list(model_results.keys())
        fig = go.Figure()
        categories = ["Accuracy", "Precision", "Recall", "F1-Score"]
        for i, name in enumerate(model_names):
            mr = model_results[name]
            ma = mr["report"].get("macro avg", {})
            vals = [mr["accuracy"], ma.get("precision", 0), ma.get("recall", 0), ma.get("f1-score", 0)]
            fig.add_trace(go.Scatterpolar(r=vals + [vals[0]], theta=categories + [categories[0]],
                                          fill='toself', name=name,
                                          line=dict(color=CHART_COLORS[i % len(CHART_COLORS)])))
        fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 1],
                                                      gridcolor="rgba(255,255,255,0.06)"),
                                     angularaxis=dict(gridcolor="rgba(255,255,255,0.06)")),
                          title=dict(text="Model Comparison Radar", font=dict(size=16, color="#f0f1f7")), height=420)
        st.plotly_chart(styled_plotly(fig), use_container_width=True)

    with col_f:
        fig = go.Figure()
        for i, name in enumerate(model_names):
            f1_vals = [model_results[name]["report"].get(c, {}).get("f1-score", 0) for c in encoded_class_names]
            fig.add_trace(go.Bar(name=name, x=encoded_class_names, y=f1_vals,
                                 marker=dict(color=CHART_COLORS[i % len(CHART_COLORS)], cornerradius=4)))
        fig.update_layout(barmode="group",
                          title=dict(text="Per-Class F1 Scores", font=dict(size=16, color="#f0f1f7")),
                          height=420, yaxis=dict(range=[0, 1]))
        st.plotly_chart(styled_plotly(fig), use_container_width=True)

# ═══════════════════════════════════════════════
# TAB 3: DATA EXPLORATION
# ═══════════════════════════════════════════════
with tab3:
    col_fe, col_hm = st.columns(2)

    with col_fe:
        feat = st.selectbox("Select Feature", feature_names)
        cross = pd.crosstab(df_original[feat], df_original["class"])
        fig = go.Figure()
        for i, cls in enumerate(cross.columns):
            fig.add_trace(go.Bar(name=cls, x=cross.index.tolist(), y=cross[cls].tolist(),
                                 marker=dict(color=CLASS_COLORS.get(cls, CHART_COLORS[i]), cornerradius=4)))
        fig.update_layout(barmode="group",
                          title=dict(text=f"{feat.title()} vs Class", font=dict(size=16, color="#f0f1f7")), height=400)
        st.plotly_chart(styled_plotly(fig), use_container_width=True)

    with col_hm:
        le_temp = {}
        df_enc_temp = df_original.copy()
        for col in df_original.columns:
            from sklearn.preprocessing import LabelEncoder as LE
            le_t = LE()
            df_enc_temp[col] = le_t.fit_transform(df_original[col])
        corr = df_enc_temp.corr(method="pearson")
        fig = px.imshow(corr, text_auto=".2f",
                        color_continuous_scale=[[0, "#e17055"], [0.5, "#12131a"], [1, "#6c5ce7"]],
                        x=corr.columns, y=corr.columns)
        fig.update_layout(title=dict(text="Correlation Heatmap (Pearson)", font=dict(size=16, color="#f0f1f7")), height=400)
        st.plotly_chart(styled_plotly(fig), use_container_width=True)

    st.markdown("---")
    st.markdown("##### Descriptive Statistics (Encoded Data)")
    stats_df = pd.DataFrame({
        "Mean": df_enc_temp.mean().round(3),
        "Median": df_enc_temp.median().round(3),
        "Std Dev": df_enc_temp.std().round(3)
    }).T
    st.dataframe(stats_df, use_container_width=True)

# ═══════════════════════════════════════════════
# TAB 4: PREDICTION
# ═══════════════════════════════════════════════
with tab4:
    PRESETS = {
        "Custom": {},
        "Luxury Car": {"buying": "vhigh", "maint": "vhigh", "doors": "4", "persons": "4", "lug_boot": "big", "safety": "high"},
        "Budget Car": {"buying": "low", "maint": "low", "doors": "2", "persons": "2", "lug_boot": "small", "safety": "low"},
        "Family Car": {"buying": "med", "maint": "med", "doors": "5more", "persons": "more", "lug_boot": "big", "safety": "high"},
        "Safety First": {"buying": "low", "maint": "low", "doors": "4", "persons": "more", "lug_boot": "big", "safety": "high"},
        "Worst Case": {"buying": "vhigh", "maint": "vhigh", "doors": "2", "persons": "2", "lug_boot": "small", "safety": "low"},
    }

    preset_choice = st.selectbox("Quick Presets", list(PRESETS.keys()))
    preset = PRESETS.get(preset_choice, {})

    col_form, col_result = st.columns(2)

    label_map = {
        "buying": "Buying Price", "maint": "Maintenance Cost",
        "doors": "Number of Doors", "persons": "Persons Capacity",
        "lug_boot": "Luggage Boot Size", "safety": "Safety Rating"
    }

    with col_form:
        inputs = {}
        for feat in feature_names:
            options = feature_options[feat]
            default = preset.get(feat, options[0])
            idx = options.index(default) if default in options else 0
            inputs[feat] = st.selectbox(label_map.get(feat, feat), options, index=idx, key=f"pred_{feat}")

        predict_btn = st.button("Predict Car Evaluation", type="primary", use_container_width=True)

    with col_result:
        if predict_btn:
            try:
                encoded_row = []
                for col in feature_names:
                    encoded_val = label_encoders[col].transform([inputs[col]])[0]
                    encoded_row.append(encoded_val)

                X_input = np.array(encoded_row).reshape(1, -1)

                predictions = {}
                probabilities = {}
                for name, clf in classifiers.items():
                    pred_encoded = clf.predict(X_input)[0]
                    pred_label = label_encoders["class"].inverse_transform([pred_encoded])[0]
                    predictions[name] = pred_label
                    if hasattr(clf, "predict_proba"):
                        probs = clf.predict_proba(X_input)[0]
                        probabilities[name] = {
                            label_encoders["class"].inverse_transform([i])[0]: float(p)
                            for i, p in enumerate(probs)
                        }

                rf_pred = predictions["Random Forest"]
                rf_probs = probabilities.get("Random Forest", {})
                max_prob = max(rf_probs.values()) if rf_probs else 0

                st.markdown(f"""
                <div class="pred-result">
                    <div style="font-size:13px;color:#8b8da3;font-weight:600;text-transform:uppercase;letter-spacing:1px;">Predicted Car Evaluation</div>
                    <div class="pred-class">{rf_pred}</div>
                    <div class="pred-confidence">Confidence: {max_prob*100:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown("")
                st.markdown("##### All Model Predictions")
                model_cols = st.columns(len(predictions))
                for i, (name, pred) in enumerate(predictions.items()):
                    with model_cols[i]:
                        badge = f"badge-{pred}"
                        st.markdown(f"""
                        <div class="model-chip">
                            <div class="name">{name}</div>
                            <div class="value"><span class="{badge}">{pred.upper()}</span></div>
                        </div>""", unsafe_allow_html=True)

                if rf_probs:
                    st.markdown("")
                    st.markdown("##### Prediction Probabilities")
                    for cls, prob in sorted(rf_probs.items(), key=lambda x: x[1], reverse=True):
                        color = CLASS_COLORS.get(cls, "#6c5ce7")
                        st.markdown(f"""
                        <div class="prob-row">
                            <div class="prob-label">
                                <span style="color:#8b8da3;">{cls}</span>
                                <span style="color:{color};font-weight:600;">{prob*100:.1f}%</span>
                            </div>
                            <div class="prob-bar-bg">
                                <div class="prob-bar-fill" style="width:{prob*100}%;background:{color};"></div>
                            </div>
                        </div>""", unsafe_allow_html=True)

            except Exception as e:
                st.error(f"Error: {e}")
        else:
            st.info("Configure car parameters and click **Predict** to see results.")
