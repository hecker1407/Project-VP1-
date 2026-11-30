"""
Streamlit Web App: Machine Learning-Assisted Prediction & Interpretation of
Activated Carbon Adsorption Capacity (qe)

Project: Minor Project — Department of Metallurgical & Materials Engineering,
         Punjab Engineering College (Deemed to be University), Chandigarh
Team:    Aditya Agrawal (SID: 24108036) & Sarthak Srivastava (SID: 24108047)
Mentor:  Dr. Vishwendra Pratap Singh

Run command:
    streamlit run app.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import streamlit as st

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False


# ==============================================================================
# PAGE CONFIG & STYLING
# ==============================================================================
st.set_page_config(
    page_title="AC Adsorption Capacity (qe) Predictor | PEC MMED",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-header {
        background: linear-gradient(90deg, #0F2C4C 0%, #1E5A8A 100%);
        padding: 1.1rem 1.5rem;
        border-radius: 10px;
        color: white;
        margin-bottom: 1.0rem;
    }
    .main-header h2 {
        margin: 0;
        color: white;
        font-size: 1.55rem;
    }
    .main-header p {
        margin: 0.25rem 0 0 0;
        color: #DCEAF7;
        font-size: 0.92rem;
    }
    .kpi-card {
        background: #F4F8FC;
        border-left: 5px solid #1E5A8A;
        padding: 0.9rem 1.1rem;
        border-radius: 8px;
        margin-bottom: 0.6rem;
    }
    .kpi-label {
        font-size: 0.85rem;
        color: #4A5568;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }
    .kpi-value {
        font-size: 1.95rem;
        font-weight: 800;
        color: #0F2C4C;
        margin-top: 0.1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# ARTIFACT DISCOVERY & LOADING
# ==============================================================================
def safe_expm1(z):
    """Compatibility helper if an older joblib bundle references safe_expm1."""
    return np.expm1(np.clip(z, 0.0, 9.0))


def find_artifact_dir() -> Path | None:
    """Locate the folder containing best_adsorption_model.joblib."""
    here = Path(__file__).resolve().parent
    candidates = [
        here / "endterm_outputs",
        here,
        Path.cwd() / "endterm_outputs",
        Path.cwd(),
    ]
    for folder in candidates:
        if (folder / "best_adsorption_model.joblib").is_file():
            return folder
    return None


@st.cache_resource
def load_bundle(model_path: str) -> dict:
    return joblib.load(model_path)


def find_image(artifact_dir: Path | None, stem: str) -> Path | None:
    if artifact_dir is None:
        return None
    for ext in [".png", ".jpg", ".jpeg"]:
        p = artifact_dir / f"{stem}{ext}"
        if p.is_file():
            return p
    return None


def build_feature_row(
    pollutant: str,
    BET_m2g: float,
    pore_vol_cm3g: float,
    C0_mgL: float,
    pH: float,
    dose_gL: float,
    contact_time_min: float,
    temp_K: float,
    pH_pzc: float,
    precursor_family: str,
    activation_route: str,
) -> pd.DataFrame:
    """Construct the exact 15-feature DataFrame expected by the trained pipeline."""
    return pd.DataFrame(
        [
            {
                "BET_m2g": float(BET_m2g),
                "pore_vol_cm3g": float(pore_vol_cm3g),
                "pH_pzc": float(pH_pzc) if pd.notna(pH_pzc) else np.nan,
                "C0_mgL": float(C0_mgL),
                "pH": float(pH),
                "dose_gL": float(dose_gL),
                "contact_time_min": float(contact_time_min),
                "temp_K": float(temp_K),
                "pH_minus_pHpzc": (float(pH) - float(pH_pzc)) if pd.notna(pH_pzc) else np.nan,
                "BET_per_pore_vol": float(BET_m2g) / float(pore_vol_cm3g) if pore_vol_cm3g > 0 else np.nan,
                "log_C0_over_dose": float(np.log1p(max(float(C0_mgL) / float(dose_gL), 0.0))) if dose_gL > 0 else np.nan,
                "pollutant": pollutant,
                "pollutant_class": "Metal" if pollutant in ["Pb", "Cd"] else "Dye",
                "precursor_family": precursor_family,
                "activation_route": activation_route,
            }
        ]
    )


def check_domain_warnings(row: pd.DataFrame, feature_ranges: dict, base_features: list) -> tuple[list[str], list[str]]:
    """Return (hard_out_of_range_warnings, soft_tail_notes)."""
    hard_warnings = []
    soft_notes = []
    for col in base_features:
        val = row.loc[0, col]
        r = feature_ranges.get(col)
        if r is None:
            continue
        if pd.isna(val):
            soft_notes.append(f"`{col}` omitted — median-imputed (`{r['median']:.2f}`).")
        elif val < r["min"] or val > r["max"]:
            hard_warnings.append(
                f"`{col} = {val:.2f}` is outside the training range `[{r['min']:.2f}, {r['max']:.2f}]` — prediction may extrapolate."
            )
        elif val < r["p05"] or val > r["p95"]:
            soft_notes.append(
                f"`{col} = {val:.2f}` is near the extreme 5% tail of the dataset (typical 5th–95th: `[{r['p05']:.2f}, {r['p95']:.2f}]`)."
            )
    return hard_warnings, soft_notes


def predict_qe(bundle: dict, row: pd.DataFrame) -> float:
    feats = bundle["all_features"]
    pred = float(bundle["model"].predict(row[feats])[0])
    return max(0.0, pred)


# ==============================================================================
# LOAD MODEL BUNDLE
# ==============================================================================
artifact_dir = find_artifact_dir()
bundle = None

if artifact_dir is not None:
    bundle = load_bundle(str(artifact_dir / "best_adsorption_model.joblib"))
else:
    st.sidebar.warning("`best_adsorption_model.joblib` was not found automatically.")
    uploaded_model = st.sidebar.file_uploader("Upload best_adsorption_model.joblib", type=["joblib"])
    if uploaded_model is not None:
        bundle = joblib.load(uploaded_model)

st.markdown(
    """
    <div class="main-header">
        <h2>Activated Carbon Adsorption Capacity (q<sub>e</sub>) Screening Tool</h2>
        <p>Machine Learning-Assisted Prediction &amp; Interpretation &bull; Pb(II), Cd(II), Methylene Blue &amp; Congo Red &bull; PEC Chandigarh (MMED)</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if bundle is None:
    st.error(
        "Place `app.py` beside your `endterm_outputs/` folder (or upload `best_adsorption_model.joblib` in the sidebar) to launch the predictor."
    )
    st.stop()


# ==============================================================================
# SIDEBAR SUMMARY & QUICK PRESETS
# ==============================================================================
POLLUTANT_LABELS = {
    "Pb": "Pb(II) — Lead Ion (Heavy Metal)",
    "Cd": "Cd(II) — Cadmium Ion (Heavy Metal)",
    "MB": "MB — Methylene Blue (Cationic Dye)",
    "CR": "CR — Congo Red (Anionic Dye)",
}

PRESETS = {
    "Typical Pb(II) Metal Run": dict(
        pollutant="Pb", BET_m2g=850.0, pore_vol_cm3g=0.45, pH_pzc=6.2,
        C0_mgL=100.0, pH=5.5, dose_gL=1.0, contact_time_min=120.0, temp_K=298.15,
        precursor_family="Biomass_AgroWaste", activation_route="Chemical",
    ),
    "Typical Cd(II) Metal Run": dict(
        pollutant="Cd", BET_m2g=750.0, pore_vol_cm3g=0.40, pH_pzc=6.0,
        C0_mgL=80.0, pH=6.0, dose_gL=1.0, contact_time_min=120.0, temp_K=298.15,
        precursor_family="Biomass_AgroWaste", activation_route="Chemical",
    ),
    "High-Area MB Dye Run": dict(
        pollutant="MB", BET_m2g=1200.0, pore_vol_cm3g=0.65, pH_pzc=6.5,
        C0_mgL=250.0, pH=7.0, dose_gL=0.5, contact_time_min=240.0, temp_K=298.15,
        precursor_family="Biomass_AgroWaste", activation_route="Chemical",
    ),
    "High-Conc CR Dye Run": dict(
        pollutant="CR", BET_m2g=1100.0, pore_vol_cm3g=0.60, pH_pzc=7.2,
        C0_mgL=300.0, pH=5.0, dose_gL=0.5, contact_time_min=180.0, temp_K=303.15,
        precursor_family="Biomass_AgroWaste", activation_route="Modified_Composite",
    ),
}

with st.sidebar:
    st.markdown("### Model Information")
    st.info(
        f"**Active Model:** {bundle.get('model_name', 'Tuned Ensemble')}\n\n"
        f"**Training Corpus:** {bundle.get('training_rows', 487)} rows across {bundle.get('training_papers', 32)} peer-reviewed papers\n\n"
        f"**Target Transform:** `log1p(qe)` (guarantees $q_e \\ge 0$)\n\n"
        f"**Leakage Guard:** `Ce_mgL` strictly excluded"
    )

    st.markdown("### Quick Viva Presets")
    chosen_preset = st.selectbox("Load sample screening case:", ["Custom"] + list(PRESETS.keys()))
    if chosen_preset != "Custom" and st.button("Apply Preset", use_container_width=True):
        for k, v in PRESETS[chosen_preset].items():
            st.session_state[f"inp_{k}"] = v
        st.session_state["inp_has_pzc"] = True
        st.rerun()

    st.markdown("---")
    st.caption(
        "**Team:** Aditya Agrawal (24108036) & Sarthak Srivastava (24108047)\n\n"
        "**Mentor:** Dr. Vishwendra Pratap Singh\n\n"
        "Dept. of Metallurgical & Materials Engineering, PEC Chandigarh"
    )


# Initialize defaults in session state once
default_vals = PRESETS["High-Area MB Dye Run"]
for k, v in default_vals.items():
    st.session_state.setdefault(f"inp_{k}", v)
st.session_state.setdefault("inp_has_pzc", True)


# ==============================================================================
# TABS
# ==============================================================================
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Predict qe",
        "2. Condition Optimizer",
        "3. Model Benchmarks",
        "4. SHAP & Project Audit",
    ]
)


# ------------------------------------------------------------------------------
# TAB 1: SINGLE-EXPERIMENT PREDICTOR
# ------------------------------------------------------------------------------
with tab1:
    left_col, right_col = st.columns([1.15, 1.0], gap="large")

    with left_col:
        st.subheader("Pre-Experiment Inputs")
        c_pol, c_prec, c_act = st.columns(3)
        pollutant = c_pol.selectbox(
            "Pollutant",
            options=bundle.get("pollutants", ["Pb", "Cd", "MB", "CR"]),
            format_func=lambda x: POLLUTANT_LABELS.get(x, x),
            key="inp_pollutant",
        )
        precursor_family = c_prec.selectbox(
            "Precursor Family",
            options=bundle.get("precursor_families", ["Biomass_AgroWaste", "Coal", "Commercial_Sludge", "Synthetic_Polymer"]),
            key="inp_precursor_family",
        )
        activation_route = c_act.selectbox(
            "Activation Route",
            options=bundle.get("activation_routes", ["Chemical", "Modified_Composite", "Physical", "Other"]),
            key="inp_activation_route",
        )

        st.markdown("**Adsorbent Material Descriptors**")
        m1, m2, m3 = st.columns(3)
        BET_m2g = m1.number_input("BET Surface Area (m²/g)", min_value=1.0, max_value=3500.0, step=25.0, key="inp_BET_m2g")
        pore_vol_cm3g = m2.number_input("Total Pore Volume (cm³/g)", min_value=0.01, max_value=3.0, step=0.05, format="%.3f", key="inp_pore_vol_cm3g")
        has_pzc = m3.checkbox("pH_pzc known?", key="inp_has_pzc")
        if has_pzc:
            pH_pzc = m3.number_input("Point of Zero Charge (pH_pzc)", min_value=1.0, max_value=13.0, step=0.2, key="inp_pH_pzc")
        else:
            pH_pzc = np.nan

        st.markdown("**Operating Conditions**")
        o1, o2, o3 = st.columns(3)
        C0_mgL = o1.number_input("Initial Conc. C₀ (mg/L)", min_value=0.5, max_value=3000.0, step=10.0, key="inp_C0_mgL")
        dose_gL = o2.number_input("Adsorbent Dosage (g/L)", min_value=0.05, max_value=30.0, step=0.1, format="%.2f", key="inp_dose_gL")
        pH = o3.slider("Solution pH", min_value=1.0, max_value=13.0, step=0.1, key="inp_pH")

        o4, o5 = st.columns(2)
        contact_time_min = o4.number_input("Contact Time (min)", min_value=1.0, max_value=5000.0, step=15.0, key="inp_contact_time_min")
        temp_K = o5.number_input("Temperature (K)", min_value=273.15, max_value=373.15, step=1.0, format="%.2f", key="inp_temp_K")

    # Compute prediction
    input_row = build_feature_row(
        pollutant=pollutant,
        BET_m2g=BET_m2g,
        pore_vol_cm3g=pore_vol_cm3g,
        C0_mgL=C0_mgL,
        pH=pH,
        dose_gL=dose_gL,
        contact_time_min=contact_time_min,
        temp_K=temp_K,
        pH_pzc=pH_pzc,
        precursor_family=precursor_family,
        activation_route=activation_route,
    )
    pred_val = predict_qe(bundle, input_row)
    max_theoretical_qe = C0_mgL / dose_gL if dose_gL > 0 else np.nan
    est_removal_pct = min(100.0, (pred_val * dose_gL / C0_mgL) * 100.0) if C0_mgL > 0 else np.nan

    hard_w, soft_n = check_domain_warnings(
        input_row, bundle.get("feature_ranges", {}), bundle.get("base_numeric_features", [])
    )

    with right_col:
        st.subheader("Prediction & Engineering Diagnostics")
        k1, k2 = st.columns(2)
        k1.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Predicted Equilibrium Capacity (q<sub>e</sub>)</div>'
            f'<div class="kpi-value">{pred_val:.2f} mg/g</div></div>',
            unsafe_allow_html=True,
        )
        k2.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Implied Removal Efficiency</div>'
            f'<div class="kpi-value">{est_removal_pct:.1f}%</div></div>',
            unsafe_allow_html=True,
        )

        # Physical ceiling & electrostatic charge check
        c_info1, c_info2 = st.columns(2)
        c_info1.metric("Theoretical Ceiling (C₀ / dose)", f"{max_theoretical_qe:.1f} mg/g")
        if pd.notna(pH_pzc):
            delta_ph = pH - pH_pzc
            charge_state = "Negatively charged (favors Pb²⁺, Cd²⁺, MB⁺)" if delta_ph > 0 else "Positively charged (favors anionic CR)"
            c_info2.metric("Surface Charge (pH − pH_pzc)", f"{delta_ph:+.2f}", help=charge_state)
            st.caption(f"**Electrostatic Mechanism:** Surface is **{charge_state}**.")
        else:
            c_info2.metric("Surface Charge (pH − pH_pzc)", "Imputed")

        if pred_val > max_theoretical_qe:
            st.warning(
                f"Predicted `qe` (`{pred_val:.1f} mg/g`) exceeds the mass-balance ceiling `C₀ / dose = {max_theoretical_qe:.1f} mg/g`. "
                "Treat this as near-complete removal (~100%) and verify experimentally."
            )

        # Domain validity checks
        if hard_w:
            st.error("**Out-of-Domain Warning:**\n" + "\n".join(f"- {w}" for w in hard_w))
        elif soft_n:
            st.warning("**Domain Advisory:**\n" + "\n".join(f"- {n}" for n in soft_n))
        else:
            st.success("All inputs fall comfortably inside the 32-paper training domain.")

        # Local SHAP contribution chart (when shap is installed)
        if HAS_SHAP:
            try:
                inner_pipe = bundle["model"].regressor_
                prep = inner_pipe.named_steps["prep"]
                tree_model = inner_pipe.named_steps["model"]
                X_tr = prep.transform(input_row[bundle["all_features"]])
                feat_names = [f.replace("num__", "").replace("cat__", "") for f in prep.get_feature_names_out()]

                explainer = shap.TreeExplainer(tree_model)
                sv = explainer.shap_values(X_tr)[0]
                top_idx = np.argsort(np.abs(sv))[-8:]
                fig_loc, ax_loc = plt.subplots(figsize=(6.2, 3.4))
                colors = ["#D96B27" if v >= 0 else "#1F5A96" for v in sv[top_idx]]
                ax_loc.barh([feat_names[i] for i in top_idx], sv[top_idx], color=colors)
                ax_loc.axvline(0, color="#333333", linewidth=0.9)
                ax_loc.set_title("Local Feature Impact on log1p(qe) for This Case", fontsize=10.5, fontweight="bold")
                ax_loc.set_xlabel("SHAP Contribution (+ increases qe, − decreases qe)", fontsize=9.5)
                plt.tight_layout()
                st.pyplot(fig_loc)
                plt.close(fig_loc)
            except Exception:
                pass


# ------------------------------------------------------------------------------
# TAB 2: CONDITION OPTIMIZER (1D SWEEP & 2D HEATMAP)
# ------------------------------------------------------------------------------
with tab2:
    st.subheader("Pre-Experiment Operating-Window Optimizer")
    st.write(
        "Hold your current carbon descriptors constant (from Tab 1) and sweep operating or material parameters "
        "to identify high-capacity screening windows before running batch lab experiments."
    )

    opt_mode = st.radio(
        "Optimization Mode:",
        ["1D Sensitivity Sweep (Single Parameter)", "2D Operating-Window Heatmap (Two Parameters)"],
        horizontal=True,
    )

    SWEEP_SPECS = {
        "pH": ("Solution pH", 2.0, 11.0, 35),
        "dose_gL": ("Adsorbent Dosage (g/L)", 0.2, 5.0, 35),
        "C0_mgL": ("Initial Concentration C₀ (mg/L)", 20.0, 600.0, 35),
        "BET_m2g": ("BET Surface Area (m²/g)", 100.0, 2200.0, 35),
        "temp_K": ("Temperature (K)", 288.15, 333.15, 25),
    }

    if opt_mode.startswith("1D"):
        c_sel, c_min, c_max = st.columns([1.4, 1.0, 1.0])
        sweep_var = c_sel.selectbox("Parameter to Sweep", options=list(SWEEP_SPECS.keys()), format_func=lambda k: SWEEP_SPECS[k][0])
        lbl, d_min, d_max, d_n = SWEEP_SPECS[sweep_var]
        lo = c_min.number_input(f"Min {sweep_var}", value=float(d_min))
        hi = c_max.number_input(f"Max {sweep_var}", value=float(d_max))

        if hi > lo:
            grid = np.linspace(lo, hi, d_n)
            rows = []
            for val in grid:
                kwargs = dict(
                    pollutant=pollutant, BET_m2g=BET_m2g, pore_vol_cm3g=pore_vol_cm3g,
                    C0_mgL=C0_mgL, pH=pH, dose_gL=dose_gL,
                    contact_time_min=contact_time_min, temp_K=temp_K, pH_pzc=pH_pzc,
                    precursor_family=precursor_family, activation_route=activation_route,
                )
                kwargs[sweep_var] = float(val)
                r_df = build_feature_row(**kwargs)
                q_hat = predict_qe(bundle, r_df)
                rows.append({sweep_var: val, "predicted_qe_mgg": q_hat})

            sweep_df = pd.DataFrame(rows)
            best_idx = int(sweep_df["predicted_qe_mgg"].idxmax())
            best_x = sweep_df.loc[best_idx, sweep_var]
            best_y = sweep_df.loc[best_idx, "predicted_qe_mgg"]

            fig_1d, ax_1d = plt.subplots(figsize=(9.5, 4.2))
            ax_1d.plot(sweep_df[sweep_var], sweep_df["predicted_qe_mgg"], color="#1F5A96", linewidth=2.4, marker="o", markersize=4, label="Predicted qe")
            ax_1d.scatter([best_x], [best_y], color="#C0392B", s=95, zorder=5, label=f"Peak: {sweep_var}={best_x:.2f} -> {best_y:.1f} mg/g")
            ax_1d.set_xlabel(lbl, fontsize=11, fontweight="bold")
            ax_1d.set_ylabel("Predicted qe (mg/g)", fontsize=11, fontweight="bold")
            ax_1d.set_title(f"Predicted {pollutant} Adsorption Capacity vs. {lbl}", fontsize=12.5, fontweight="bold")
            ax_1d.grid(True, alpha=0.35)
            ax_1d.legend(frameon=True, facecolor="white")
            plt.tight_layout()
            st.pyplot(fig_1d)
            plt.close(fig_1d)

            st.download_button(
                "Download 1D Sweep Table (CSV)",
                data=sweep_df.to_csv(index=False).encode("utf-8"),
                file_name=f"qe_sweep_{pollutant}_{sweep_var}.csv",
                mime="text/csv",
            )
    else:
        c_x, c_y = st.columns(2)
        var_x = c_x.selectbox("X-Axis Parameter", ["pH", "BET_m2g", "C0_mgL"], index=0)
        var_y = c_y.selectbox("Y-Axis Parameter", ["dose_gL", "C0_mgL", "pH"], index=0)
        if var_x == var_y:
            st.warning("Pick two different parameters for the 2D heatmap.")
        else:
            lbl_x, x_lo, x_hi, _ = SWEEP_SPECS[var_x]
            lbl_y, y_lo, y_hi, _ = SWEEP_SPECS[var_y]
            xs = np.linspace(x_lo, x_hi, 18)
            ys = np.linspace(y_lo, y_hi, 18)
            Z = np.zeros((len(ys), len(xs)))

            for iy, yv in enumerate(ys):
                for ix, xv in enumerate(xs):
                    kwargs = dict(
                        pollutant=pollutant, BET_m2g=BET_m2g, pore_vol_cm3g=pore_vol_cm3g,
                        C0_mgL=C0_mgL, pH=pH, dose_gL=dose_gL,
                        contact_time_min=contact_time_min, temp_K=temp_K, pH_pzc=pH_pzc,
                        precursor_family=precursor_family, activation_route=activation_route,
                    )
                    kwargs[var_x] = float(xv)
                    kwargs[var_y] = float(yv)
                    Z[iy, ix] = predict_qe(bundle, build_feature_row(**kwargs))

            max_iy, max_ix = np.unravel_index(np.argmax(Z), Z.shape)
            fig_2d, ax_2d = plt.subplots(figsize=(8.8, 5.0))
            im = ax_2d.imshow(
                Z, origin="lower", aspect="auto", cmap="viridis",
                extent=[x_lo, x_hi, y_lo, y_hi],
            )
            cbar = fig_2d.colorbar(im, ax=ax_2d)
            cbar.set_label("Predicted qe (mg/g)", fontweight="bold")
            ax_2d.scatter(
                [xs[max_ix]], [ys[max_iy]], color="#FF4B4B", edgecolor="white", s=110,
                label=f"Optimum ({var_x}={xs[max_ix]:.2f}, {var_y}={ys[max_iy]:.2f} -> {Z[max_iy, max_ix]:.1f} mg/g)",
            )
            ax_2d.set_xlabel(lbl_x, fontweight="bold")
            ax_2d.set_ylabel(lbl_y, fontweight="bold")
            ax_2d.set_title(f"2D Screening Map for {pollutant}: {lbl_x} vs. {lbl_y}", fontweight="bold")
            ax_2d.legend(loc="upper right", frameon=True, facecolor="white")
            plt.tight_layout()
            st.pyplot(fig_2d)
            plt.close(fig_2d)


# ------------------------------------------------------------------------------
# TAB 3: MODEL BENCHMARKS & PER-POLLUTANT PERFORMANCE
# ------------------------------------------------------------------------------
with tab3:
    st.subheader("7-Model Dual-Validation Benchmark (Random 5-Fold CV vs. Paper-Grouped GroupKFold)")
    if "benchmark_summary" in bundle:
        bdf = pd.DataFrame(bundle["benchmark_summary"])
        st.dataframe(bdf.style.format(precision=3), use_container_width=True, hide_index=True)

    fig2_path = find_image(artifact_dir, "fig2_model_benchmark_comparison")
    if fig2_path:
        st.image(str(fig2_path), caption="7-Model Benchmark: Row-wise 5-Fold CV vs. Unseen-Paper GroupKFold", use_container_width=True)

    if "tuned_summary" in bundle:
        st.subheader("Hyperparameter-Tuned Top-3 Tree Ensembles")
        st.dataframe(pd.DataFrame(bundle["tuned_summary"]).style.format(precision=3), use_container_width=True, hide_index=True)

    st.subheader("Per-Pollutant Scorecard (Winning Model)")
    if "per_pollutant_metrics" in bundle:
        pdf = pd.DataFrame(bundle["per_pollutant_metrics"])
        st.dataframe(pdf.style.format(precision=3), use_container_width=True, hide_index=True)

    fig3_path = find_image(artifact_dir, "fig3_best_model_diagnostics")
    if fig3_path:
        st.image(str(fig3_path), caption="Parity Plots (Row-wise CV & GroupKFold) and Residual Distribution", use_container_width=True)


# ------------------------------------------------------------------------------
# TAB 4: SHAP INTERPRETABILITY & PROJECT AUDIT
# ------------------------------------------------------------------------------
with tab4:
    st.subheader("Physical Interpretability (SHAP & Permutation Importance)")
    c_sh1, c_sh2 = st.columns(2)

    fig5_path = find_image(artifact_dir, "fig5_shap_beeswarm")
    fig4_path = find_image(artifact_dir, "fig4_permutation_importance")
    if fig5_path:
        c_sh1.image(str(fig5_path), caption="SHAP Summary Beeswarm (log1p(qe) Space)", use_container_width=True)
    if fig4_path:
        c_sh2.image(str(fig4_path), caption="Permutation Feature Importance (R² Drop)", use_container_width=True)

    fig6_path = find_image(artifact_dir, "fig6_shap_dependence")
    if fig6_path:
        st.image(str(fig6_path), caption="SHAP Dependence Plots: BET Surface Area & log1p(C₀ / dose)", use_container_width=True)

    fig1_path = find_image(artifact_dir, "fig1_eda_pollutant_and_correlations")
    if fig1_path:
        st.image(str(fig1_path), caption="Exploratory Data Analysis: Pollutant Capacity Skew & Spearman Correlations", use_container_width=True)

    st.markdown(
        """
        ### Scientific & Anti-Leakage Audit Summary
        * **No Target Leakage:** Post-adsorption equilibrium concentration (`Ce_mgL`) is strictly excluded from all predictors and used solely for mass-balance verification (`286/291` complete rows within `2.0 mg/g`).
        * **Honest Unseen-Paper Generalization:** Alongside row-wise 5-fold CV (`R² = 0.970`), all models are evaluated via **5-fold `GroupKFold` grouped by `paper_id`** so zero rows from a test study appear in training (`R²_log = 0.502` overall; `R²_log = 0.748` and `MedAE = 3.00 mg/g` on Lead).
        * **Non-Negative Physical Predictions:** Training in `log1p(qe)` space eliminates all negative predictions (`0` vs. `164` negative predictions for raw Linear Regression).
        """
    )