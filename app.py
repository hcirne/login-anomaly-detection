"""Streamlit app: risk-based authentication score for one login (or a CSV of logins).

Run locally with:  streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "final_model.joblib"
META_PATH = ROOT / "models" / "meta.json"
SAMPLE_PATH = ROOT / "data" / "processed" / "rba_processed_sample.parquet"
REPORTS = ROOT / "reports"
FIGS = REPORTS / "figures"

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
OTHER = "Other (not in top 30)"

st.set_page_config(page_title="Login risk scorer", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_meta():
    with open(META_PATH) as fh:
        return json.load(fh)


@st.cache_data
def load_test_rows():
    df = pd.read_parquet(SAMPLE_PATH)
    return df[df["split"] == "test"].reset_index(drop=True)


model = load_model()
meta = load_meta()
FEATURES = meta["features"]
THR_2FA = meta["thresholds"]["twofa_from"]
THR_BLOCK = meta["thresholds"]["block_from"]
FILL = meta["fill_values"]
LEVELS = meta["category_levels"]


def decide(p):
    if p >= THR_BLOCK:
        return "Block"
    if p >= THR_2FA:
        return "Ask for 2FA"
    return "Allow"


def add_derived(df):
    """Fill the columns that follow from other inputs, the same way the notebook built them."""
    df = df.copy()
    df["is_night"] = ((df["hour"] >= 22) | (df["hour"] < 6)).astype(int)
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    missing = df["rtt_ms"].isna().astype(int)
    if "rtt_missing" in df:  # processed rows already have the median filled in and the flag set
        missing = missing | pd.to_numeric(df["rtt_missing"]).fillna(0).astype(int)
    df["rtt_missing"] = missing
    df["rtt_ms"] = pd.to_numeric(df["rtt_ms"]).fillna(FILL["rtt_median"])
    df["is_first_login"] = (df["user_login_count"] == 0).astype(int)
    df["hours_since_last_login"] = pd.to_numeric(df["hours_since_last_login"]).fillna(FILL["long_ago_gap_hours"])
    for c in meta["cat_features"]:
        df[c] = df[c].astype(str)
    return df


def score(df):
    return model.predict_proba(df[FEATURES])[:, 1]


def show_decision(p):
    action = decide(p)
    colour = {"Allow": "green", "Ask for 2FA": "orange", "Block": "red"}[action]
    c1, c2 = st.columns(2)
    c1.metric("Attack-IP risk score", f"{p:.3f}")
    c2.markdown(f"### Decision: :{colour}[{action}]")
    st.progress(min(float(p), 1.0))
    st.caption(f"Allow below {THR_2FA:.3f} · 2FA from {THR_2FA:.3f} · Block from {THR_BLOCK:.3f}. "
               "Both thresholds were chosen on the validation set.")


# ---------------------------------------------------------------- header
st.title("Risk-based authentication: login risk scorer")
st.write(
    f"Final model: **{meta['final_model']}**. It scores how likely a login comes from an attacker IP, "
    "then maps the score to **Allow / Ask for 2FA / Block**."
)
st.caption("Data: " + meta["data"] + ". The values are synthetic, so the results describe the method, not a real service.")

tab_one, tab_batch, tab_card = st.tabs(["Score a login", "Batch (CSV)", "Model card"])

# ---------------------------------------------------------------- tab 1
with tab_one:
    test_rows = load_test_rows()

    st.subheader("Start from a real test login (optional)")
    c1, c2, c3 = st.columns(3)
    picked = None
    if c1.button("Random normal login"):
        picked = test_rows[~test_rows["is_attack_ip"]].sample(1).iloc[0].to_dict()
    if c2.button("Random attack login"):
        picked = test_rows[test_rows["is_attack_ip"]].sample(1).iloc[0].to_dict()
    if c3.button("Clear") or picked is not None:
        # a new form version so every input picks up the new default values
        st.session_state["example"] = picked
        st.session_state["form_version"] = st.session_state.get("form_version", 0) + 1
    version = st.session_state.get("form_version", 0)
    ex = st.session_state.get("example")
    if ex is not None:
        label = "attack IP" if ex["is_attack_ip"] else "normal"
        st.info(f"Loaded a test-set login from {ex['ts']:%Y-%m-%d %H:%M}. True label: **{label}**.")

    def default(name, fallback):
        return ex[name] if ex is not None else fallback

    def cat_input(col, name, label):
        options = LEVELS[name] + [OTHER]
        value = str(default(name, "NO" if name == "country" else LEVELS[name][0]))
        index = options.index(value) if value in options else len(options) - 1
        return col.selectbox(label, options, index=index, key=f"{name}_{version}")

    with st.form("one_login"):
        st.subheader("The login")
        a, b, c = st.columns(3)
        country = cat_input(a, "country", "Country")
        asn = cat_input(b, "asn", "ASN (network)")
        device_type = cat_input(c, "device_type", "Device type")
        os_family = cat_input(a, "os_family", "Operating system")
        browser_family = cat_input(b, "browser_family", "Browser")
        login_ok = c.radio("Password check", ["Successful", "Failed"],
                           index=0 if default("login_successful", 1) else 1, horizontal=True,
                           key=f"ok_{version}")
        hour = a.slider("Hour of day", 0, 23, int(default("hour", 12)), key=f"hour_{version}")
        day = b.selectbox("Day of week", DAYS, index=int(default("dayofweek", 0)), key=f"day_{version}")
        rtt_known = c.checkbox("Round-trip time is known", value=ex is not None and not ex["rtt_missing"],
                               key=f"rttk_{version}")
        rtt = c.number_input("Round-trip time [ms]", 0.0, 100000.0, float(default("rtt_ms", FILL["rtt_median"])),
                              key=f"rtt_{version}")

        st.subheader("This user's earlier logins")
        a, b, c = st.columns(3)
        n_before = a.number_input("Number of earlier logins", 0, 5000, int(default("user_login_count", 10)),
                                    key=f"n_{version}")
        fails = a.number_input("Earlier failed logins", 0, 5000, int(default("prior_fail_count", 0)), key=f"fails_{version}")
        gap = b.number_input("Hours since last login", 0.0, 10000.0,
                             float(round(default("hours_since_last_login", 24.0), 2)), key=f"gap_{version}")
        new_country = c.checkbox("New country for this user", value=bool(default("is_new_country", 0)),
                                  key=f"nc_{version}")
        new_asn = c.checkbox("New network (ASN) for this user", value=bool(default("is_new_asn", 0)),
                              key=f"na_{version}")
        new_device = c.checkbox("New device for this user", value=bool(default("is_new_device", 0)),
                                 key=f"nd_{version}")
        b.caption("For a first login (0 earlier logins) the gap and the 'new' flags are set automatically.")

        submitted = st.form_submit_button("Score this login", type="primary")

    if submitted:
        first = n_before == 0
        row = pd.DataFrame([{
            "rtt_ms": rtt if rtt_known else None,
            "login_successful": int(login_ok == "Successful"),
            "user_login_count": n_before,
            "is_new_country": 1 if first else int(new_country),
            "is_new_asn": 1 if first else int(new_asn),
            "is_new_device": 1 if first else int(new_device),
            "hours_since_last_login": None if first else gap,
            "prior_fail_count": 0 if first else fails,
            "hour": hour,
            "dayofweek": DAYS.index(day),
            "country": country, "asn": asn, "device_type": device_type,
            "os_family": os_family, "browser_family": browser_family,
        }])
        row = add_derived(row)
        show_decision(score(row)[0])
        with st.expander("Feature values sent to the model"):
            st.dataframe(row[FEATURES].T.rename(columns={0: "value"}).astype(str))

# ---------------------------------------------------------------- tab 2
with tab_batch:
    st.write("Upload a CSV with one row per login. It needs these columns (same names as in the notebook):")
    st.code(", ".join(FEATURES))
    st.caption("Empty rtt_ms or hours_since_last_login are filled like in training, and the time flags are recomputed.")

    template = load_test_rows()[FEATURES].head(20)
    st.download_button("Download an example CSV (20 test logins)", template.to_csv(index=False),
                       file_name="example_logins.csv", mime="text/csv")

    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        data = pd.read_csv(up, dtype={c: str for c in meta["cat_features"]})
        missing = [c for c in FEATURES if c not in data.columns]
        if missing:
            st.error("Missing columns: " + ", ".join(missing))
        else:
            data = add_derived(data)
            data["risk_score"] = score(data)
            data["decision"] = data["risk_score"].apply(decide)
            st.write(data["decision"].value_counts().rename("logins"))
            st.dataframe(data, width="stretch")
            st.download_button("Download scored CSV", data.to_csv(index=False),
                               file_name="scored_logins.csv", mime="text/csv")

# ---------------------------------------------------------------- tab 3
with tab_card:
    st.subheader("Test-set results (touched once, at the end)")
    m2, mb = meta["test_metrics"]["2FA threshold"], meta["test_metrics"]["Block threshold"]
    a, b, c, d = st.columns(4)
    a.metric("ROC-AUC", f"{m2['roc_auc']:.3f}")
    b.metric("Recall at 2FA threshold", f"{m2['recall']:.1%}")
    c.metric("False-positive rate at 2FA", f"{m2['fpr']:.1%}")
    d.metric("False-positive rate at Block", f"{mb['fpr']:.1%}")

    st.dataframe(pd.read_csv(REPORTS / "results_test.csv", index_col=0), width="stretch")
    if meta.get("dropped_features"):
        st.caption("Features removed by permutation importance: " + ", ".join(meta["dropped_features"]) + ".")

    figures = [
        ("17_roc_pr_test.png", "ROC and precision-recall curves (test)"),
        ("17_confusion_matrices.png", "Confusion matrices"),
        ("16_metrics_vs_threshold.png", "Precision / recall / F1 against the threshold"),
        ("14_feature_importance.png", "Feature importance and permutation importance"),
        ("18_pdp_top_features.png", "Partial dependence of the strongest features"),
        ("16_learning_curve_final.png", "Learning curve of the final model"),
    ]
    for i in range(0, len(figures), 2):
        cols = st.columns(2)
        for col, (name, caption) in zip(cols, figures[i:i + 2]):
            if (FIGS / name).exists():
                col.image(str(FIGS / name), caption=caption, width="stretch")
