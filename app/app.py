from pathlib import Path
import requests
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "reports" / "results"
API_URL = "http://127.0.0.1:8000/api/demo-score"

st.set_page_config(page_title="AdultIQ | Income Intelligence", page_icon="◈", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

/* Dark is the default; Streamlit's theme attribute switches the variables. */
:root {
  --app-bg:#0b1725; --sidebar-bg:#0b1928; --surface:#122338;
  --surface-soft:#172b41; --border:#2a4057; --text:#edf4fb;
  --muted:#a8b8c9; --subtle:#8499ae; --accent:#35b9c9;
  --accent-text:#06232a; --input-bg:#14263a;
}
html[data-theme="light"], [data-theme="light"] {
  --app-bg:#f3f6fa; --sidebar-bg:#ffffff; --surface:#ffffff;
  --surface-soft:#f5f8fb; --border:#dce4ec; --text:#17283b;
  --muted:#526579; --subtle:#6c7f92; --accent:#087f91;
  --accent-text:#ffffff; --input-bg:#ffffff;
}
.stApp {
  background:var(--app-bg)!important; color:var(--text)!important;
  font-family:'DM Sans',sans-serif;
  transition:background-color .25s ease,color .25s ease;
}
[data-testid="stSidebar"] {
  background:var(--sidebar-bg)!important;
  border-right:1px solid var(--border);
}
.block-container {max-width:1400px;padding-top:2rem;padding-bottom:2.5rem}

/* Top chrome: keep Streamlit header in the same palette as the page. */
[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stDecoration"] {
  background:var(--app-bg)!important;
}
[data-testid="stHeader"] {
  border-bottom:1px solid var(--border)!important;
}
[data-testid="stToolbar"] button,
[data-testid="stHeader"] button,
[data-testid="stToolbar"] svg,
[data-testid="stHeader"] svg {
  color:var(--text)!important;
  fill:var(--text)!important;
}

h1,h2,h3,h4,h5,p,label,li,small {color:var(--text)}
h1,h2,h3 {font-family:'Space Grotesk',sans-serif!important}
[data-testid="stMarkdownContainer"] p {color:var(--muted)}
.stCaption, [data-testid="stCaptionContainer"] {color:var(--subtle)!important}
.hero {
  padding:27px 29px;border:1px solid var(--border);border-radius:16px;
  background:var(--surface);margin-bottom:22px;
  transition:background-color .25s ease,border-color .25s ease;
}
.eyebrow {color:var(--accent);font-size:10px;font-weight:700;letter-spacing:1.7px}
.hero-title {font-family:'Space Grotesk';font-size:clamp(25px,3vw,34px);
  font-weight:700;margin:8px 0;color:var(--text)}
.hero-sub {color:var(--muted);font-size:13px;line-height:1.65}
.kpi {
  background:var(--surface);border:1px solid var(--border);
  border-radius:13px;padding:17px;min-height:110px;
  transition:transform .2s ease,border-color .2s ease,box-shadow .2s ease;
}
.kpi {margin-bottom:16px;}
.kpi:hover {transform:translateY(-2px);border-color:var(--accent);
  box-shadow:0 6px 16px rgba(20,45,65,.09)}
.kpi-label {color:var(--subtle);font-size:10px;font-weight:700;letter-spacing:1px}
.kpi-value {font-family:'Space Grotesk';font-size:28px;font-weight:700;color:var(--text);margin-top:8px}
.kpi-note {font-size:10px;color:var(--subtle)}
.panel {background:var(--surface);border:1px solid var(--border);
  border-radius:14px;padding:20px;margin-bottom:14px}
.panel-title {font-family:'Space Grotesk';font-weight:700;font-size:16px;color:var(--text);margin-bottom:8px}
.muted {font-size:13px;line-height:1.65;color:var(--muted)}
.result {background:var(--surface);border:1px solid var(--accent);
  border-radius:15px;padding:22px}
.result-label {font-size:10px;color:var(--subtle);letter-spacing:1px}
.result-value {font-family:'Space Grotesk';font-size:26px;font-weight:700;color:var(--text);margin:8px 0}

/* Sidebar navigation uses real buttons, not a radio list. */
.sidebar-brand {font-family:'Space Grotesk';font-size:25px;font-weight:700;color:var(--text);margin-bottom:2px}
.sidebar-sub {font-size:9px;letter-spacing:1.8px;color:var(--subtle);margin:0 0 26px 2px}
.sidebar-heading {font-size:10px;font-weight:700;letter-spacing:1.5px;color:var(--subtle);margin:12px 0 8px}
[data-testid="stSidebar"] div.stButton {margin:0 0 5px}
[data-testid="stSidebar"] div.stButton>button {
  width:100%;text-align:left;justify-content:flex-start;
  background:transparent!important;color:var(--muted)!important;
  border:1px solid transparent!important;border-radius:9px;
  padding:9px 12px;min-height:40px;font-weight:600;
  transition:background-color .18s ease,border-color .18s ease,color .18s ease,transform .18s ease;
  box-shadow:none!important;
}
[data-testid="stSidebar"] div.stButton>button:hover {
  background:var(--surface-soft)!important;color:var(--text)!important;
  border-color:var(--border)!important;transform:translateX(2px);
}
[data-testid="stSidebar"] div.stButton>button[kind="primary"] {
  background:color-mix(in srgb,var(--accent) 13%,var(--surface))!important;
  color:var(--text)!important;border-color:color-mix(in srgb,var(--accent) 38%,var(--border))!important;
  box-shadow:inset 3px 0 0 var(--accent)!important;
}
.sidebar-meta {border-top:1px solid var(--border);margin-top:22px;padding:17px 5px 0}
.sidebar-meta p {font-size:11px;color:var(--subtle)!important;line-height:1.6;margin:5px 0}
div.stButton>button,div.stFormSubmitButton>button {
  background:var(--accent)!important;color:var(--accent-text)!important;
  border:1px solid var(--accent)!important;border-radius:9px;font-weight:700;
  transition:filter .18s ease,transform .18s ease;
}
div.stButton>button:hover,div.stFormSubmitButton>button:hover {filter:brightness(1.06);transform:translateY(-1px)}

div.stButton>button,
div.stFormSubmitButton>button,
[data-testid="stForm"] button[kind="primary"] {
  color:var(--accent-text)!important;
  opacity:1!important;
}
div.stButton>button *,
div.stFormSubmitButton>button *,
[data-testid="stForm"] button[kind="primary"] * {
  color:inherit!important;
  opacity:1!important;
  fill:currentColor!important;
}
div.stFormSubmitButton>button:disabled,
div.stFormSubmitButton>button[disabled] {
  color:var(--accent-text)!important;
  opacity:.88!important;
}
[data-testid="stSidebar"] div.stButton>button,
[data-testid="stSidebar"] div.stButton>button * {
  color:var(--text)!important;
}



/* Keep native Streamlit charts; align chart canvas, labels and axes with active theme. */
[data-testid="stVegaLiteChart"],
[data-testid="stArrowVegaLiteChart"],
[data-testid="stVegaLiteChart"] > div,
[data-testid="stArrowVegaLiteChart"] > div,
.vega-embed, .vega-embed details {
  background:transparent!important;
}
[data-testid="stVegaLiteChart"] svg text,
[data-testid="stArrowVegaLiteChart"] svg text,
.vega-embed svg text {
  fill:var(--muted)!important;
}
[data-testid="stVegaLiteChart"] svg .role-axis-domain,
[data-testid="stVegaLiteChart"] svg .role-axis-tick,
[data-testid="stVegaLiteChart"] svg .role-grid,
[data-testid="stArrowVegaLiteChart"] svg .role-axis-domain,
[data-testid="stArrowVegaLiteChart"] svg .role-axis-tick,
[data-testid="stArrowVegaLiteChart"] svg .role-grid {
  stroke:var(--border)!important;
}
[data-testid="stVegaLiteChart"] svg .role-legend-title,
[data-testid="stVegaLiteChart"] svg .role-title,
[data-testid="stArrowVegaLiteChart"] svg .role-legend-title,
[data-testid="stArrowVegaLiteChart"] svg .role-title {
  fill:var(--text)!important;
}

[data-testid="stDataFrame"] * {color:inherit}
[data-testid="stDataFrame"] {margin:8px 0 18px}
[data-testid="stDataFrame"] iframe {color-scheme:light}
h2,h3,h4 {color:var(--text)!important}
[data-testid="stMarkdownContainer"] h3,
[data-testid="stMarkdownContainer"] h4 {margin-top:1.35rem;margin-bottom:.75rem}

div[data-testid="stMetric"] {background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:13px}
div[data-testid="stMetric"] label,div[data-testid="stMetric"] [data-testid="stMetricValue"] {color:var(--text)!important}
input,textarea,[data-baseweb="select"]>div {background:var(--input-bg)!important;color:var(--text)!important}
[data-testid="stDataFrame"] {border:1px solid var(--border);border-radius:10px;overflow:hidden}
.stProgress>div>div>div>div {background:var(--accent)}
hr {border-color:var(--border)!important}

/* Prediction result cards: consistent padding and vertical rhythm. */
[data-testid="stHorizontalBlock"] [data-testid="stVerticalBlockBorderWrapper"] {
  border-color:var(--border)!important;
  border-radius:14px!important;
  background:var(--surface)!important;
}
[data-testid="stHorizontalBlock"] [data-testid="stVerticalBlockBorderWrapper"] > div {
  padding:18px!important;
}
[data-testid="stProgress"] {margin:8px 0 3px!important}

@media(prefers-reduced-motion:reduce) {
  *,*:before,*:after {transition:none!important;animation:none!important;scroll-behavior:auto!important}
}
</style>
""", unsafe_allow_html=True)

def csv(name):
    p = RESULTS / name
    try:
        return pd.read_csv(p) if p.exists() else None
    except Exception:
        return None

def hero(kicker, title, subtitle):
    st.markdown(f'<div class="hero"><div class="eyebrow">{kicker}</div><div class="hero-title">{title}</div><div class="hero-sub">{subtitle}</div></div>', unsafe_allow_html=True)

def card(label, value, note):
    st.markdown(f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div><div class="kpi-note">{note}</div></div>', unsafe_allow_html=True)

def pct(x):
    return f"{float(x):.2%}"


# Button-based sidebar navigation. Session state keeps the selected page.
if "adultiq_page" not in st.session_state:
    st.session_state.adultiq_page = "Overview"

def set_page(value):
    st.session_state.adultiq_page = value

def reset_prediction_form():
    """Restore the prediction form to its example values."""
    defaults = {
        "pred_age": 35,
        "pred_workclass": "Private",
        "pred_occupation": "Exec-managerial",
        "pred_relationship": "Not-in-family",
        "pred_education": "Bachelors",
        "pred_education_num": 13,
        "pred_marital_status": "Never-married",
        "pred_sex": "Male",
        "pred_race": "White",
        "pred_fnlwgt": 100000,
        "pred_hours": 40,
        "pred_country": "United-States",
        "pred_gain": 0,
        "pred_loss": 0,
    }
    for key, value in defaults.items():
        st.session_state[key] = value

with st.sidebar:
    st.markdown(
        '<div class="sidebar-brand">◈ Adult<span style="color:var(--accent)">IQ</span></div>'
        '<div class="sidebar-sub">INCOME INTELLIGENCE</div>'
        '<div class="sidebar-heading">WORKSPACE</div>',
        unsafe_allow_html=True,
    )
    for label, icon in [
        ("Overview", "⌂"),
        ("AI Prediction", "✦"),
        ("Model Analytics", "▥"),
    ]:
        selected = st.session_state.adultiq_page == label
        st.button(
            f"{icon}   {label}",
            key=f"nav_{label}",
            type="primary" if selected else "secondary",
            use_container_width=True,
            on_click=set_page,
            args=(label,),
        )
    st.markdown(
        '<div class="sidebar-meta"><p><b>MODEL · LOGISTIC REGRESSION</b></p>'
        '<p>UCI Adult Census Income Dataset</p>'
        '<p>Academic prototype · v1.1</p></div>',
        unsafe_allow_html=True,
    )
page = st.session_state.adultiq_page

test = csv("final_test_metrics.csv")
sex = csv("fairness_by_sex.csv")
race = csv("fairness_by_race.csv")
errors = csv("error_summary.csv")
intersection = csv("fairness_intersectional.csv")

if page == "Overview":
    hero("MACHINE LEARNING · CLASSIFICATION", "Understanding income patterns with AI.", "A Logistic Regression application built on the UCI Adult Census Income dataset, combining prediction, model evaluation and demographic fairness analysis.")
    if test is not None and not test.empty:
        r = test.iloc[0]
        cols = st.columns(4)
        for c, args in zip(cols, [
            ("ACCURACY", pct(r.accuracy), "Test set performance"),
            ("F1 SCORE", pct(r.f1), "Precision / Recall balance"),
            ("ROC–AUC", f"{r.roc_auc:.3f}", "Discrimination ability"),
            ("PR–AUC", f"{r.pr_auc:.3f}", "Positive-class performance")
        ]):
            with c: card(*args)
    st.markdown('<div class="panel"><div class="panel-title">Project overview</div><div class="muted">Mục tiêu: phân loại mức thu nhập thành hai nhóm ≤50K và &gt;50K USD/năm. Mô hình được huấn luyện bằng Logistic Regression và đánh giá trên tập Test độc lập.</div><hr><div class="panel-title">Machine learning workflow</div><div class="muted">01 · Data collection & understanding<br>02 · EDA and preprocessing<br>03 · Train / Validation / Test split<br>04 · Logistic Regression training<br>05 · Evaluation, error analysis & fairness audit<br>06 · API and interactive web application</div></div>', unsafe_allow_html=True)
    st.info("Responsible use: chỉ phục vụ học tập và nghiên cứu; không dùng cho tuyển dụng, tín dụng hoặc quyết định ảnh hưởng đến cá nhân.")

elif page == "AI Prediction":
    hero("INTERACTIVE DEMO", "AI income prediction", "Nhập hồ sơ mẫu để gửi yêu cầu tới FastAPI. Mô hình sử dụng Pipeline đã huấn luyện ở giai đoạn trước.")
    st.caption("LIVE API · 127.0.0.1:8000")

    with st.expander("Hướng dẫn 14 thuộc tính đầu vào", expanded=False):
        st.markdown("""
        | Thuộc tính | Ý nghĩa |
        |---|---|
        | **Age** | Tuổi của cá nhân (17–100). |
        | **Workclass** | Nhóm/cơ quan hoặc hình thức làm việc. |
        | **Fnlwgt** | Trọng số mẫu điều tra dân số (không phải thu nhập). |
        | **Education** | Trình độ học vấn. |
        | **Education-num** | Mã số thể hiện số năm/trình độ học vấn (1–16). |
        | **Marital status** | Tình trạng hôn nhân. |
        | **Occupation** | Nghề nghiệp. |
        | **Relationship** | Vai trò quan hệ trong hộ gia đình. |
        | **Race** | Nhóm chủng tộc theo nhãn của bộ dữ liệu. |
        | **Sex** | Giới tính theo nhãn của bộ dữ liệu. |
        | **Capital gain** | Khoản lãi vốn ghi nhận trong dữ liệu. |
        | **Capital loss** | Khoản lỗ vốn ghi nhận trong dữ liệu. |
        | **Hours per week** | Số giờ làm việc mỗi tuần (1–99). |
        | **Native country** | Quốc gia xuất xứ được ghi trong dữ liệu. |

        Các trường Race và Sex là thuộc tính nhạy cảm; chỉ sử dụng để minh họa và phân tích học thuật.
        """)

    with st.form("prediction_form"):
        st.markdown("#### 01 / Personal & employment profile")
        a, b, c = st.columns(3)
        with a:
            age = st.number_input("Age", 17, 100, 35, key="pred_age",
                                  help="Tuổi của cá nhân; giá trị hợp lệ từ 17 đến 100.")
            workclass = st.selectbox("Workclass", ["Private","Self-emp-not-inc","Self-emp-inc","Federal-gov","Local-gov","State-gov","Without-pay","Never-worked"],
                                     key="pred_workclass", help="Nhóm/cơ quan hoặc hình thức làm việc.")
            occupation = st.selectbox("Occupation", ["Exec-managerial","Prof-specialty","Adm-clerical","Sales","Craft-repair","Other-service","Machine-op-inspct","Transport-moving","Handlers-cleaners","Farming-fishing","Tech-support","Protective-serv","Priv-house-serv","Armed-Forces"],
                                      key="pred_occupation", help="Nghề nghiệp được ghi nhận trong bộ dữ liệu.")
            relationship = st.selectbox("Relationship", ["Husband","Wife","Own-child","Unmarried","Not-in-family","Other-relative"],
                                        key="pred_relationship", help="Vai trò quan hệ trong hộ gia đình.")
        with b:
            education = st.selectbox("Education", ["Bachelors","HS-grad","Some-college","Masters","Doctorate","Assoc-voc","Assoc-acdm","11th","10th","9th","7th-8th","12th","5th-6th","1st-4th","Preschool","Prof-school"],
                                     key="pred_education", help="Trình độ học vấn.")
            education_num = st.number_input("Education-num", 1, 16, 13, key="pred_education_num",
                                            help="Mã số trình độ học vấn, từ 1 đến 16.")
            marital_status = st.selectbox("Marital status", ["Married-civ-spouse","Never-married","Divorced","Separated","Widowed","Married-spouse-absent","Married-AF-spouse"],
                                          key="pred_marital_status", help="Tình trạng hôn nhân.")
            sex = st.selectbox("Sex", ["Male","Female"], key="pred_sex",
                               help="Thuộc tính nhạy cảm có trong bộ dữ liệu Adult.")
        with c:
            race = st.selectbox("Race", ["White","Black","Asian-Pac-Islander","Amer-Indian-Eskimo","Other"],
                                key="pred_race", help="Nhãn nhóm chủng tộc trong bộ dữ liệu; đây là thuộc tính nhạy cảm.")
            fnlwgt = st.number_input("Fnlwgt", min_value=1, value=100000, key="pred_fnlwgt",
                                     help="Trọng số mẫu điều tra dân số, không phải mức lương.")
            hours = st.number_input("Hours per week", 1, 99, 40, key="pred_hours",
                                    help="Số giờ làm việc mỗi tuần.")
            country = st.text_input("Native country", "United-States", key="pred_country",
                                    help="Quốc gia xuất xứ; nhập theo nhãn trong dữ liệu nếu có thể.")
        st.markdown("#### 02 / Financial details")
        d, e = st.columns(2)
        with d:
            gain = st.number_input("Capital gain", min_value=0, value=0, key="pred_gain",
                                   help="Khoản lãi vốn ghi nhận trong dữ liệu.")
        with e:
            loss = st.number_input("Capital loss", min_value=0, value=0, key="pred_loss",
                                   help="Khoản lỗ vốn ghi nhận trong dữ liệu.")

        submit_col, reset_col = st.columns([3, 1])
        with submit_col:
            submit = st.form_submit_button("Run AI prediction  →", use_container_width=True)
        with reset_col:
            st.form_submit_button("↺ Reset form", use_container_width=True,
                                  on_click=reset_prediction_form)

    if submit:
        features = {"age":age,"workclass":workclass,"fnlwgt":fnlwgt,"education":education,
                    "education-num":education_num,"marital-status":marital_status,
                    "occupation":occupation,"relationship":relationship,"race":race,"sex":sex,
                    "capital-gain":gain,"capital-loss":loss,"hours-per-week":hours,
                    "native-country":country.strip()}
        try:
            with st.spinner("Model is evaluating the input profile..."):
                response = requests.post(API_URL, json={"features":features}, timeout=20)
            if response.ok:
                result = response.json()
                probability = float(result["probability_over_50K"])
                left, right = st.columns([1.1, .9])
                with left:
                    st.markdown(f'<div class="result"><div class="result-label">MODEL OUTPUT</div><div class="result-value">{"Income above 50K" if result["prediction"] == ">50K" else "Income at or below 50K"}</div><div class="muted">Predicted class · {result["prediction"]}</div><hr><div class="result-label">PROBABILITY OF INCOME ABOVE 50K</div><div style="font-family:Space Grotesk;font-size:38px;font-weight:700;color:#45d6e8">{probability:.1%}</div><div class="muted">Decision threshold: {result["threshold"]:.2f}</div></div>', unsafe_allow_html=True)
                with right:
                    with st.container(border=True):
                        st.markdown("#### Probability profile")
                        st.progress(probability)
                        st.caption(f">50K · {probability:.1%}")
                        st.progress(1-probability)
                        st.caption(f"≤50K · {1-probability:.1%}")
                st.warning("Đây là ước lượng thống kê từ dữ liệu Adult, không phải sự thật xác nhận về thu nhập cá nhân. Không sử dụng cho quyết định tuyển dụng hoặc tín dụng.")
            else:
                st.error(f"API error {response.status_code}")
                try:
                    st.json(response.json())
                except ValueError:
                    st.code(response.text)
        except requests.exceptions.ConnectionError:
            st.error("Không kết nối được FastAPI. Hãy chạy Backend tại cổng 8000 trước.")
        except requests.exceptions.RequestException as exc:
            st.error(f"Không thể gửi yêu cầu: {exc}")
        except (KeyError, TypeError, ValueError) as exc:
            st.error(f"Phản hồi từ API không đúng định dạng mong đợi: {exc}")

else:
    hero("MODEL PERFORMANCE & RESPONSIBLE AI", "Model analytics", "Đánh giá hiệu năng trên tập Test và kiểm tra sự khác biệt giữa các nhóm nhân khẩu học.")
    if test is not None and not test.empty:
        r=test.iloc[0]
        cols=st.columns(4)
        for c,(label,val) in zip(cols,[("Accuracy",pct(r.accuracy)),("Precision",pct(r.precision)),("Recall",pct(r.recall)),("F1-score",pct(r.f1))]):
            with c: st.metric(label,val)
    st.markdown("### Demographic fairness · Sex")
    if sex is not None:
        st.dataframe(sex[["group","samples","precision","recall","f1","TPR","FPR","selection_rate"]].style.format({k:"{:.2%}" for k in ["precision","recall","f1","TPR","FPR","selection_rate"]}),use_container_width=True,hide_index=True)
        st.bar_chart(sex.set_index("group")[["TPR","FPR"]], stack=False)
    else: st.warning("Không tìm thấy fairness_by_sex.csv")
    st.markdown("### Demographic fairness · Race")
    if race is not None:
        st.dataframe(race[["group","samples","precision","recall","f1","TPR","FPR","selection_rate"]].style.format({k:"{:.2%}" for k in ["precision","recall","f1","TPR","FPR","selection_rate"]}),use_container_width=True,hide_index=True)
        st.bar_chart(race.set_index("group")[["TPR","FPR"]], stack=False)
    else: st.warning("Không tìm thấy fairness_by_race.csv")
    st.markdown("### Error analysis")
    if errors is not None:
        st.dataframe(errors,use_container_width=True,hide_index=True)
        st.bar_chart(errors.set_index("error_type")["count"])
    if intersection is not None:
        st.markdown("### Intersectional analysis")
        st.dataframe(intersection[["sex","race","samples","TPR","FPR","f1","small_group_warning"]].style.format({"TPR":"{:.2%}","FPR":"{:.2%}","f1":"{:.2%}"}),use_container_width=True,hide_index=True)
    st.markdown('<div class="panel"><div class="panel-title">Responsible AI note</div><div class="muted">Chênh lệch TPR/FPR là thống kê mô tả trên tập kiểm thử, không chứng minh quan hệ nhân quả. Một số nhóm có số mẫu dương/âm nhỏ nên ước lượng có độ bất định cao. Mô hình chỉ dùng cho học tập và nghiên cứu.</div></div>',unsafe_allow_html=True)

st.markdown("<hr><div style='display:flex;justify-content:space-between;color:#71869d;font-size:11px'><span>AdultIQ · Adult Income Classification</span><span>Educational prototype · FastAPI + Streamlit</span></div>",unsafe_allow_html=True)
