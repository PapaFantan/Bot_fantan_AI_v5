import streamlit as st
from collections import Counter
import joblib
import os
import matplotlib.pyplot as plt

# Page config
st.set_page_config(page_title="BOT PAPA Fantan AI", page_icon="🎲")

# Language selection
lang = st.sidebar.selectbox("🌐 Language / Ngôn ngữ", ["English", "Tiếng Việt"])

# Text dictionary
TEXT = {
    "English": {
        "title": "🎲 BOT PAPA Fantan AI",
        "history": "📜 Recent Results",
        "input": "🎮 Enter next result",
        "undo": "🔙 Undo",
        "reset": "🧹 Reset",
        "no_result": "*No results yet.*",
        "prediction": "🔮 Prediction",
        "top1": "Most likely",
        "top2": "Top 2",
        "top3": "Top 3",
        "stats": "📊 Statistical Probabilities",
        "ai": "🤖 AI Prediction",
        "compare": "⚔️ Comparison"
    },
    "Tiếng Việt": {
        "title": "🎲 BOT PAPA Fantan AI",
        "history": "📜 Kết quả gần nhất",
        "input": "🎮 Nhập kết quả tiếp theo",
        "undo": "🔙 Quay lại",
        "reset": "🧹 Xóa tất cả",
        "no_result": "*Chưa có kết quả.*",
        "prediction": "🔮 Dự đoán",
        "top1": "Khả năng cao nhất",
        "top2": "Top 2",
        "top3": "Top 3",
        "stats": "📊 Xác suất thống kê",
        "ai": "🤖 Dự đoán AI",
        "compare": "⚔️ So sánh"
    }
}

# Load model
MODEL_PATH = os.path.join(os.path.dirname(__file__), "fantan_model_v5.pkl")
try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    st.error(f"❌ Không thể tải model AI: {e}")
    model = None

def predict_ai(history):
    if model and len(history) >= 5:
        input_seq = history[-5:]
        return model.predict([input_seq])[0]
    return None

def get_statistical_probabilities(history):
    recent = history[-5:]
    freq = Counter(recent)
    total = sum(freq.values())
    return {num: round(freq[num] / total * 100, 1) for num in range(1, 5)}

def plot_frequency(freq):
    fig, ax = plt.subplots()
    nums = [1, 2, 3, 4]
    counts = [freq.get(n, 0) for n in nums]
    ax.bar(nums, counts, color="skyblue")
    ax.set_xlabel("Number")
    ax.set_ylabel("Frequency")
    ax.set_title("Recent Frequency (Last 5)")
    st.pyplot(fig)

# Session state
if "history" not in st.session_state:
    st.session_state.history = []

# Title
st.title(TEXT[lang]["title"])

# History display
st.markdown(f"### {TEXT[lang]['history']}")
if st.session_state.history:
    result_str = " | ".join(str(num) for num in st.session_state.history[-20:])
    st.markdown(f"<div style='font-size:24px; font-weight:bold;'>{result_str}</div>", unsafe_allow_html=True)
else:
    st.markdown(TEXT[lang]["no_result"])

# Input buttons
st.markdown(f"### {TEXT[lang]['input']}")
col1, col2, col3, col4, col5, col6 = st.columns(6)

def click_number(n):
    st.session_state.history.append(n)
    st.rerun()

def undo_last():
    if st.session_state.history:
        st.session_state.history.pop()
        st.rerun()

def reset_all():
    st.session_state.history = []
    st.rerun()

with col1:
    if st.button("1️⃣"): click_number(1)
with col2:
    if st.button("2️⃣"): click_number(2)
with col3:
    if st.button("3️⃣"): click_number(3)
with col4:
    if st.button("4️⃣"): click_number(4)
with col5:
    if st.button(TEXT[lang]["undo"]): undo_last()
with col6:
    if st.button(TEXT[lang]["reset"]): reset_all()

# Prediction logic
if len(st.session_state.history) >= 5:
    recent = st.session_state.history[-5:]
    freq = Counter(recent)
    top = freq.most_common()
    pred_1 = top[0][0]
    pred_2 = [x[0] for x in top[:2]]
    pred_3 = [x[0] for x in top[:3]]

    # 1. AI prediction ✅
    ai_pred = predict_ai(st.session_state.history)
    st.markdown(f"### {TEXT[lang]['ai']}")
    if ai_pred:
        st.markdown(f"<h4><strong>{ai_pred}</strong></h4>", unsafe_allow_html=True)
    else:
        st.warning("AI chưa đủ dữ liệu để dự đoán.")

    # 2. Statistical probabilities ✅
    st.markdown(f"### {TEXT[lang]['stats']}")
    probs = get_statistical_probabilities(st.session_state.history)
    for num in range(1, 5):
        st.markdown(f"- {num}: {probs[num]}%")

    # 3. Frequency-based prediction ✅
    st.markdown(f"### {TEXT[lang]['prediction']}")
    st.markdown(f"<h4>{TEXT[lang]['top1']}: <strong>{pred_1}</strong></h4>", unsafe_allow_html=True)
    st.markdown(f"<h4>{TEXT[lang]['top2']}: <strong>{', '.join(map(str, pred_2))}</strong></h4>", unsafe_allow_html=True)
    st.markdown(f"<h4>{TEXT[lang]['top3']}: <strong>{', '.join(map(str, pred_3))}</strong></h4>", unsafe_allow_html=True)

    # 4. Comparison ✅
    st.markdown(f"### {TEXT[lang]['compare']}")
    st.markdown(f"- 🤖 AI Prediction: **{ai_pred if ai_pred else 'N/A'}**")
    st.markdown(f"- 🔮 Most Frequent: **{pred_1}**")

    # 5. Frequency chart ✅
    plot_frequency(freq)