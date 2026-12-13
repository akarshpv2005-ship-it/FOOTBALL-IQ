
import streamlit as st
import pandas as pd
import joblib

st.markdown("""
<style>
/* Paste the complete CSS code here */
</style>
""", unsafe_allow_html=True)

st.set_page_config(
    page_title="FootballIQ",
    page_icon="⚽",
    layout="wide"
)

# PASTE CODE 2 (TITLE) HERE

st.markdown("""
<div style="text-align:center; padding:20px;">
    <h1 style="color:#a8ff60 !important; font-size:45px;">
        ⚽ FootballIQ
    </h1>
    <p style="font-size:18px;">
        AI-Powered Football Match Outcome Prediction
    </p>
    <p style="color:#a8ff60 !important;">
        ⚡ ANALYSE • PREDICT • WIN ⚡
    </p>
</div>
""", unsafe_allow_html=True)

# Load saved model
model = joblib.load("models/decision_tree_model.pkl")
model_columns = joblib.load("models/model_columns.pkl")
df = pd.read_csv("data/scraped_dataset.csv")

# CSS styling
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #07111f, #102a35);
    color: white;
}

.block-container {
    padding-top: 2rem;
    max-width: 1200px;
}

h1, h2, h3 {
    color: #ffffff;
}

.hero {
    background: linear-gradient(120deg, #123d36, #176b50);
    padding: 35px;
    border-radius: 20px;
    margin-bottom: 25px;
    border: 1px solid #32e69a;
}

.hero h1 {
    color: #54ffb1;
    font-size: 42px;
    margin-bottom: 5px;
}

.hero p {
    color: #d4f5e5;
    font-size: 16px;
}

.team-card {
    background: #17283a;
    padding: 22px;
    border-radius: 16px;
    border: 1px solid #315064;
    margin-bottom: 15px;
}

.result-card {
    background: linear-gradient(120deg, #164b3b, #102c36);
    padding: 30px;
    border-radius: 18px;
    border: 1px solid #39ef9e;
    text-align: center;
    margin-top: 20px;
}

.result-card h2 {
    color: #55ffb2;
    font-size: 32px;
}

.stButton > button {
    background: #21c77a;
    color: #061b15;
    border: none;
    border-radius: 12px;
    height: 52px;
    font-size: 17px;
    font-weight: bold;
    width: 100%;
}

.stButton > button:hover {
    background: #48efa0;
    color: #061b15;
}

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background-color: #17283a;
    border-radius: 9px;
}

label {
    color: #d8e9e3 !important;
}
</style>
""", unsafe_allow_html=True)

# Header
st.markdown("""
<div class="hero">
    <h1>⚽ FootballIQ</h1>
    <p>SMART FOOTBALL MATCH OUTCOME PREDICTION</p>
    <p>Discover match predictions powered by Decision Tree Machine Learning.</p>
</div>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.title("⚽ FootballIQ")
page = st.sidebar.radio(
    "Navigation",
    ["Match Predictor", "About Project"]
)

if page == "Match Predictor":

    st.subheader("🏟️ Match Configuration")
    st.write("Select the teams and enter their ratings.")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            '<div class="team-card"><h3>🏠 Home Team</h3></div>',
            unsafe_allow_html=True
        )

        home_team = st.selectbox(
            "Select Home Team",
            sorted(df["home_team"].dropna().unique())
        )

        home_rating = st.number_input(
            "Home Team Rating",
            min_value=0.0,
            max_value=10.0,
            value=6.5
        )

    with col2:
        st.markdown(
            '<div class="team-card"><h3>✈️ Away Team</h3></div>',
            unsafe_allow_html=True
        )

        away_team = st.selectbox(
            "Select Away Team",
            sorted(df["away_team"].dropna().unique())
        )

        away_rating = st.number_input(
            "Away Team Rating",
            min_value=0.0,
            max_value=10.0,
            value=6.5
        )

    col3, col4 = st.columns(2)

    with col3:
        league = st.selectbox(
            "Select League",
            sorted(df["league_division"].dropna().unique())
        )

    with col4:
        season = st.selectbox(
            "Select Season",
            sorted(df["season"].dropna().unique())
        )

    st.write("")

    if st.button("⚽ PREDICT MATCH OUTCOME"):

        if home_team == away_team:
            st.error("Please select two different teams.")

        else:
            input_data = pd.DataFrame([{
                "league_division": league,
                "season": season,
                "home_team": home_team,
                "away_team": away_team,
                "home_team_rating": home_rating,
                "away_team_rating": away_rating
            }])

            input_data = pd.get_dummies(
                input_data,
                columns=[
                    "league_division",
                    "season",
                    "home_team",
                    "away_team"
                ]
            )

            input_data = input_data.reindex(
                columns=model_columns,
                fill_value=0
            )

            prediction = model.predict(input_data)[0]
            probabilities = model.predict_proba(input_data)[0]

            result_names = {
                "H": "HOME WIN 🏆",
                "D": "DRAW 🤝",
                "A": "AWAY WIN ⚽"
            }

            st.markdown(
                f"""
                <div class="result-card">
                    <p>MATCH PREDICTION</p>
                    <h2>{result_names[prediction]}</h2>
                    <p>Model confidence: {max(probabilities)*100:.2f}%</p>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.subheader("📊 Outcome Probability")

            probability_data = pd.DataFrame({
                "Outcome": ["Home Win", "Draw", "Away Win"],
                "Probability": [
                    probabilities[list(model.classes_).index("H")] * 100,
                    probabilities[list(model.classes_).index("D")] * 100,
                    probabilities[list(model.classes_).index("A")] * 100
                ]
            })

            st.bar_chart(
                probability_data.set_index("Outcome")
            )

            st.caption(
                "Experimental predictions; not guaranteed match outcomes."
            )

else:
    st.title("About FootballIQ")

    st.write("""
    FootballIQ is a Football Match Outcome Prediction System.

    **Machine Learning Algorithm:** Decision Tree Classifier

    **Prediction Classes:**
    - Home Win
    - Draw
    - Away Win

    **Technologies:**
    - Python
    - Pandas
    - Scikit-learn
    - Streamlit
    - Joblib

    **Current test accuracy:** 61.83%
    """)
