import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from google import genai
from google.genai import types

st.set_page_config(page_title="FoodScout Bangalore", page_icon="🍛",
                   layout="wide")

SAFFRON, CHILLI, MINT = "#FFB000", "#FF5A4E", "#3DDC97"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Baloo+2:wght@600;800&family=Nunito+Sans:wght@400;700&display=swap');
.stApp {font-family:'Nunito Sans',sans-serif;}
h1,h2,h3 {font-family:'Baloo 2',sans-serif !important;}
.awning {height:34px; border-radius:14px 14px 0 0;
  background:repeating-linear-gradient(90deg,#FF5A4E 0 40px,#FFF1D6 40px 80px);}
.shop {background:#3A1F4D; padding:22px 28px; margin-bottom:18px;
  border-radius:0 0 22px 22px; color:#FFF1D6;}
.shop h1 {margin:0; padding:0; color:#FFB000;
  font-size:clamp(2rem,6vw,3.6rem);}
.shop p {margin:0; font-size:1.05rem;}
[data-testid="stMetric"] {background:#2A1838; padding:14px 18px;
  border-radius:16px; border-bottom:5px solid #FFB000;}
</style>
<div class="awning"></div>
<div class="shop"><h1>FoodScout Bangalore</h1>
<p>Find where to eat, or where to open your next restaurant.</p></div>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    return pd.read_csv("clean_zomato.csv")


@st.cache_resource
def load_model():
    return joblib.load("model.pkl")


df = load_data()
model = load_model()


def style(fig, height=380):
    fig.update_layout(template="plotly_dark", height=height,
                      paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=10, r=10, t=40, b=10))
    return fig


with st.sidebar:
    st.header("Your area")
    areas = sorted(df["location"].unique())
    area = st.selectbox("Pick a neighbourhood", areas)
    key = st.text_input("Gemini API key", type="password",
                        help="Needed only for the AI chat")

here = df[df["location"] == area]

a, b, c = st.columns(3)
a.metric("Restaurants", f"{len(here):,}")
b.metric("Average rating", f"{here['rate'].mean():.2f} ★",
         f"{here['rate'].mean() - df['rate'].mean():+.2f} vs city")
c.metric("Cost for two", f"₹{here['cost'].mean():,.0f}",
         f"{here['cost'].mean() - df['cost'].mean():+,.0f} vs city",
         delta_color="inverse")

find, explore, predict, chat = st.tabs(
    ["🍽️ Find food", "📊 Explore", "⭐ Predict rating", "🤖 Ask AI"])

with find:
    st.subheader(f"What are you craving in {area}?")
    dishes = here["cuisines"].str.split(", ").explode().value_counts()
    craving = st.pills("Cuisine", dishes.head(8).index.tolist())
    budget = st.slider("Budget for two (₹)", 100, 6000, 800, 50)
    picks = here[here["cost"] <= budget]
    if craving:
        picks = picks[picks["cuisines"].str.contains(craving, regex=False)]

    if picks.empty:
        st.info("No match yet. Raise the budget or pick another cuisine.")
    else:
        if st.button("🎲 Surprise me", type="primary"):
            good = picks[picks["rate"] >= 4]
            one = (good if len(good) else picks).sample(1).iloc[0]
            st.balloons()
            st.success(f"Try {one['name']}: {one['rate']} ★, "
                       f"₹{one['cost']:,.0f} for two")
        top = picks.sort_values(["rate", "votes"], ascending=False).head(6)
        cols = st.columns(3)
        for i, r in enumerate(top.itertuples()):
            with cols[i % 3].container(border=True):
                st.markdown(f"{r.name}")
                st.markdown(f":orange[{r.rate} ★]  |  ₹{r.cost:,.0f} for two")
                st.caption(r.cuisines)

with explore:
    count = dishes.head(10).sort_values()
    fig = px.bar(x=count.values, y=count.index, orientation="h",
                 title="Popular cuisines",
                 labels={"x": "Restaurants", "y": ""},
                 color_discrete_sequence=[SAFFRON])
    st.plotly_chart(style(fig), width="stretch")
    fig = px.histogram(here, x="rate", nbins=20, title="Rating spread",
                       labels={"rate": "Rating"},
                       color_discrete_sequence=[CHILLI])
    st.plotly_chart(style(fig, 300), width="stretch")

    st.subheader("Compare areas")
    chosen = st.multiselect("Choose areas", areas, default=[area])
    if chosen:
        table = df[df["location"].isin(chosen)].groupby(
            "location", as_index=False).agg(
            restaurants=("name", "count"), rating=("rate", "mean"),
            cost=("cost", "mean"))
        fig = px.scatter(table, x="cost", y="rating", size="restaurants",
                         color="location", size_max=45,
                         title="Bigger bubble = more restaurants",
                         labels={"cost": "Cost for two (₹)",
                                 "rating": "Average rating"})
        st.plotly_chart(style(fig), width="stretch")

with predict:
    st.subheader(f"Test your restaurant idea in {area}")
    left, right = st.columns(2)
    kind = left.selectbox("Type", sorted(df["rest_type"].unique()))
    food = right.selectbox("Cuisines", sorted(df["cuisines"].unique()))
    online = "Yes" if left.toggle("Online ordering", True) else "No"
    booking = "Yes" if right.toggle("Table booking") else "No"
    cost = left.slider("Planned cost for two (₹)", 50, 6000, 500, 50)
    votes = right.slider("Expected votes", 0, 5000, 100, 10)

    if st.button("Predict my rating", type="primary"):
        row = pd.DataFrame([{
            "online_order": online, "book_table": booking,
            "location": area, "rest_type": kind, "cuisines": food,
            "votes": votes, "cost": cost}])
        score = float(model.predict(row)[0])
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=score,
            number={"suffix": " ★", "valueformat": ".1f"},
            gauge={"axis": {"range": [1, 5]}, "bar": {"color": MINT},
                   "threshold": {"value": here["rate"].mean(),
                                 "line": {"color": SAFFRON, "width": 5}}}))
        st.plotly_chart(style(fig, 280), width="stretch")
        st.caption("The yellow line is this area's average. "
                   "This is an estimate, not a guarantee.")


def area_stats(cuisine: str) -> str:
    """All areas with 20+ restaurants of a cuisine.
    cost is in rupees for TWO people."""
    data = df[df["cuisines"].str.contains(cuisine, case=False, regex=False)]
    table = data.groupby("location").agg(
        restaurants=("name", "count"), rating=("rate", "mean"),
        cost=("cost", "mean"))
    table = table[table["restaurants"] >= 20]
    return table.sort_values("rating", ascending=False).to_string()


with chat:
    st.subheader("Ask FoodScout")
    ideas = ["Best area for North Indian food?",
             "Where is Chinese food cheapest?",
             "Where should I open a cafe?"]
    idea = st.pills("Try one of these", ideas)
    with st.form("ask", clear_on_submit=True):
        typed = st.text_input("Or type your own question")
        send = st.form_submit_button("Ask")
    question = typed if send else None
    if idea and idea != st.session_state.get("last_idea"):
        question = question or idea
    st.session_state["last_idea"] = idea
    history = st.session_state.setdefault("history", [])

    if question and not key:
        st.warning("Paste your Gemini API key in the sidebar, "
                   "then ask again.")
    elif question:
        try:
            with st.spinner("Checking the data..."):
                client = genai.Client(api_key=key.strip())
                answer = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=question,
                    config=types.GenerateContentConfig(
                        tools=[area_stats],
                        system_instruction=(
                            "Use the tool for facts. Explain simply and "
                            "briefly. Data is Bangalore only. Do not claim "
                            "anything the data doesn't show.")))
            history.append(
                (question, (answer.text or "No answer. Try again.")
                 .replace("~", "about ")))
        except Exception:
            st.error("The AI could not answer. Check your API key, "
                     "or wait a minute and try again.")

    for asked, reply in reversed(history):
        with st.chat_message("user"):
            st.write(asked)
        with st.chat_message("assistant"):
            st.write(reply)