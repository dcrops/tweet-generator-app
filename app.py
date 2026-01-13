# app.py
import streamlit as st
from services import run_tweet_loop

st.set_page_config(page_title="Tweet Generator", layout="centered")
st.title("Tweet Generator (Generate → Reflect → Repeat)")

topic = st.text_input("Topic", value="FIFA World Cup 26")
iters = st.slider("Refinement loops", min_value=1, max_value=5, value=3)

if st.button("Generate"):
    with st.spinner("Generating..."):
        out = run_tweet_loop(topic, max_iterations=iters)

    st.subheader("Final tweet")
    st.write(out["final"])

    st.subheader("All iterations")
    for i, step in enumerate(out["steps"], 1):
        st.markdown(f"**Step {i}**")
        st.write(step)
        st.divider()
