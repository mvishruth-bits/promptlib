"""Chat page for the metadata explorer.

    .venv/bin/streamlit run app.py
"""
from datetime import date

import streamlit as st

import pipeline

st.title("Marketing metadata explorer")
st.caption("Ask what columns exist, what they and their labels mean, who owns the data and when it was last updated.")

# Streamlit reruns this whole file after every message, so the chat is kept in session_state
if "chat" not in st.session_state:
    st.session_state.chat = []

# Show the chat so far
for message in st.session_state.chat:
    with st.chat_message(message["role"]):
        st.markdown(message["text"])
        if message.get("steps"):
            with st.expander("How this answer was made"):
                st.json(message["steps"], expanded=False)

question = st.chat_input("For example: Who owns the leads table?")
if question:
    st.session_state.chat.append({"role": "user", "text": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking... this can take a minute or two."):
            try:
                answer = pipeline.answer_question(question, date.today())
            except ValueError as error:  # Pydantic's errors are a kind of ValueError
                answer = f"Sorry, the model gave an answer in the wrong format. Please try again.\n\n`{error}`"
        # Each line is "prompt vX (model)", so you can see which model answered
        used = ", ".join(f"{s['prompt']} v{s['version']} ({s['model']})" for s in pipeline.steps)
        st.markdown(answer)
        st.caption(used)
    st.session_state.chat.append({"role": "assistant", "text": answer + f"\n\n*{used}*",
                                  "steps": list(pipeline.steps)})
