"""Streamlit chat app. Run with: streamlit run app.py"""
import streamlit as st

from rag import ask, get_llm, load_store

st.set_page_config(page_title="HR Policy Assistant", page_icon="📘")
st.title("📘 HR Policy Assistant")
st.caption("Answers come only from GitLab's public Team Handbook (CC BY-SA 4.0), "
           "with sources. Always check the source for important decisions.")


@st.cache_resource
def setup():
    return load_store(), get_llm()


store, llm = setup()

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if question := st.chat_input("Ask about leave, time off, benefits, expenses, travel..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the handbook..."):
            answer, sources, docs = ask(question, store, llm)
        reply = f"{answer}\n\n**Sources:** {', '.join(sources)}"
        st.markdown(reply)
        with st.expander("Show the handbook text used"):
            for d in docs:
                st.markdown(f"**{d.metadata['source']}**")
                st.text(d.page_content)

    st.session_state.messages.append({"role": "assistant", "content": reply})
