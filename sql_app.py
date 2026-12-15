    """)
    st.divider()
    st.header("Example Questions")
    examples = [
        "How many users have not placed any orders?",
        "What is the total revenue from completed orders?",
        "Which user has spent the most?",
        "Show all pending orders with user names.",
        "What is the average order amount?",
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True):
            st.session_state["question"] = ex

col1, col2 = st.columns([3, 1])
with col1:
    question = st.text_input(
        "Ask a question about your database",
        value=st.session_state.get("question", ""),
        placeholder="e.g. How many users did not make any purchase?",
    )
with col2:
    st.write("")
    run_btn = st.button("Run Query", use_container_width=True, type="primary")

BADGE = {
    "Agent": ("badge-agent", "AGENT"),
    "tools": ("badge-tools", "TOOLS"),
}

if run_btn:
    if not api_key:
        st.error("Please enter your OpenAI API key in the sidebar.")
        st.stop()
    if not question.strip():
        st.error("Please enter a question.")
        st.stop()

    st.divider()
    try:
        con = init_db()
        set_connection(con)
        agent = build_agent(api_key)
        with st.spinner("Agent is thinking..."):
            steps, final_answer = run_query(agent, question)
    except Exception as e:
        # LangChain may wrap OpenAI errors in subclasses, so check the whole class family
        error_names = [c.__name__ for c in type(e).__mro__]
        if "AuthenticationError" in error_names:
            st.error("Your OpenAI API key was not accepted. Please check it and try again.")
        elif "RateLimitError" in error_names:
            st.error("OpenAI says this key is out of credit or sending too many requests. Please check your OpenAI account.")
        elif "GraphRecursionError" in error_names:
            st.error("The agent took too many steps. Please try a simpler question.")
        elif "APIConnectionError" in error_names or "APITimeoutError" in error_names:
            st.error("Could not reach OpenAI. Please check your internet connection and try again.")
        else:
            st.error(f"Something went wrong: {e}")
        st.stop()

    st.subheader("Final Answer")
    st.success(final_answer)

    with st.expander("Show agent steps"):
        for node, messages in steps:
            cls, label = BADGE.get(node, ("badge-agent", node.upper()))
            st.markdown(f'<span class="node-badge {cls}">{label}</span>', unsafe_allow_html=True)
            for msg in messages:
                content = msg.content if hasattr(msg, "content") else str(msg)
                if content:
                    st.code(content, language="")
