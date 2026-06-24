import streamlit as st
from agents import create_search_agent, create_reader_agent, writer_chain, critic_chain

st.title("🔍 AI Research Assistant")

topic = st.text_input("Enter Topic")

if st.button("Start Research"):

    progress = st.progress(0)
    status = st.empty()

    state = {}

    try:
        # Search
        status.text("Searching...")
        search_agent = create_search_agent()

        search_result = search_agent.invoke({
            "messages": [
                ("user",
                 f"find recent, reliable and detailed information about: {topic}")
            ]
        })

        state["search_result"] = search_result["messages"][-1].content
        progress.progress(25)

        # Reader
        status.text("Reading source...")
        reader_agent = create_reader_agent()

        reader_result = reader_agent.invoke({
            "messages": [(
                "user",
                f"Based on the following results about '{topic}', "
                f"Pick the most relevant URL and Scrape it.\n\n"
                f"{state['search_result'][:800]}"
            )]
        })

        state["scraped_content"] = reader_result["messages"][-1].content
        progress.progress(50)

        # Writer
        status.text("Generating report...")

        research_combined = (
            f"Search Results:\n{state['search_result']}\n\n"
            f"Scraped Content:\n{state['scraped_content']}"
        )

        state["report"] = writer_chain.invoke({
            "topic": topic,
            "research": research_combined
        })

        progress.progress(75)

        # Critic
        status.text("Reviewing report...")

        state["feedback"] = critic_chain.invoke({
            "report": state["report"]
        })

        progress.progress(100)
        status.text("Completed ✅")

        tab1, tab2, tab3, tab4 = st.tabs([
            "Search",
            "Scraped",
            "Report",
            "Feedback"
        ])

        with tab1:
            st.write(state["search_result"])

        with tab2:
            st.write(state["scraped_content"])

        with tab3:
            st.markdown(state["report"])

        with tab4:
            st.markdown(state["feedback"])

    except Exception as e:
        st.error(str(e))