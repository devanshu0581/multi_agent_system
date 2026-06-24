from agents import create_reader_agent , create_search_agent , writer_chain , critic_chain

def run_research_pipeline(topic : str) -> dict:
    state = {}

    search_agent = create_search_agent()
    search_result = search_agent.invoke({
        'messages':[("user" , f"find recent , reliable and detailed information about : {topic}")]
    })
    state["search_result" ] = search_result['messages'][-1].content


    print(state["search_result"])

    reader_agent = create_reader_agent()
    reader_result = reader_agent.invoke({
        "messages" :[("user",
            f"Based on the following results about '{topic}' , "
            f"Pick the most relevent URL and Scrape it for deeper Content.\n\n"
            f"Search Results : \n {state['search_result'][:800]}")]
    })

    state['scraped_content'] = reader_result['messages'][-1].content

    print(state['scraped_content'])

    research_combined =(
        f"Search Result : {state['search_result']}"
        f"Detailed Scraped Result  : {state['scraped_content']}" 
    )


    state['report'] = writer_chain.invoke({
        "topic" : topic,
        "research" : research_combined
    })

    print(state['report'])


    state['feedback'] = critic_chain.invoke({
        "report" : state['report']
    })

    print(state['feedback'])

    return state


if __name__ == "__main__":
    topic = input("enter ur topic for research :")
    run_research_pipeline(topic)
