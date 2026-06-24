from langchain.agents import create_agent
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from tools import web_search ,scrape_url
import os
from dotenv import load_dotenv
load_dotenv()
llm = ChatMistralAI(model = "mistral-small-2506")

def create_search_agent():
    return create_agent(
        model = llm,
        tools=[web_search]
    )

def create_reader_agent():
    return create_agent(
        model = llm,
        tools=[scrape_url]
    )


writer_prompt = ChatPromptTemplate([
    ("system" , "you are an expert research writer . write clear, structured and insightful report."),
    ("human" , """write a detailed research report on topics below .
    topic : {topic}
    Research Gathered :
    {research}
    
     
    Structure the report as:
    -Introduction
    -Key Findings(minimum 3 well-explained points)
    -Conclusion
    -Sources(list all the urls of the sources)
     
    Be detailed and factual and professional.""")
])

writer_chain = writer_prompt | llm | StrOutputParser()


#critic_chain

critic_prompt = ChatPromptTemplate([
    ("system" , "you are sharp and constructive research critic. Be honest and spcific"),
    ("human" , """review the research report below and evalute it strictly.
    Report : {report}
    respond in the exact format:
    
    Score : X/10
     
    Strengths:
    - ...
    - ...
     
    Areas to improve:
    - ...
    - ...
     
    One line Vredict:
    ...
"""),
])


critic_chain = critic_prompt | llm | StrOutputParser()