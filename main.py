from typing import List

from pydantic import BaseModel, Field

import os

from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from tavily import TavilyClient, tavily

tavily = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])

class Source(BaseModel):
    """ Schema for a source used by agents. """

    url: str = Field(description="The URL of the source.")

class AgentResponse(BaseModel):
    """ Schema for the agent response with answer and sources. """

    answer: str = Field(description="The answer to the question.")
    sources: List[Source] = Field(default_factory=list, description="The sources used to generate the answer.")
  

@tool
def search(query: str) -> str:
    """
    Tool that searches the web for a query and returns the results.
    
    Args:
        query (str): The search query.
    Returns: The search results as a string.
    """
    print(f"Searching for {query}")
    return tavily.search(query=query)

llm = ChatOpenAI(
        model="openai/gpt-oss-20b:free",
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ["OPENROUTER_API_KEY"],
    )
tools = [search]
agent = create_agent(model=llm, tools=tools,response_format=AgentResponse)

def main():
    print("Hello from langchain-course!")
    result=agent.invoke({"messages":HumanMessage(content="search for 3 job postings for an ai engineer using langchain in the bay area on linkedin and list their details?")})
    print(result)


if __name__ == "__main__":
    main()
