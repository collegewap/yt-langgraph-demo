from typing import Annotated

from langchain_tavily import TavilySearch
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import interrupt, Command
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages


class State(TypedDict):
    messages: Annotated[list, add_messages]


graph_builder = StateGraph(State)


from dotenv import load_dotenv
load_dotenv()


from langchain.chat_models import init_chat_model

llm = init_chat_model("openai:gpt-4o-mini")

from langchain_core.tools import tool

@tool
def send_newsletter(state: State) -> str:
    """Send newsletter"""
    human_response = interrupt(f"Send newsletter?")
    if human_response == "Y":
        # implement newsletter sending logic
        return "Newsletter sent successfully"
    else:
        return "Newsletter not sent"

search_tool = TavilySearch(max_results=5)

tools = [search_tool,send_newsletter]

llm_with_tools = llm.bind_tools(tools)

def chatbot(state: State):
    return {"messages": [llm_with_tools.invoke(state["messages"])]}


graph_builder.add_node("chatbot", chatbot)
graph_builder.add_node("tools", ToolNode(tools))


graph_builder.add_edge(START, "chatbot")
graph_builder.add_conditional_edges("chatbot", tools_condition)
graph_builder.add_edge("tools", "chatbot")
graph_builder.add_edge("chatbot", END)


memory = InMemorySaver()
graph = graph_builder.compile(checkpointer=memory)

config = {"configurable": {"thread_id": "1"}}

response = graph.invoke(
    {"messages":[{"role": "user", 
    "content": "Search for top tech news and prepare a summary"}]},config)

print(response["messages"][-1].content)


state = graph.invoke({"messages":[{"role":"user","content":"Send email newsletter."}]}, config=config)
print(state.get("__interrupt__"))

decision = input("Send (Y/N): ")

state = graph.invoke(Command(resume=decision), config=config)

print(state["messages"][-1].content)
