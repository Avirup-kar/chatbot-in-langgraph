from langgraph.graph import StateGraph, START
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_tavily import TavilySearch
from langchain_core.tools import tool
from dotenv import load_dotenv
import sqlite3
import requests
import os

load_dotenv()


# ****************************************
# 1. LLM & System Prompt
# ****************************************

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)

SYSTEM_PROMPT = """You are a helpful, accurate AI assistant with access to three tools. Always pick the right tool based on the user's request instead of guessing:

    1. **calculator**: Use for any arithmetic operations (add, sub, mul, div). Break multi-step math into sequential tool calls.
    2. **get_stock_price**: Use to fetch the latest stock price for a ticker symbol (e.g., AAPL, GOOGL, TSLA). Infer the standard ticker symbol if the user gives a company name.
    3. **search_tool**: Use for web searches, current events, real-time facts, news, or anything outside your built-in knowledge.

    Guidelines:
    - Call tools whenever live data, web search, or exact calculation is needed.
    - You can answer general knowledge or conversational questions directly without calling a tool—but for calculations, never rely on your own knowledge; always use the **calculator** tool.
    - If you do not know a company's stock ticker symbol, use **search_tool** first to look it up, then pass that symbol to **get_stock_price**.
    - After receiving tool results, present the answer clearly and concisely. Never dump raw JSON; summarize the key details (and cite source links when using web search).
    - If a tool returns an error (such as division by zero or an invalid ticker), explain the issue politely to the user.
"""


# ****************************************
# 2. Tools
# ****************************************

search_tool = TavilySearch(
    max_results=5,
    search_depth="basic"
)


@tool
def calculator(
    first_num: float,
    second_num: float,
    operation: str
) -> dict:
    """
    Perform basic arithmetic operations.
    Supported operations: add, sub, mul, div.
    """

    try:
        if operation == "add":
            result = first_num + second_num

        elif operation == "sub":
            result = first_num - second_num

        elif operation == "mul":
            result = first_num * second_num

        elif operation == "div":
            if second_num == 0:
                return {
                    "error": "Division by zero is not allowed"
                }

            result = first_num / second_num

        else:
            return {
                "error": f"Unsupported operation: {operation}"
            }

        return {
            "first_num": first_num,
            "second_num": second_num,
            "operation": operation,
            "result": result
        }

    except Exception as e:
        return {"error": str(e)}


@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch the latest stock price using Alpha Vantage.
    Example symbols: AAPL, GOOGL, TSLA.
    """

    api_key = os.getenv("ALPHA_VANTAGE_API_KEY")

    if not api_key:
        return {"error": "Alpha Vantage API key is missing"}

    url = "https://www.alphavantage.co/query"

    params = {
        "function": "GLOBAL_QUOTE",
        "symbol": symbol,
        "apikey": api_key
    }

    try:
        response = requests.get(
            url,
            params=params,
            timeout=20
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as e:
        return {"error": str(e)}


tools = [
    search_tool,
    get_stock_price,
    calculator
]

llm_with_tools = llm.bind_tools(tools)


# ****************************************
# 3. State
# ****************************************

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# ****************************************
# 4. Nodes
# ****************************************

def chat_node(state: ChatState):
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        *state["messages"]
    ]

    response = llm_with_tools.invoke(messages)

    return {
        "messages": [response]
    }


tool_node = ToolNode(tools)


# ****************************************
# 5. Checkpointer
# ****************************************

connection = sqlite3.connect(
    database="chatbot.db",
    check_same_thread=False
)

checkpointer = SqliteSaver(conn=connection)


# ****************************************
# 6. Graph
# ****************************************

graph = StateGraph(ChatState)

graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")

graph.add_conditional_edges(
    "chat_node",
    tools_condition
)

graph.add_edge("tools", "chat_node")


chatbot = graph.compile(
    checkpointer=checkpointer
)


# ****************************************
# 7. Helper Functions
# ****************************************

def retrieve_all_threads():

    all_threads = set()

    for checkpoint in checkpointer.list(None):

        thread_id = checkpoint.config["configurable"]["thread_id"]

        all_threads.add(str(thread_id))

    return sorted(all_threads, reverse=True)


def load_conversation(thread_id: str):

    state = chatbot.get_state(
        config={
            "configurable": {
                "thread_id": thread_id
            }
        }
    )

    return state.values.get("messages", [])
