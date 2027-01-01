
import streamlit as st
from langgraph_tool_backend import (
    chatbot,
    retrieve_all_threads,
    load_conversation
)

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    ToolMessage
)

import uuid


# ****************************************
# 1. Utility Functions
# ****************************************

def generate_thread_id():
    return str(uuid.uuid4())


def add_thread(thread_id):

    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


def reset_chat():

    thread_id = generate_thread_id()

    st.session_state["thread_id"] = thread_id

    add_thread(thread_id)

    st.session_state["message_history"] = []

    st.rerun()


def get_thread_title(thread_id):

    messages = load_conversation(thread_id)

    title = "New Conversation"

    for message in messages:

        if isinstance(message, HumanMessage):
            title = message.content
            break

    if len(title) > 30:
        title = title[:30] + "..."

    return title


# ****************************************
# 2. Session Setup
# ****************************************

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = retrieve_all_threads()

add_thread(st.session_state["thread_id"])


# ****************************************
# 3. Sidebar UI
# ****************************************

st.sidebar.title("LangGraph Chatbot")

if st.sidebar.button("➕ New Chat", use_container_width=True):
    reset_chat()

st.sidebar.header("My Conversations")


# Conversation button styling
st.markdown(
    """
    <style>

    div[class*="st-key-thread_"] {
        width: 100% !important;
    }

    div[class*="st-key-thread_"] button {
        width: 100% !important;
        min-width: 100% !important;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# Display conversations
for thread_id in st.session_state["chat_threads"][::-1]:

    title = get_thread_title(thread_id)

    if st.sidebar.button(
        title,
        key=f"thread_{thread_id}",
        use_container_width=True
    ):

        st.session_state["thread_id"] = thread_id

        st.session_state["message_history"] = load_conversation(
            thread_id
        )

        st.rerun()


# ****************************************
# 4. Load Current Conversation
# ****************************************

st.session_state["message_history"] = load_conversation(
    st.session_state["thread_id"]
)


# ****************************************
# 5. Render Conversation History
# ****************************************

messages = st.session_state["message_history"]


# Collect completed tool call IDs
completed_tool_ids = {
    message.tool_call_id
    for message in messages
    if isinstance(message, ToolMessage)
}


for message in messages:

    # -------------------------
    # User Message
    # -------------------------

    if isinstance(message, HumanMessage):

        with st.chat_message("user"):
            st.markdown(message.content)


    # -------------------------
    # Assistant Message
    # -------------------------

    elif isinstance(message, AIMessage):

        # Reconstruct previous tool calls
        if message.tool_calls:

            for tool_call in message.tool_calls:

                tool_name = tool_call["name"]
                tool_id = tool_call["id"]

                is_completed = tool_id in completed_tool_ids

                with st.chat_message("assistant"):

                    with st.status(
                        f"🔧 Using `{tool_name}`"
                        if not is_completed
                        else "✅ Tool finished",

                        state="complete" if is_completed else "running",

                        expanded=False
                    ):

                        if is_completed:
                            st.write("Tool execution completed.")


        # Display assistant response only
        if message.content:

            with st.chat_message("assistant"):
                st.markdown(message.content)


    # -------------------------
    # Tool Message
    # -------------------------

    elif isinstance(message, ToolMessage):

        # Don't display raw tool output / JSON.
        pass


# ****************************************
# 6. Chat Input
# ****************************************

user_input = st.chat_input("Type here")


if user_input:

    # Display user message
    with st.chat_message("user"):
        st.markdown(user_input)


    # LangGraph configuration
    CONFIG = {
        "configurable": {
            "thread_id": st.session_state["thread_id"]
        },
        "metadata": {
            "thread_id": st.session_state["thread_id"]
        }
    }


    # ****************************************
    # 7. Assistant Streaming + Tool Status
    # ****************************************

    with st.chat_message("assistant"):

        status_holder = {
            "box": None,
            "tool_name": None
        }


        def ai_only_stream():

            for message_chunk, metadata in chatbot.stream(

                {
                    "messages": [
                        HumanMessage(content=user_input)
                    ]
                },

                config=CONFIG,

                stream_mode="messages"
            ):

                # -------------------------
                # Detect AI tool-call chunks
                # -------------------------

                tool_chunks = getattr(
                    message_chunk,
                    "tool_call_chunks",
                    []
                )

                for tool_chunk in tool_chunks:

                    tool_name = tool_chunk.get("name")

                    if tool_name:

                        status_holder["tool_name"] = tool_name

                        if status_holder["box"] is None:

                            status_holder["box"] = st.status(
                                f"🔧 Using `{tool_name}` ...",
                                expanded=True
                            )

                        else:

                            status_holder["box"].update(
                                label=f"🔧 Using `{tool_name}` ...",
                                state="running",
                                expanded=True
                            )


                # -------------------------
                # Detect tool result chunks
                # -------------------------

                if getattr(message_chunk, "type", None) == "tool":

                    tool_name = getattr(
                        message_chunk,
                        "name",
                        "tool"
                    )

                    if status_holder["box"] is None:

                        status_holder["box"] = st.status(
                            f"🔧 Using `{tool_name}` ...",
                            expanded=True
                        )


                # -------------------------
                # Stream assistant text only
                # -------------------------

                if getattr(message_chunk, "type", None) == "AI":

                    content = message_chunk.content

                    if isinstance(content, str) and content:
                        yield content


        # Start streaming
        ai_message = st.write_stream(ai_only_stream())


        # -------------------------
        # Finalize tool status
        # -------------------------

        if status_holder["box"] is not None:

            status_holder["box"].update(
                label="✅ Tool finished",
                state="complete",
                expanded=False
            )


    # ****************************************
    # 8. Reload Conversation From Checkpoint
    # ****************************************

    st.session_state["message_history"] = load_conversation(
        st.session_state["thread_id"]
    )
