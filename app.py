from typing import TypedDict
from langchain.agents.middleware import dynamic_prompt, ModelRequest
import os
import streamlit as st
import time

from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI


# 1. Page Configuration
st.set_page_config(page_title="My AI Assistant", page_icon="🤖")

# 2. Sidebar for "Tick Options" (Style Selection)
with st.sidebar:
    st.title("⚙️ Settings")
    st.write("Jawab kaisa chahiye? (Select Style)")

    # Dropdown for style (The "tick ka option")
    response_style = st.selectbox(
        "Response Style",
        (
            "Detailed (Vistaar mein)",
            "Bullet Points (Pointers mein)",
            "Easy Language (Aasaan bhasha)",
            "Professional (Official/Formal)",
            "Code Only"
        ),
        index=0
    )

    # Optional: Slider for length
    response_length = st.slider(
        "Response Length", min_value=50, max_value=1000, value=200, step=50)

    st.divider()
    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# 3. Initialize Chat History
if "messages" not in st.session_state:
    st.session_state.messages = []

# 4. Main Chat Interface
st.title("🤖 Generic AI Chat Interface")
st.caption("Ask me anything and select the style from the sidebar!")

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# ---------------------------------------------------
# All the langchain related code


GOOGLE_API_KEY = st.secrets["GOOGLE_API_KEY"]
model = ChatGoogleGenerativeAI(
    model="gemini-2.5-pro"
)


class Context(TypedDict):
    response_style: str
    response_length: int


@dynamic_prompt
def response_type_prompt(request: ModelRequest) -> str:
    """Generate system prompt based on response style."""
    return f"You are a helpful assistant.{request.runtime.context.get("response_style")}. Give your answer in {request.runtime.context.get("response_length")} words."


agent = create_agent(
    model=model,
    middleware=[response_type_prompt],
    context_schema=Context
)


def get_style_instruction(selection):
    """
    Maps the Dropdown selection to a specific System Prompt instruction.
    """
    prompts = {
        "Detailed (Vistaar mein)": "Provide a comprehensive and detailed explanation covering all aspects.",
        "Bullet Points (Pointers mein)": "Respond ONLY in bullet points. Be concise and structured.",
        "Easy Language (Aasaan bhasha)": "Explain like I am a 10-year-old. Use very simple words and analogies.",
        "Professional (Official/Formal)": "Use highly professional, corporate language. maintain a formal tone.",
        "Code Only": "Provide only the code snippets required. Do not add conversational filler."
    }
    return prompts.get(selection, "Answer normally.")
# 5. Function to get reponse


def get_response_from_backend(user_input, style, length):
    """
    THIS IS WHERE YOU ASK LLM FOR THE RESPONSE
    Currently, it simulates a response based on the selected style.
    """

    response_style = get_style_instruction(style)

    return agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": user_input
                }
            ]
        },
        context={
            "response_style": response_style,
            "response_length": length
        }
    )["messages"][-1].content


# 6. User Input Handling
if prompt := st.chat_input("Type your message here..."):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Display user message in chat message container
    with st.chat_message("user"):
        st.markdown(prompt)

    # Display assistant response in chat message container
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""

        # Call the backend function
        with st.spinner('Thinking...'):
            response_text = get_response_from_backend(
                prompt, response_style, response_length)

        # Simulate typing effect
        for chunk in response_text.split():
            full_response += chunk + " "
            time.sleep(0.05)
            message_placeholder.markdown(full_response + "▌")

        message_placeholder.markdown(full_response)

    # Add assistant response to chat history
    st.session_state.messages.append(
        {"role": "assistant", "content": full_response})
