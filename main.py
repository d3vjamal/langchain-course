from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_aws import ChatBedrock

load_dotenv()


@tool
def search_weather(query: str) -> str:
    """Tools for searching weather information over internet.

    Args:
        query (str): The weather query string.

    Returns:
        str: Search result of the weather information for the given query.
    """
    # Placeholder implementation - replace with actual weather API call
    return f"Weather information for 40.7128° N, 74.0060° W (New York City): {query}"


llm = ChatBedrock(
    model_id="us.anthropic.claude-haiku-4-5-20251001-v1:0",  # cross-region inference profile
    region_name="us-east-1",
)

tools = [search_weather]

agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt="You are a helpful assistant.",
)


def main():
    print("Hello from langchain-course!")
    inputs = {"messages": [
        {"role": "user", "content": "What is the weather like in New York City?"}]}
    response = agent.invoke(inputs)
    # The last message in the list is the final answer
    print("\nFinal answer:", response["messages"][-1].content)


if __name__ == "__main__":
    main()
