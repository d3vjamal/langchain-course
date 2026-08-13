
from strands import Agent, tool
from strands.models.bedrock import BedrockModel
from dotenv import load_dotenv


load_dotenv()


bedrock_model = BedrockModel(
    model_id="global.amazon.nova-2-lite-v1:0",
    region_name="eu-west-2",
    temperature=0.3,
)

@tool
def word_count(text: str) -> int:
    """Count words in text.

    This docstring is used by the LLM to understand the tool's purpose.
    """
    return len(text.split())


agent = Agent(
    model=bedrock_model, 
    tools=[word_count]
    )
response = agent("How many words are in this sentence?")
