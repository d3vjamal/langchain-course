from strands import Agent
from strands_tools import file_read, file_write
from dotenv import load_dotenv
from strands.models.bedrock import BedrockModel
import os

load_dotenv()


bedrock_model = BedrockModel(
    model_id="global.amazon.nova-2-lite-v1:0",
    region_name="eu-west-2",
    temperature=0.3,
)


system_prompt = "You are a an agent which can read and write files to current directory"

# Create the agent with tools
local_agent = Agent(
    system_prompt=system_prompt,  # Define a system Prompt
    model=bedrock_model,
    tools=[file_read, file_write],  # Add your custom tools here
)


local_agent("can you create a weather.md file, with the content about current temperature in kolkata India right now?, Create an empty file with a note explaining why I can't provide real-time weather data")
