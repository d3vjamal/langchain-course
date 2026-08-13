

from strands import Agent
from strands_tools import file_read, file_write, http_request
import logging
from strands.models.bedrock import BedrockModel
import os
from dotenv import load_dotenv


load_dotenv()


# Configure the root strands logger
# Set to DEBUG to see all logs, adjust as needed
logging.getLogger("strands").setLevel(logging.DEBUG)

# Add a handler to see the logs
logging.basicConfig(
    format="%(levelname)s | %(name)s | %(message)s",
    handlers=[logging.StreamHandler()]
)

bedrock_model = BedrockModel(
    model_id="global.amazon.nova-2-lite-v1:0",
    region_name="eu-west-2",
    temperature=0.3,
)

system_prompt = """
Weather Information
    - You can also make HTTP requests to the National Weather Service API.
    - Process and display weather forecast data for locations in the United States.
"""

# - When retrieving weather information, first get coordinates using https://api.weather.gov/points/{latitude},{longitude},  or
#         https://api.weather.gov/points/{zipcode}, then use the returned forecast URL. You can make additional http requests as well.

# Create the agent with tools
local_agent = Agent(
    system_prompt=system_prompt,  # Define a system Prompt
    model=bedrock_model,
    tools=[http_request],  # Add your custom tools here
)


local_agent("what is the weather in new york?")
