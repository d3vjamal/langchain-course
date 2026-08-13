
from strands import Agent
from strands_tools import http_request
from dotenv import load_dotenv
from strands.models.bedrock import BedrockModel
import os

load_dotenv()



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

local_agent = Agent(
    system_prompt=system_prompt, 
    model=bedrock_model,
    tools=[http_request], 
)


local_agent("what is the weather in new york?")
