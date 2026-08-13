"""A minimal LangChain weather agent using Amazon Bedrock and Open-Meteo."""

import json
import os
import ssl
import sys
from urllib.parse import urlencode
from urllib.request import urlopen

import certifi
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_aws import ChatBedrockConverse


load_dotenv()

SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())


def get_json(url: str, params: dict[str, str | int]) -> dict:
    """Make a small JSON GET request using only the Python standard library."""
    request_url = f"{url}?{urlencode(params)}"
    with urlopen(request_url, timeout=10, context=SSL_CONTEXT) as response:  # noqa: S310
        return json.load(response)


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city. Use this for weather questions."""
    try:
        places = get_json(
            "https://geocoding-api.open-meteo.com/v1/search",
            {"name": city, "count": 1, "language": "en", "format": "json"},
        ).get("results", [])

        if not places:
            return f"I could not find a location matching {city!r}."

        place = places[0]
        weather = get_json(
            "https://api.open-meteo.com/v1/forecast",
            {
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "current": "temperature_2m,apparent_temperature,weather_code,wind_speed_10m",
                "timezone": "auto",
            },
        )["current"]

        return (
            f"Current weather in {place['name']}, {place.get('country', '')}: "
            f"temperature {weather['temperature_2m']}°C, "
            f"feels like {weather['apparent_temperature']}°C, "
            f"wind speed {weather['wind_speed_10m']} km/h, "
            f"WMO weather code {weather['weather_code']}."
        )
    except Exception as error:
        return f"Weather lookup failed: {error}"


model = ChatBedrockConverse(
    model=os.getenv("BEDROCK_MODEL_ID", "global.amazon.nova-2-lite-v1:0"),
    region_name=os.getenv("AWS_REGION", "eu-west-2"),
    temperature=0,
)

agent = create_agent(
    model=model,
    tools=[get_weather],
    system_prompt="You are a helpful weather assistant. Use the weather tool when needed.",
)


if __name__ == "__main__":
    question = " ".join(
        sys.argv[1:]) or "What is the weather in Kolkata, India?"
    result = agent.invoke(
        {"messages": [{"role": "user", "content": question}]})
    print(result["messages"][-1].content)
