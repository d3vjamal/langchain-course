# Using MCPs (Model Context Protocols)
# STDIO Clients First

from strands import Agent, tool
from strands.models.bedrock import BedrockModel

# New Imports
from strands.tools.mcp import MCPClient
from mcp import stdio_client, StdioServerParameters
from dotenv import load_dotenv

load_dotenv()

bedrock_model = BedrockModel(
    model_id="global.amazon.nova-2-lite-v1:0",
    region_name="eu-west-2",
    temperature=0.3,
)

# Connect to an MCP server using stdio transport
# Note: uvx command syntax differs by platform

# For macOS/Linux:
stdio_mcp_client = MCPClient(lambda: stdio_client(
    StdioServerParameters(
        command="uvx",
        args=["awslabs.aws-documentation-mcp-server@latest"]
    )
))

# For Windows:
# stdio_mcp_client = MCPClient(lambda: stdio_client(
#     StdioServerParameters(
#         command="uvx",
#         args=[
#             "--from",
#             "awslabs.aws-documentation-mcp-server@latest",
#             "awslabs.aws-documentation-mcp-server.exe"
#         ]
#     )
# ))

# Create an agent with MCP tools
with stdio_mcp_client:
    # Get the tools from the MCP server
    tools = stdio_mcp_client.list_tools_sync()

    # Create an agent with these tools
    agent = Agent(
        system_prompt="You are an AWS Documentation expert. Use the tools are are available to provide factual information",
        model=bedrock_model,
        tools=tools
    )
    agent("What is EC2?")
