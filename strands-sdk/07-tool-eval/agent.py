from strands import tool
from strands import Agent
from strands.models.bedrock import BedrockModel
from dotenv import load_dotenv

load_dotenv()

bedrock_model = BedrockModel(
   model_id="global.amazon.nova-2-lite-v1:0",
   region_name="us-west-2",
   temperature=0.3,
)
tool_calls = []


@tool
def get_weather(city: str):

   tool_calls.append(
       {
           "tool": "get_weather",
           "city": city
       }
   )
   return f"Weather in {city} is Sunny"


@tool
def get_stock_price(symbol: str):

   tool_calls.append(
       {
           "tool": "get_stock_price",
           "symbol": symbol
       }
   )
   return f"Stock price of {symbol} is $100"


agent = Agent(
   tools=[get_weather, get_stock_price],
   model=bedrock_model
)

response = agent("What's the weather in Kolkata?")
print("Agent Response:", response)
print("Tool Calls:", tool_calls)


def evaluate_tool_call(
   expected_tool,
   expected_args,
   actual_tool_calls
):
   if not actual_tool_calls:
       return {
           "passed": False,
           "reason": "No tool was called"
       }

   actual_call = actual_tool_calls[0]
   actual_tool = actual_call.get("tool")

   if actual_tool != expected_tool:
       return {
           "passed": False,
           "reason": "Wrong tool selected",
           "expected_tool": expected_tool,
           "actual_tool": actual_tool
       }

   for key, value in expected_args.items():
       if actual_call.get(key) != value:
           return {
               "passed": False,
               "reason": f"Wrong argument: {key}",
               "expected": value,
               "actual": actual_call.get(key)
           }

   return {
       "passed": True,
       "reason": "Evaluation passed"
   }


result = evaluate_tool_call(
   expected_tool="get_weather",
   expected_args={"city": "Kolkata"},
   actual_tool_calls=tool_calls
)

print("\nEvaluation Result:")
print(result)


test_cases = [
   {
       "query": "What's the weather in Kolkata?",
       "expected_tool": "get_weather",
       "expected_args": {
           "city": "Kolkata"
       }
   },
   {
       "query": "What is the stock price of AAPL?",
       "expected_tool": "get_stock_price",
       "expected_args": {
           "symbol": "AAPL"
       }
   }
]

passed_count = 0
print("\n========== AGENT EVALUATION ==========\n")

for index, test_case in enumerate(test_cases, start=1):

   tool_calls.clear()
   print(f"Test #{index}")
   print("-" * 50)
   print("Query:", test_case["query"])

   response = agent(test_case["query"])

   result = evaluate_tool_call(
       expected_tool=test_case["expected_tool"],
       expected_args=test_case["expected_args"],
       actual_tool_calls=tool_calls
   )

   status = "PASS" if result["passed"] else "FAIL"

   if result["passed"]:
       passed_count += 1

   print("Response:", response)
   print("Tool Calls:", tool_calls)
   print("Result:", status)
   print("Details:", result)
   print()


total_tests = len(test_cases)

print("=" * 50)
print("FINAL REPORT")
print("=" * 50)
print(f"Passed : {passed_count}")
print(f"Failed : {total_tests - passed_count}")
print(f"Total  : {total_tests}")
print(f"Score  : {(passed_count / total_tests) * 100:.2f}%")

