import logging
from strands import Agent, tool
from strands.models import BedrockModel
from dotenv import load_dotenv


load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


bedrock_model = BedrockModel(
    model_id="global.amazon.nova-2-lite-v1:0",
    region_name="eu-west-2",
    temperature=0.3,
)


def create_agent(name: str, system_prompt: str) -> Agent:
    logger.debug("Creating agent: %s", name)

    return Agent(
        system_prompt=system_prompt,
        model=bedrock_model,
        callback_handler=None,
    )


# -----------------------------
# 4. Specialized agents
# -----------------------------
study_agent = create_agent(
    name="study_agent",
    system_prompt="You are a study assistant. Help users create simple learning plans and explain topics clearly.",
)

expense_agent = create_agent(
    name="expense_agent",
    system_prompt="You are an expense assistant. Help users track spending, plan budgets, and reduce unnecessary costs.",
)


@tool
def study_assistant(query: str) -> str:
    logger.info("=" * 60)
    logger.info("ROUTER DECISION -> STUDY AGENT")
    logger.info("Query: %s", query)
    logger.info("=" * 60)

    try:
        logger.debug("Sending query to study_agent")
        response = study_agent(query)
        logger.debug("Study response: %s", response)
        return str(response)

    except Exception as error:
        logger.exception("Error inside study_assistant")
        return f"Study assistant error: {str(error)}"


@tool
def expense_assistant(query: str) -> str:
    logger.info("=" * 60)
    logger.info("ROUTER DECISION -> EXPENSE AGENT")
    logger.info("Query: %s", query)
    logger.info("=" * 60)

    try:
        logger.debug("Calling expense_agent with query: %s", query)
        response = expense_agent(query)
        logger.debug("Expense response: %s", response)
        return str(response)

    except Exception as error:
        logger.exception("Error inside expense_assistant")
        return f"Expense assistant error: {str(error)}"


# -----------------------------
# 6. Orchestrator agent
# -----------------------------
orchestrator_prompt = """
You are a router assistant.

Your job is to choose the correct tool:

- If the user asks about study, learning, courses, exams, or practice:
  use study_assistant.

- If the user asks about money, budget, expenses, savings, or monthly cost:
  use expense_assistant.

If the query is unclear, ask one short clarification question.
"""

logger.info("Creating orchestrator agent")

orchestrator_agent = Agent(
    system_prompt=orchestrator_prompt,
    model=bedrock_model,
    callback_handler=None,
    tools=[
        study_assistant,
        expense_assistant,
    ],
)


# -----------------------------
# 7. Easy terminal testing
# -----------------------------
if __name__ == "__main__":
    print("Multi-agent demo started.")
    print("Type 'exit' to stop.\n")

    while True:
        user_query = input("You: ")

        if user_query.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        logger.info("User query received: %s", user_query)

        response = orchestrator_agent(user_query)

        print("\nAssistant:")
        print(response)
        print("-" * 50)
