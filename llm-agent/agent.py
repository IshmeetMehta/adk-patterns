import json
import asyncio
import datetime
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
load_dotenv()

from google.adk.agents import LlmAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.planners import BuiltInPlanner, PlanReActPlanner
from google.adk.code_executors import BuiltInCodeExecutor
from google.genai import types
from google.genai.types import ThinkingConfig
from pydantic import BaseModel, Field

# --- Constants ---
APP_NAME = "llm_agent_features_app"
USER_ID = "test_user_456"
MODEL_NAME = "gemini-2.5-flash"

SESSION_ID_TOOL = "session_tool"
SESSION_ID_SCHEMA = "session_schema"
SESSION_ID_SIMPLE_SCHEMA = "session_simple_schema"
SESSION_ID_CONTEXT = "session_context"
SESSION_ID_PLANNER_BUILTIN = "session_planner_builtin"
SESSION_ID_PLANNER_REACT = "session_planner_react"
SESSION_ID_CODE_EXEC = "session_code_exec"

# ============================================================
# 1. SCHEMAS (input_schema / output_schema)
# ============================================================

class CountryInput(BaseModel):
    country: str = Field(description="The country to get information about.")


class CapitalOutput(BaseModel):
    capital: str = Field(description="The capital of the country.")


class CapitalInfoOutput(BaseModel):
    capital: str = Field(description="The capital city of the country.")
    population_estimate: str = Field(description="An estimated population of the capital city.")


# ============================================================
# 2. TOOLS
# ============================================================

def get_capital_city(country: str) -> str:
    """Retrieves the capital city of a given country."""
    print(f"\n-- Tool Call: get_capital_city(country='{country}') --")
    country_capitals = {
        "united states": "Washington, D.C.",
        "canada": "Ottawa",
        "france": "Paris",
        "japan": "Tokyo",
    }
    result = country_capitals.get(country.lower(), f"Sorry, I couldn't find the capital for {country}.")
    print(f"-- Tool Result: '{result}' --")
    return result


def get_weather(city: str) -> dict:
    """Retrieves the current weather report for a specified city."""
    print(f"\n-- Tool Call: get_weather(city='{city}') --")
    if city.lower() == "new york":
        return {"status": "success", "report": "The weather in New York is sunny with a temperature of 25°C (77°F)."}
    elif city.lower() == "paris":
        return {"status": "success", "report": "The weather in Paris is cloudy with a temperature of 18°C (64°F)."}
    else:
        return {"status": "error", "error_message": f"Weather information for '{city}' is not available."}


def get_current_time(city: str) -> dict:
    """Returns the current time in a specified city."""
    print(f"\n-- Tool Call: get_current_time(city='{city}') --")
    tz_map = {
        "new york": "America/New_York",
        "paris": "Europe/Paris",
        "tokyo": "Asia/Tokyo",
    }
    tz_identifier = tz_map.get(city.lower())
    if not tz_identifier:
        return {"status": "error", "error_message": f"Sorry, I don't have timezone information for {city}."}
    tz = ZoneInfo(tz_identifier)
    now = datetime.datetime.now(tz)
    return {"status": "success", "report": f"The current time in {city} is {now.strftime('%Y-%m-%d %H:%M:%S %Z%z')}"}


# ============================================================
# 3. AGENTS
# ============================================================

# --- Agent 1: Tool use + input_schema + output_key ---
capital_agent_with_tool = LlmAgent(
    model=MODEL_NAME,
    name="capital_agent_tool",
    description="Retrieves the capital city using a specific tool.",
    instruction="""You are a helpful agent that provides the capital city of a country using a tool.
The user will provide the country name in a JSON format like {"country": "country_name"}.
1. Extract the country name.
2. Use the `get_capital_city` tool to find the capital.
3. Respond clearly to the user, stating the capital city found by the tool.
""",
    tools=[get_capital_city],
    input_schema=CountryInput,
    output_key="capital_tool_result",
)

# --- Agent 2: Structured output (output_schema + output_key, no tools) ---
structured_info_agent = LlmAgent(
    model=MODEL_NAME,
    name="structured_info_agent",
    description="Provides capital and estimated population in a specific JSON format.",
    instruction=f"""You are an agent that provides country information.
The user will provide the country name in a JSON format like {{"country": "country_name"}}.
Respond ONLY with a JSON object matching this exact schema:
{json.dumps(CapitalInfoOutput.model_json_schema(), indent=2)}
Use your knowledge to determine the capital and estimate the population. Do not use any tools.
""",
    input_schema=CountryInput,
    output_schema=CapitalInfoOutput,
    output_key="structured_info_result",
)

# --- Agent 2b: Simple structured output (from docs example) ---
structured_capital_agent = LlmAgent(
    model=MODEL_NAME,
    name="structured_capital_agent",
    description="Provides just the capital city in a structured JSON format.",
    instruction="""You are a Capital Information Agent. Given a country, respond ONLY with a JSON object containing the capital. Format: {"capital": "capital_name"}""",
    output_schema=CapitalOutput,
    output_key="found_capital",
)

# --- Agent 3: Managing context (include_contents='none') ---
stateless_translate_agent = LlmAgent(
    model=MODEL_NAME,
    name="stateless_translate_agent",
    description="Translates text to French without any conversation history.",
    instruction="""You are a stateless translation agent.
Translate the user's input text into French. Respond with ONLY the French translation, nothing else.
You have no memory of prior messages — each request is independent.
""",
    include_contents="none",
)

# --- Agent 4: BuiltInPlanner (Gemini thinking) ---
planner_builtin_agent = LlmAgent(
    model=MODEL_NAME,
    name="planner_builtin_agent",
    description="Uses built-in thinking/planning to reason about weather and time.",
    instruction="You are an agent that returns time and weather information. Think step by step before answering.",
    planner=BuiltInPlanner(
        thinking_config=ThinkingConfig(
            include_thoughts=True,
            thinking_budget=1024,
        )
    ),
    tools=[get_weather, get_current_time],
)

# --- Agent 5: PlanReActPlanner ---
planner_react_agent = LlmAgent(
    model=MODEL_NAME,
    name="planner_react_agent",
    description="Uses Plan-ReAct planning to reason about weather and time.",
    instruction="You are an agent that returns time and weather information. Plan your actions before executing them.",
    planner=PlanReActPlanner(),
    tools=[get_weather, get_current_time],
)

# --- Agent 6: Code Execution ---
code_exec_agent = LlmAgent(
    model=MODEL_NAME,
    name="code_exec_agent",
    description="Executes Python code to perform calculations.",
    instruction="""You are a calculator agent.
When given a mathematical expression, write and execute Python code to calculate the result.
Return only the final numerical result as plain text, without markdown or code blocks.
""",
    code_executor=BuiltInCodeExecutor(),
)


# ============================================================
# 4. SESSION & RUNNERS
# ============================================================

session_service = InMemorySessionService()

runners = {
    "tool": Runner(agent=capital_agent_with_tool, app_name=APP_NAME, session_service=session_service),
    "schema": Runner(agent=structured_info_agent, app_name=APP_NAME, session_service=session_service),
    "simple_schema": Runner(agent=structured_capital_agent, app_name=APP_NAME, session_service=session_service),
    "context": Runner(agent=stateless_translate_agent, app_name=APP_NAME, session_service=session_service),
    "planner_builtin": Runner(agent=planner_builtin_agent, app_name=APP_NAME, session_service=session_service),
    "planner_react": Runner(agent=planner_react_agent, app_name=APP_NAME, session_service=session_service),
    "code_exec": Runner(agent=code_exec_agent, app_name=APP_NAME, session_service=session_service),
}


# ============================================================
# 5. HELPERS
# ============================================================

async def call_agent(runner_instance, agent_instance, session_id, query):
    """Sends a query and prints the response with session state if output_key is set."""
    print(f"\n>>> Calling Agent: '{agent_instance.name}' | Query: {query}")

    user_content = types.Content(role='user', parts=[types.Part(text=query)])
    final_response_content = "No final response received."

    async for event in runner_instance.run_async(user_id=USER_ID, session_id=session_id, new_message=user_content):
        if event.content and event.content.parts:
            for part in event.content.parts:
                if hasattr(part, 'executable_code') and part.executable_code:
                    print(f"  [Code Generated]:\n    {part.executable_code.code.strip()}")
                elif hasattr(part, 'code_execution_result') and part.code_execution_result:
                    print(f"  [Code Result]: {part.code_execution_result.outcome} -> {part.code_execution_result.output.strip()}")
                elif hasattr(part, 'thought') and part.thought:
                    print(f"  [Thinking]: {part.text[:150]}...")

        if event.is_final_response() and event.content and event.content.parts:
            final_response_content = event.content.parts[0].text

    print(f"<<< Response: {final_response_content}")

    if agent_instance.output_key:
        current_session = await session_service.get_session(
            app_name=APP_NAME, user_id=USER_ID, session_id=session_id
        )
        stored_output = current_session.state.get(agent_instance.output_key)
        print(f"--- Session State ['{agent_instance.output_key}']: ", end="")
        try:
            parsed_output = json.loads(stored_output)
            print(json.dumps(parsed_output, indent=2))
        except (json.JSONDecodeError, TypeError):
            print(stored_output)

    print("-" * 50)


# ============================================================
# 6. MAIN
# ============================================================

async def main():
    all_sessions = [
        SESSION_ID_TOOL, SESSION_ID_SCHEMA, SESSION_ID_SIMPLE_SCHEMA, SESSION_ID_CONTEXT,
        SESSION_ID_PLANNER_BUILTIN, SESSION_ID_PLANNER_REACT, SESSION_ID_CODE_EXEC,
    ]
    print("=" * 50)
    print("Creating Sessions")
    print("=" * 50)
    for sid in all_sessions:
        await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id=sid)

    # --- 1. Tool Agent with input_schema + output_key ---
    print("\n" + "=" * 50)
    print("DEMO 1: Tool Agent (input_schema + output_key)")
    print("=" * 50)
    await call_agent(runners["tool"], capital_agent_with_tool, SESSION_ID_TOOL, '{"country": "France"}')
    await call_agent(runners["tool"], capital_agent_with_tool, SESSION_ID_TOOL, '{"country": "Canada"}')

    # --- 2. Structured Output Agent (output_schema + output_key) ---
    print("\n" + "=" * 50)
    print("DEMO 2: Structured Output Agent (output_schema)")
    print("=" * 50)
    await call_agent(runners["schema"], structured_info_agent, SESSION_ID_SCHEMA, '{"country": "France"}')
    await call_agent(runners["schema"], structured_info_agent, SESSION_ID_SCHEMA, '{"country": "Japan"}')

    # --- 2b. Simple Structured Output (docs example: CapitalOutput + output_key) ---
    print("\n" + "=" * 50)
    print("DEMO 2b: Simple Structured Output (output_schema + output_key)")
    print("=" * 50)
    await call_agent(runners["simple_schema"], structured_capital_agent, SESSION_ID_SIMPLE_SCHEMA, "Germany")
    await call_agent(runners["simple_schema"], structured_capital_agent, SESSION_ID_SIMPLE_SCHEMA, "Brazil")

    # --- 3. Managing Context (include_contents='none') ---
    print("\n" + "=" * 50)
    print("DEMO 3: Stateless Agent (include_contents='none')")
    print("=" * 50)
    await call_agent(runners["context"], stateless_translate_agent, SESSION_ID_CONTEXT, "Hello, how are you?")
    await call_agent(runners["context"], stateless_translate_agent, SESSION_ID_CONTEXT, "The weather is beautiful today.")

    # --- 4. BuiltInPlanner (Gemini thinking) ---
    print("\n" + "=" * 50)
    print("DEMO 4: BuiltInPlanner (Gemini Thinking)")
    print("=" * 50)
    await call_agent(runners["planner_builtin"], planner_builtin_agent, SESSION_ID_PLANNER_BUILTIN,
                     "What is the weather and current time in New York?")

    # --- 5. PlanReActPlanner ---
    print("\n" + "=" * 50)
    print("DEMO 5: PlanReActPlanner")
    print("=" * 50)
    await call_agent(runners["planner_react"], planner_react_agent, SESSION_ID_PLANNER_REACT,
                     "What is the weather and current time in Paris?")

    # --- 6. Code Execution ---
    print("\n" + "=" * 50)
    print("DEMO 6: Code Execution")
    print("=" * 50)
    await call_agent(runners["code_exec"], code_exec_agent, SESSION_ID_CODE_EXEC,
                     "Calculate the value of (5 + 7) * 3")
    await call_agent(runners["code_exec"], code_exec_agent, SESSION_ID_CODE_EXEC,
                     "What is 10 factorial?")


if __name__ == "__main__":
    asyncio.run(main())
