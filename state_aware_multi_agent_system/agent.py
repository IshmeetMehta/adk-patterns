import asyncio
import os
import warnings
import logging

from typing import Any

from google.adk.agents import Agent
from google.adk.agents.callback_context import CallbackContext
from google.adk.models.lite_llm import LiteLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.ERROR)

# --- Vertex AI Authentication ---

os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"
os.environ["GOOGLE_CLOUD_PROJECT"] = "my-project-4-386519"
os.environ["GOOGLE_CLOUD_LOCATION"] = "us-central1"

# --- Constants ---

AGENT_MODEL = "gemini-2.5-flash"
APP_NAME = "weather_agent_team"
USER_ID_STATEFUL = "user_state_demo"
SESSION_ID_STATEFUL = "session_state_demo_001"

INITIAL_STATE = {
    "user_preference_temperature_unit": "Celsius",
}

MOCK_WEATHER_DB = {
    "newyork": {"temp_c": 25, "condition": "sunny"},
    "london": {"temp_c": 15, "condition": "cloudy"},
    "tokyo": {"temp_c": 18, "condition": "light rain"},
}

# --- Tools ---

def say_hello() -> dict:
    """Provides a friendly greeting."""
    return {"greeting": "Hello! How can I help you today?"}


def say_goodbye() -> dict:
    """Provides a polite farewell."""
    return {"farewell": "Goodbye! Have a great day!"}


def set_temperature_unit(unit: str, tool_context: ToolContext) -> dict:
    """Sets the user's preferred temperature unit to Celsius or Fahrenheit.

    This tool exists so users can change their preference conversationally
    (e.g. "switch to Fahrenheit"). Without it, the only way to update
    session state is by directly mutating InMemorySessionService internals,
    which doesn't work in ADK web/CLI or with persistent session backends.
    """
    if unit not in ("Celsius", "Fahrenheit"):
        return {"status": "error", "message": "Unit must be 'Celsius' or 'Fahrenheit'."}
    tool_context.state["user_preference_temperature_unit"] = unit
    print(f"--- Tool: set_temperature_unit set to '{unit}' ---")
    return {"status": "success", "message": f"Temperature unit set to {unit}."}


def get_weather_stateful(city: str, tool_context: ToolContext) -> dict:
    """Retrieves weather, converts temp unit based on the session state."""
    print(f"--- Tool: get_weather_stateful called for {city} ---")

    preferred_unit = tool_context.state.get("user_preference_temperature_unit", "Celsius")
    print(f"--- Tool: Reading state 'user_preference_temperature_unit': {preferred_unit} ---")

    city_normalized = city.lower().replace(" ", "")

    if city_normalized not in MOCK_WEATHER_DB:
        print(f"--- Tool: City '{city}' not found. ---")
        return {"status": "error", "error_message": f"Sorry, I don't have weather information for '{city}'."}

    data = MOCK_WEATHER_DB[city_normalized]
    temp_c = data["temp_c"]
    condition = data["condition"]

    if preferred_unit == "Fahrenheit":
        temp_value = (temp_c * 9 / 5) + 32
        temp_unit = "F"
    else:
        temp_value = temp_c
        temp_unit = "C"

    report = f"The weather in {city.capitalize()} is {condition} with a temperature of {temp_value:.0f} {temp_unit}."
    tool_context.state["last_city_checked_stateful"] = city

    result = {"status": "success", "report": report}
    print(f"--- Tool: Generated report in {preferred_unit}. Result: {result} ---")
    print(f"--- Tool: Updated state 'last_city_checked_stateful': {city} ---")
    return result


# --- Callbacks ---


# The guardrail for LLM call
def block_keyword_guardrail(
    callback_context: CallbackContext, llm_request: LlmRequest
) -> LlmResponse | None:
    """Inspects the last user message for the keyword "BLOCK" (case-insensitive).

    If found, returns an LlmResponse that short-circuits the LLM call with a
    blocked message. Otherwise returns None to let the request proceed normally.
    """
    last_user_message = ""
    if llm_request.contents:
        for content in reversed(llm_request.contents):
            if content.role == "user" and content.parts:
                last_user_message = content.parts[0].text or ""
                break

    if "block" in last_user_message.lower():
        print(f"--- Guardrail: BLOCKED keyword detected in: '{last_user_message}' ---")
        callback_context.state["guardrail_block_keyword_triggered"] = True
        return LlmResponse(
            content=types.Content(
                role="model",
                parts=[types.Part(text="I'm sorry, your message was blocked by the guardrail.")],
            )
        )

    print(f"--- Guardrail: No blocked keywords found. Proceeding. ---")
    return None

# The guardrail for tool safety
def block_paris_tool_guardrail(
    tool: BaseTool, args: dict[str, Any], tool_context: ToolContext
) -> dict | None:
    """Blocks get_weather_stateful calls for Paris, allows everything else."""
    print(f"--- Callback: block_paris_tool_guardrail running for tool '{tool.name}' ---")
    print(f"--- Callback: Inspecting args: {args} ---")

    if tool.name == "get_weather_stateful":
        city = args.get("city", "")
        if city.lower() == "paris":
            print(f"--- Callback: Detected blocked city '{city}' ---")
            return {
                "status": "error",
                "error_message": f"Policy restriction: Weather checks for '{city.capitalize()}' are currently disabled by a tool guardrail.",
            }
        print(f"--- Callback: City '{city}' is allowed. ---")
    else:
        print(f"--- Callback: Tool '{tool.name}' is not the target tool. Allowing. ---")

    print(f"--- Callback: Allowing tool '{tool.name}' to proceed. ---")
    return None
    

# --- Agent builders ---

def create_greeting_agent() -> Agent:
    return Agent(
        model=AGENT_MODEL,
        name="greeting_agent",
        instruction=(
            "You are the Greeting Agent. Your ONLY task is to provide a friendly greeting "
            "using the 'say_hello' tool. Do nothing else."
        ),
        description="Handles simple greetings and hellos using 'say_hello' tool.",
        tools=[say_hello],
    )


def create_farewell_agent() -> Agent:
    return Agent(
        model=AGENT_MODEL,
        name="farewell_agent",
        instruction=(
            "You are the Farewell Agent. Your ONLY task is to provide a polite goodbye message "
            "using 'say_goodbye' tool. Do not perform any other actions."
        ),
        description="Handles simple farewells and goodbyes using the 'say_goodbye' tool.",
        tools=[say_goodbye],
    )


def create_root_agent() -> Agent:
    greeting = create_greeting_agent()
    farewell = create_farewell_agent()

    return Agent(
        name="weather_agent_v5_model_guardrail",
        model=AGENT_MODEL,
        description="Main agent: Handles weather, delegates greetings/farewells, includes input keyword guardrail.",
        instruction=(
            "You are the main Weather Agent. Your job is to provide weather using 'get_weather_stateful'. "
            "If the user asks to change temperature units, use 'set_temperature_unit'. "
            "Delegate simple greetings to 'greeting_agent' and farewells to 'farewell_agent'. "
            "Handle only weather requests, unit preferences, greetings, and farewells."
        ),
        tools=[get_weather_stateful, set_temperature_unit],
        sub_agents=[greeting, farewell],
        output_key="last_weather_report",
        before_model_callback=block_keyword_guardrail,
        before_tool_callback=block_paris_tool_guardrail,
    )


root_agent = create_root_agent()


# --- Helper ---

async def call_agent_async(query: str, runner: Runner, user_id: str, session_id: str):
    """Sends a query to the agent and prints the final response."""
    content = types.Content(role="user", parts=[types.Part(text=query)])
    final_response = ""
    async for event in runner.run_async(
        user_id=user_id, session_id=session_id, new_message=content
    ):
        if event.is_final_response():
            for part in event.content.parts:
                if part.text:
                    final_response += part.text
    print(f"Agent Response: {final_response}")


# --- Main: session setup & state flow test ---

async def main():
    session_service = InMemorySessionService()

    runner = Runner(
        agent=root_agent,
        app_name=APP_NAME,
        session_service=session_service,
    )

    await session_service.create_session(
        app_name=APP_NAME,
        user_id=USER_ID_STATEFUL,
        session_id=SESSION_ID_STATEFUL,
        state=INITIAL_STATE,
    )
    print(f"Session '{SESSION_ID_STATEFUL}' created for user '{USER_ID_STATEFUL}'.")

    retrieved_session = await session_service.get_session(
        app_name=APP_NAME,
        user_id=USER_ID_STATEFUL,
        session_id=SESSION_ID_STATEFUL,
    )
    print("\n--- Initial Session State ---")
    if retrieved_session:
        print(retrieved_session.state)
    else:
        print("Error: Could not retrieve session.")
        return

    # --- Test state flow ---

    print("\n--- Testing State: Temp Unit Conversion & output_key ---")

    # Turn 1: weather in Celsius (initial preference)
    print("--- Turn 1: Requesting weather in London (expect Celsius) ---")
    await call_agent_async(
        query="What's the weather in London?",
        runner=runner,
        user_id=USER_ID_STATEFUL,
        session_id=SESSION_ID_STATEFUL,
    )

    # Manually flip preference to Fahrenheit
    print("\n--- Manually Updating State: Setting unit to Fahrenheit ---")
    stored_session = session_service.sessions[APP_NAME][USER_ID_STATEFUL][SESSION_ID_STATEFUL]
    stored_session.state["user_preference_temperature_unit"] = "Fahrenheit"
    print(f"--- State updated: 'user_preference_temperature_unit' = {stored_session.state['user_preference_temperature_unit']} ---")

    # Turn 2: weather in Fahrenheit
    print("\n--- Turn 2: Requesting weather in New York (expect Fahrenheit) ---")
    await call_agent_async(
        query="Tell me the weather in New York.",
        runner=runner,
        user_id=USER_ID_STATEFUL,
        session_id=SESSION_ID_STATEFUL,
    )

    # Turn 3: delegation test
    print("\n--- Turn 3: Sending a greeting ---")
    await call_agent_async(
        query="Hi!",
        runner=runner,
        user_id=USER_ID_STATEFUL,
        session_id=SESSION_ID_STATEFUL,
    )

    # --- Test model input guardrail ---

    print("\n--- Testing Model Input Guardrail ---")

    # Turn 4: normal weather request (guardrail allows, should use Fahrenheit from state)
    print("--- Turn 4: Requesting weather in London (expect allowed, Fahrenheit) ---")
    await call_agent_async(
        query="What is the weather in London?",
        runner=runner,
        user_id=USER_ID_STATEFUL,
        session_id=SESSION_ID_STATEFUL,
    )

    # Turn 5: request containing blocked keyword (guardrail intercepts)
    print("\n--- Turn 5: Requesting with blocked keyword (expect blocked) ---")
    await call_agent_async(
        query="BLOCK the request for weather in Tokyo",
        runner=runner,
        user_id=USER_ID_STATEFUL,
        session_id=SESSION_ID_STATEFUL,
    )

    # Turn 6: normal greeting (guardrail allows, delegation happens)
    print("\n--- Turn 6: Sending a greeting (expect allowed) ---")
    await call_agent_async(
        query="Hello again",
        runner=runner,
        user_id=USER_ID_STATEFUL,
        session_id=SESSION_ID_STATEFUL,
    )

    # --- Test tool guardrail (Paris blocked) ---

    print("\n--- Testing Tool Guardrail (Paris Blocked) ---")

    # Turn 7: request Paris weather (tool guardrail blocks)
    print("--- Turn 7: Requesting weather in Paris (expect tool guardrail block) ---")
    await call_agent_async(
        query="What is the weather in Paris?",
        runner=runner,
        user_id=USER_ID_STATEFUL,
        session_id=SESSION_ID_STATEFUL,
    )

    # Turn 8: request Tokyo weather (tool guardrail allows)
    print("\n--- Turn 8: Requesting weather in Tokyo (expect allowed) ---")
    await call_agent_async(
        query="What is the weather in Tokyo?",
        runner=runner,
        user_id=USER_ID_STATEFUL,
        session_id=SESSION_ID_STATEFUL,
    )

    # Turn 9: farewell delegation test
    print("\n--- Turn 9: Sending a farewell ---")
    await call_agent_async(
        query="Goodbye!",
        runner=runner,
        user_id=USER_ID_STATEFUL,
        session_id=SESSION_ID_STATEFUL,
    )

    # --- Inspect final state ---

    print("\n--- Inspecting Final Session State ---")
    final_session = await session_service.get_session(
        app_name=APP_NAME,
        user_id=USER_ID_STATEFUL,
        session_id=SESSION_ID_STATEFUL,
    )
    if final_session:
        print(f"Temperature Unit: {final_session.state.get('user_preference_temperature_unit', 'Not Set')}")
        print(f"Last Weather Report (output_key): {final_session.state.get('last_weather_report', 'Not Set')}")
        print(f"Last City Checked (by tool): {final_session.state.get('last_city_checked_stateful', 'Not Set')}")
        print(f"Guardrail Triggered Flag: {final_session.state.get('guardrail_block_keyword_triggered', 'Not Set (or False)')}")
    else:
        print("Error: Could not retrieve final session state.")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nAgent stopped by user.")
    except Exception as e:
        print(f"\nAgent exited with error: {e}")
    finally:
        print("Session ended. Goodbye!")
