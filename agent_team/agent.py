#Update our main weather agent (weather_agent_v2) to act as the root agent.
#Configure the root agent with its sub-agents, enabling automatic delegation -->
import os
from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm
from google.adk.sessions import InMemorySessionService
from google.adk.runners import Runner
from google.genai import types

from typing import Optional

import warnings
# Ignore all warnings
warnings.filterwarnings("ignore")
import logging
logging.basicConfig(level=logging.ERROR)
print("libraries imported.")

MODEL = "gemini-2.5-flash"
print("\n Environment configured.")

# Import API Keys or set Vertex Authentication 
os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"
os.environ["GOOGLE_CLOUD_PROJECT"] = "my-project-4-386519"
os.environ["GOOGLE_CLOUD_LOCATION"] = "us-central1"


#Ensure 'get_weather' from Step1 is available

def get_weather(city: str)-> dict:
    """Retrieves the current weather report for a specified city
    Args:
    city(str): The name of the city(e.g., "New York", "London", "Tokyo").
    Returns:
        dict: A dictionary containing the weather information.
        Includes a 'status' key ('success' or 'error').
        If 'success', includes a 'report' key with weather details.
        If 'error', includes an 'error_message' key.
    """

    print(f"---Tool: get_weather called for city: {city} ---")
    city_normalized = city.lower().replace(" ","")

    
    # Mock weather data
    mock_weather_db = {
    "newyork": {"status": "success", "report": "The weather in the New York is sunny with temperature of 25 C."},
    "london": {"status": "success", "report": "Its Cloudy in London with a temperature of 15 C."},
    "tokyo": {"status": "success", "report": "Tokyo is experiencing light rain and a temperature of 18 C."},
    }

    if city_normalized in mock_weather_db:
        return mock_weather_db[city_normalized]
    else:
        return{"status": "error", "error_message": f"Sorry, I dont have weather information for the city"}


print(get_weather("New York"))


def say_hello(name: Optional[str] = None) ->str:
    """ Provides a simple greeting. If a name is provided, it will be used.
    Args:
        name(str, optional): The name of the person to greet. Defaults to a generic greeting if not provided.
    
        Returns:
        str: A friendly greeting message.
    """

    if name:
        greeting = f"Hello, {name}"
        print(f"---Tool: say_hello called with name: {name} ---")
    else:
        greeting = "Hello there!"
        print(f"---Tool: say_hello called wihout a specific name(name_arg_value: {name}) ---")
    return greeting

def say_goodbye() -> str:
    """Provides a simple fareweall message to conclude the conversation."""
    print(f"---- Tool: say_goodbye called ---")
    return "Goodbye! Have a great day."

print("greeting and Farewell tolls defined.")

# Optional self test
print(say_hello("Alice"))
print(say_hello())
print(say_hello(name=None))


# Define weather agent
AGENT_MODEL = MODEL


# --- Greeting Agent ---
greeting_agent = Agent(
    model = AGENT_MODEL,
    name = "greeting_agent",
    instruction="You are a Greeting Agent. Your ONLY task is to provide friendly greeting to the user."
                "Use the 'say_hello' tool to generate the greeting."
                "If the user provides their name, make sure to pass it to the tool."
                "Donot engage in any other conversations or tasks.",
    description="Handles simple greetings and hellos using the 'say hello' tool.",
    tools=[say_hello],
)
print(f"Agent '{greeting_agent.name}' created using model '{greeting_agent.model}'.")


# --- Farewell Agent ---
farewell_agent = Agent(
    model = AGENT_MODEL,
    name="farewell_agent",
    instruction="You are a Farewell Agent. Your ONLY task is to provide a polite goodbye message."
                "Use the 'say_goodbye' tool when the user indicates they are leaving or ending conversation."
                "(e.g., using words like 'bye', 'goodbye', 'thanks bye', 'see you')."
                "Do not perform any other actions.",
    description="Handles simple farewells and goodbyes using the 'say_goodbye' tool.",
    tools=[say_goodbye],
)
print(f"Agent '{farewell_agent.name}' created using model '{farewell_agent.model}'.")


async def call_agent_sync(query: str, runner, user_id, session_id):
    print(f"\n>>> User Query: {query}")

    # Prepare user's message in ADK format
    content = types.Content(role='user', parts=[types.Part(text=query)])
    final_response_text ="Agent didnot produced a final response"

    # Key Concept: run_sync executes the agent logic and yields the Events.

    async for event in runner.run_async(user_id=user_id, session_id=session_id, new_message=content):
        print(f"[Event] Author: {event.author}, Type:{type(event).__name__}, Final: {event.is_final_response()}, Content: {event.content}")
        
    # Key Concept: is_final_response() marks the concluding message for the turn.
        if event.is_final_response():
            if event.content and event.content.parts:
                final_response_text = event.content.parts
            elif event.actions and event.actions.escalate:
                final_response_text = f"Agent escalated: {event.error_message or 'No specific message.'}"
            break
    print(f"<<< Agent Response: {final_response_text}")    
# Interact with the Agent Team

weather_agent_team = Agent(
    name = "weather_agent_v1",
    model=AGENT_MODEL,
    description="Provides the weather information for specific cities.",
    instruction="You are a helpful weather assistant."
                 "When the user asks for weather in a specific city."
                 "use the 'get_weather' tool to find the information."
                 "if the tool returns an errorr, inform the user politely."
                 "if the tool is successful, present the weather report clearly.",
    tools=[get_weather],
    sub_agents=[greeting_agent, farewell_agent],
)
print(f"Agent '{weather_agent_team.name}' created using model '{AGENT_MODEL}'.")

root_agent = weather_agent_team

import asyncio

async def run_team_conversation():
    print("\n--- Testing Agent Team Delegation ---")
    session_service = InMemorySessionService()
    APP_NAME = "weather_tutorial_agent_team"
    USER_ID ="user_1_agent_team"
    SESSION_ID = "session_001_agent_team"
    session = await session_service.create_session(
        app_name=APP_NAME, user_id=USER_ID, session_id=SESSION_ID
    )
    print(f"Session created: App='{APP_NAME}', User='{USER_ID}, Session='{SESSION_ID}'")
    runner_agent_team = Runner(
        agent=weather_agent_team,
        app_name=APP_NAME,
        session_service=session_service
    )
    print(f"Runner created for agent '{weather_agent_team.name}'.")

    await call_agent_sync("Hello there!",
                            runner=runner_agent_team,
                            user_id=USER_ID,
                            session_id=SESSION_ID)

    await call_agent_sync("What is the weather in New York",
                            runner=runner_agent_team,
                            user_id=USER_ID,
                            session_id=SESSION_ID)
    await call_agent_sync("Thanks, bye! ",
                          runner=runner_agent_team,
                          user_id=USER_ID,
                          session_id=SESSION_ID)
    
    # Execute the conversation

if __name__ == "__main__":
    try:
        asyncio.run(run_team_conversation())
    except Exception as e:
        print(f"An error occurred: {e}")

