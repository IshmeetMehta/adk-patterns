# Configure multiple models using LiteLlm
import os
from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm
from google.adk.sessions import InMemorySessionService
from google.adk.runners import Runner
from google.genai import types

import warnings
# Ignore all warnings
warnings.filterwarnings("ignore")
import logging
logging.basicConfig(level=logging.ERROR)
print("libraries imported.")


# Import API Keys or set Vertex Authentication 
os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"
os.environ["GOOGLE_CLOUD_PROJECT"] = "my-project-4-386519"
os.environ["GOOGLE_CLOUD_LOCATION"] = "us-central1"

MODEL = "gemini-2.5-flash"
print("\n Environment configured.")

# Tool: A python function that understands the user's request. knows it has a weather tool, and decides when and how to use it .
# An Agent: The AI "brain" that understands the user's request, knows it has a weather tool, and decides when and how to use it.

# Key Concept: DocStrings are Crucial! The agent's LLM relies heavily on the function's docstring to understand:
# - What the tool does
# - When to use it- What arguemnets it requires (city:str)
# - what information it returns

def get_weather(city: str) -> dict:
    """ Retrieves the current weather report for a specified city.
    Args:
        city( str) : The name of the city (e.g., "New York", "London", "Tokyo").
    Returns:
        dict: A dictionary containing the weather information.
              Includes a 'status' key ('success' or 'error').
              If 'success', includes a 'report' key with weather details.
              If 'error', includes an 'error_message' key.
    """

    print(f"----Tool: get_weather called for city:{city}---")
    city_normalized = city.lower().replace(" ", "")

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


# Define weather agent
AGENT_MODEL = MODEL

# Initialize root_agent to None
# Initialize ruuner_agent to None

# Note Im using Gemini model with the LiteLlm you can use any model which LiteLlm supports


root_agent = Agent(
    name = "root_agent_v1",
    # model=AGENT_MODEL, # Can be a string for Gemini or a LiteLlm object
    # LiteLlm reference
    model=LiteLlm(model=AGENT_MODEL),
    description="Provides weather information for specific cities.",
    instruction="You are a helpful weather assistant. "
                "When the user asks for the erather in a specific city, "
                "use the 'get_weather' tool to find the information. "
                "If the tool returns an error, inform the user politely. "
                "If the tool is successful, present the weather report clearly.",
    tools=[get_weather], # Pass the function directly
)
print(f"Agent '{root_agent.name}' created using model '{AGENT_MODEL}'.")


# To manage conversations and execute the agent, we need two components:
# SessionService
# Runner

## Session Management
# SessionService stores the conversation history and state
# InMemorySessionService is simple, non-persistent storage

session_service = InMemorySessionService()

# Define constants for identifying the interaction context
APP_NAME = "weather_tutorial_app"
USER_ID = "user_1"
SESSION_ID = "session_001" # Using fixed session to display

# Create the specific session where the conversation will happen

async def init_session(app_name:str,user_id:str,session_id:str) -> InMemorySessionService:
    session = await session_service.create_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=SESSION_ID, 
    )
    print(f"Session Created: App='{APP_NAME}, User='{USER_ID}, Session='{SESSION_ID}'")
    return session

## -- Runner ---
# Runner orchestrates the agent execution loop
runner = Runner (
    agent=root_agent, # The agent we want to run
    app_name=APP_NAME, # Associates runs with our app
    session_service=session_service # Uses our session manager
)
print(f"Runner created for the agent '{runner.agent.name}'.")

# Interact with Agent
# aysnc helper function will be using runner to provide the user/session context and new messgae
# Packages into the  ADK Content format
# Iterates throught the Evetns yielded by the runner. Eventes represents the steps in the agents execution

from google.genai import types # For creating message Contents/Parts

async def call_agent_sync(query: str, runner, user_id, session_id):
    print(f"\n>>> User Query: {query}")

    # Prepare the user's message in AD format
    content = types.content(role='user', parts=[types.Part(text=query)])
    final_response_text = "Agent didnot produced a final response"

    # Key Concept : run_sync executes the agent logic and yields the Events.
    async for event in runner.run_async(user_id=user_id, session_id=session_id):
        print(f" [Event] Author: {event.author}, Type:{type(event).__name__}, Final: {event.is_final_response()}, Content: {event.content}")

        # Key Concept: is_final_response() marks the concluding messsage for the turn.
        if event.is_final_response():
            if event.context and event.content.parts:
            # Assuming text response in the first part
              final_response_text = event.content.parts
        elif event.actions and event.actions.escalate:
              final_response_text = f"Agent escalated: {event.error_message or 'No specific message.'}"
        
        break

    print(f"<<< Agent Response: {final_response_text}")

# @title Run the Initial Conversation
async def run_conversation():
    await call_agent_sync("What is the weather like in London ?",
                            runner=runner,
                            user_id=USER_ID,
                            session_id=SESSION_ID)

    await call_agent_sync("How about Paris ?",
                            runner=runner,
                            user_id=USER_ID,
                            session_id=SESSION_ID)
    await call_agent_sync("Tell me the weather in New York",
                          runner=runner,
                          user_id=USER_ID,
                          session_id=SESSION_ID)
    
    # Execute the conversation

    import asyncio
    if __name__ == "__main__":
        try:
            asyncio.run(run_conversation())
        except Exception as e:
            print(f"An error occurred: {e}")


    




