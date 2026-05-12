"""Multi-Agent Systems in ADK

Demonstrates the three core multi-agent interaction patterns from
https://adk.dev/agents/multi-agents/:

  DEMO 1: Shared Session State (output_key + state templating)
    - SequentialAgent pipeline where agents pass data via session state

  DEMO 2: LLM-Driven Delegation (Agent Transfer)
    - Coordinator agent that dynamically routes to specialist sub-agents
      using transfer_to_agent

  DEMO 3: AgentTool (Explicit Invocation)
    - Parent agent that calls another agent as a tool
"""

import json
import asyncio

from dotenv import load_dotenv
load_dotenv()

from google.adk.agents import LlmAgent
from google.adk.agents.sequential_agent import SequentialAgent
from google.adk.tools.agent_tool import AgentTool
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

APP_NAME = "multi_agent_demos"
USER_ID = "user_1"
GEMINI_MODEL = "gemini-2.5-flash"


# ============================================================
# DEMO 1: Shared Session State
# ============================================================
# SequentialAgent where agents communicate via session state.
# AgentA finds a capital -> stores in state['capital_city']
# AgentB reads state['capital_city'] -> provides details
# AgentC reads state['city_details'] -> generates a travel tip

agent_a = LlmAgent(
    name="CapitalFinder",
    model=GEMINI_MODEL,
    instruction="You are a geography expert. Identify the capital city of the country the user asks about. Output only the city name, nothing else.",
    description="Finds the capital city of a country.",
    output_key="capital_city",
)

agent_b = LlmAgent(
    name="CityDetailer",
    model=GEMINI_MODEL,
    instruction="""You are a city information expert. Provide 2-3 interesting facts about {capital_city}.
Output only the facts as a short paragraph.""",
    description="Provides interesting facts about a city.",
    output_key="city_details",
)

agent_c = LlmAgent(
    name="TravelAdvisor",
    model=GEMINI_MODEL,
    instruction="""You are a travel advisor. Based on these facts about {capital_city}:
{city_details}

Provide one practical travel tip for visitors. Keep it to 1-2 sentences.""",
    description="Gives travel advice based on city details.",
    output_key="travel_tip",
)

shared_state_pipeline = SequentialAgent(
    name="CityInfoPipeline",
    sub_agents=[agent_a, agent_b, agent_c],
    description="Sequential pipeline: find capital -> get details -> travel tip.",
)


# ============================================================
# DEMO 2: LLM-Driven Delegation (Agent Transfer)
# ============================================================
# Coordinator agent routes requests to specialist sub-agents.
# The LLM decides which agent to transfer to based on the query.

booking_agent = LlmAgent(
    name="BookingAgent",
    model=GEMINI_MODEL,
    instruction="""You are a booking specialist. Help users with flight and hotel bookings.
When you receive a booking request:
1. Confirm the booking details (destination, dates, preferences)
2. Provide a mock confirmation with a booking reference number
Always be professional and thorough.""",
    description="Handles flight and hotel booking requests.",
)

faq_agent = LlmAgent(
    name="FAQAgent",
    model=GEMINI_MODEL,
    instruction="""You are a FAQ specialist. Answer general questions about travel policies,
baggage allowances, cancellation policies, and loyalty programs.
Keep answers concise and helpful.""",
    description="Answers frequently asked questions about travel policies and general info.",
)

complaint_agent = LlmAgent(
    name="ComplaintAgent",
    model=GEMINI_MODEL,
    instruction="""You are a customer service specialist handling complaints.
Be empathetic and solution-oriented. Acknowledge the issue, apologize,
and propose a resolution. Provide a mock case number for tracking.""",
    description="Handles customer complaints and service issues.",
)

coordinator_agent = LlmAgent(
    name="TravelCoordinator",
    model=GEMINI_MODEL,
    instruction="""You are a travel agency coordinator. Your job is to understand the user's
request and delegate to the right specialist:

- For booking flights or hotels -> transfer to BookingAgent
- For general questions, policies, or FAQs -> transfer to FAQAgent
- For complaints or service issues -> transfer to ComplaintAgent

Always greet the user first, understand their need, then transfer to the appropriate agent.
Do NOT try to handle requests yourself - always delegate.""",
    description="Main coordinator that routes to specialist agents.",
    sub_agents=[booking_agent, faq_agent, complaint_agent],
)


# ============================================================
# DEMO 3: AgentTool (Explicit Invocation)
# ============================================================
# An agent wrapped as a tool, called explicitly by a parent agent.

fact_checker_agent = LlmAgent(
    name="FactChecker",
    model=GEMINI_MODEL,
    instruction="""You are a fact checker. When given a claim or statement,
evaluate its accuracy. Respond with:
- VERIFIED: if the claim is accurate
- UNVERIFIED: if the claim cannot be confirmed
- FALSE: if the claim is inaccurate
Include a brief explanation (1 sentence).""",
    description="Verifies the accuracy of claims and statements.",
)

fact_checker_tool = AgentTool(agent=fact_checker_agent)

writer_with_fact_check = LlmAgent(
    name="FactCheckedWriter",
    model=GEMINI_MODEL,
    instruction="""You are a writer who ensures accuracy. When asked to write about a topic:
1. Write a short paragraph about the topic
2. Use the FactChecker tool to verify at least one key claim from what you wrote
3. If the fact check returns FALSE, correct your writing
4. Present the final verified paragraph to the user

Always fact-check before giving your final answer.""",
    description="Writes content and uses fact-checking to ensure accuracy.",
    tools=[fact_checker_tool],
)


# ============================================================
# root_agent for ADK web UI (uses the coordinator for interactive use)
# ============================================================
root_agent = coordinator_agent


# ============================================================
# SESSION & RUNNERS
# ============================================================

session_service = InMemorySessionService()

runners = {
    "shared_state": Runner(agent=shared_state_pipeline, app_name=APP_NAME, session_service=session_service),
    "delegation": Runner(agent=coordinator_agent, app_name=APP_NAME, session_service=session_service),
    "agent_tool": Runner(agent=writer_with_fact_check, app_name=APP_NAME, session_service=session_service),
}


# ============================================================
# HELPERS
# ============================================================

async def call_agent(runner_instance, session_id, query, label=""):
    print(f"\n>>> [{label}] Query: {query}")
    user_content = types.Content(role='user', parts=[types.Part(text=query)])
    final_response = "No final response received."

    async for event in runner_instance.run_async(user_id=USER_ID, session_id=session_id, new_message=user_content):
        if event.content and event.content.parts:
            for part in event.content.parts:
                if part.text and part.text.strip():
                    author = event.author
                    if event.is_final_response():
                        final_response = part.text.strip()
                    elif author and not event.is_final_response():
                        print(f"  [{author}]: {part.text.strip()[:150]}...")

    print(f"<<< Response: {final_response[:300]}")
    return final_response


# ============================================================
# MAIN
# ============================================================

async def main():
    # --- DEMO 1: Shared Session State ---
    print("=" * 60)
    print("DEMO 1: Shared Session State (Sequential Pipeline)")
    print("=" * 60)
    sid1 = "session_shared_state"
    await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id=sid1)
    await call_agent(runners["shared_state"], sid1, "Tell me about Japan", label="SharedState")

    session = await session_service.get_session(app_name=APP_NAME, user_id=USER_ID, session_id=sid1)
    print("\n--- Session State ---")
    for key in ["capital_city", "city_details", "travel_tip"]:
        val = session.state.get(key, "N/A")
        print(f"  {key}: {val[:150]}{'...' if len(str(val)) > 150 else ''}")
    print("-" * 60)

    # --- DEMO 2: LLM-Driven Delegation ---
    print("\n" + "=" * 60)
    print("DEMO 2: LLM-Driven Delegation (Agent Transfer)")
    print("=" * 60)

    sid2a = "session_delegation_booking"
    await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id=sid2a)
    await call_agent(runners["delegation"], sid2a, "I need to book a flight from NYC to London for next Friday", label="Delegation→Booking")

    sid2b = "session_delegation_faq"
    await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id=sid2b)
    await call_agent(runners["delegation"], sid2b, "What is the baggage allowance for economy class?", label="Delegation→FAQ")

    sid2c = "session_delegation_complaint"
    await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id=sid2c)
    await call_agent(runners["delegation"], sid2c, "My flight was delayed 5 hours and nobody helped me at the gate!", label="Delegation→Complaint")

    # --- DEMO 3: AgentTool ---
    print("\n" + "=" * 60)
    print("DEMO 3: AgentTool (Explicit Invocation)")
    print("=" * 60)
    sid3 = "session_agent_tool"
    await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id=sid3)
    await call_agent(runners["agent_tool"], sid3, "Write a short paragraph about the Eiffel Tower", label="AgentTool")
    print("-" * 60)


if __name__ == "__main__":
    asyncio.run(main())
