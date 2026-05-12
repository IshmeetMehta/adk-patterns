"""Agent Routing Patterns

Python implementation of routing patterns from https://adk.dev/agents/routing/

RoutedAgent is TypeScript-only in ADK, so we implement equivalent patterns
using custom BaseAgent with explicit routing functions.

  DEMO 1: Basic Routing — select agent based on runtime config
  DEMO 2: Fallback on Error — retry with fallback agent if primary fails
  DEMO 3: Planning Mode — switch between basic and planning agents
  DEMO 4: Auto-Routing by Complexity — LLM classifier selects agent
"""

import asyncio
import logging
from typing import AsyncGenerator, Optional, Callable, Any

try:
    from typing import override
except ImportError:
    from typing_extensions import override

from dotenv import load_dotenv
load_dotenv()

from google.adk.agents import LlmAgent, BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools import FunctionTool, google_search
from google.genai import types, Client

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

APP_NAME = "agent_routing_app"
USER_ID = "user_1"
GEMINI_MODEL = "gemini-2.5-flash"


# ============================================================
# REUSABLE: RoutedAgent (custom BaseAgent)
# ============================================================
# Mirrors the TypeScript RoutedAgent behavior:
# - Router function selects one agent per invocation
# - Failover: if selected agent fails before yielding events,
#   router is called again with error context
# - A failed key cannot be re-selected

RouterFn = Callable[
    [dict[str, BaseAgent], InvocationContext, Optional[dict]],
    str | None,
]

AsyncRouterFn = Callable[
    [dict[str, BaseAgent], InvocationContext, Optional[dict]],
    Any,  # Coroutine returning str | None
]


class RoutedAgent(BaseAgent):
    """Custom agent that routes to one sub-agent per invocation.

    Implements the RoutedAgent pattern from the ADK TypeScript SDK
    using Python BaseAgent primitives.
    """

    agents: dict[str, BaseAgent]
    router: RouterFn | AsyncRouterFn

    model_config = {"arbitrary_types_allowed": True}

    @override
    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        failed_keys: set[str] = set()
        last_error: Exception | None = None

        while True:
            error_context = None
            if failed_keys:
                error_context = {
                    "failed_keys": frozenset(failed_keys),
                    "last_error": last_error,
                }

            result = self.router(self.agents, ctx, error_context)
            if asyncio.iscoroutine(result):
                selected_key = await result
            else:
                selected_key = result

            if selected_key is None or selected_key in failed_keys:
                if last_error:
                    raise last_error
                return

            if selected_key not in self.agents:
                raise ValueError(
                    f"Router returned unknown key '{selected_key}'. "
                    f"Available: {list(self.agents.keys())}"
                )

            agent = self.agents[selected_key]
            events_yielded = 0

            try:
                async for event in agent.run_async(ctx):
                    events_yielded += 1
                    yield event
                return
            except Exception as e:
                if events_yielded > 0:
                    raise
                failed_keys.add(selected_key)
                last_error = e
                logger.warning(
                    "Agent '%s' failed before yielding events: %s. Retrying.",
                    selected_key, e,
                )


# ============================================================
# DEMO 1: Basic Routing
# ============================================================
# Routes between agents based on a runtime config value.

agent_formal = LlmAgent(
    name="FormalAgent",
    model=GEMINI_MODEL,
    instruction="""You are a formal, professional assistant. Always use proper language,
complete sentences, and a respectful tone. Address the user formally.""",
    description="Responds in a formal, professional tone.",
)

agent_casual = LlmAgent(
    name="CasualAgent",
    model=GEMINI_MODEL,
    instruction="""You are a casual, friendly assistant. Use informal language,
contractions, and a relaxed tone. Feel free to use humor.""",
    description="Responds in a casual, friendly tone.",
)

basic_config = {"selected_agent": "formal"}


def basic_router(
    agents: dict[str, BaseAgent],
    ctx: InvocationContext,
    error_context: Optional[dict],
) -> str:
    return basic_config["selected_agent"]


basic_routed_agent = RoutedAgent(
    name="BasicRoutedAgent",
    agents={"formal": agent_formal, "casual": agent_casual},
    router=basic_router,
    description="Routes between formal and casual agents based on config.",
)


# ============================================================
# DEMO 2: Fallback on Error
# ============================================================
# Primary agent fails before yielding events (simulating a
# service health check failure). Router retries with fallback.
# Per the RoutedAgent contract: failover only applies if the
# agent fails BEFORE yielding any events.


class PremiumServiceAgent(BaseAgent):
    """Agent that checks a premium service before responding.

    Simulates a service health check that fails, causing the
    RoutedAgent to invoke the fallback.
    """

    @override
    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        # Simulate service health check — fails before yielding any events
        raise ConnectionError("Premium API is down for maintenance")
        yield  # pragma: no cover — makes this a generator


primary_agent = PremiumServiceAgent(
    name="PrimaryAgent",
    description="Premium service agent (simulated failure).",
)

fallback_agent = LlmAgent(
    name="FallbackAgent",
    model=GEMINI_MODEL,
    instruction="""You are a general knowledge assistant. Answer questions using
your built-in knowledge. Mention that the premium service was unavailable
so you're providing general information instead.""",
    description="Provides general answers when premium service is unavailable.",
)


def fallback_router(
    agents: dict[str, BaseAgent],
    ctx: InvocationContext,
    error_context: Optional[dict],
) -> str | None:
    if error_context is None:
        return "primary"
    if "primary" in error_context["failed_keys"]:
        print(f"  [Router] Primary failed: {error_context['last_error']}. Falling back.")
        return "fallback"
    return None


fallback_routed_agent = RoutedAgent(
    name="FallbackRoutedAgent",
    agents={"primary": primary_agent, "fallback": fallback_agent},
    router=fallback_router,
    description="Routes to primary agent, falls back if it fails.",
)


# ============================================================
# DEMO 3: Planning Mode
# ============================================================
# Switches between a basic agent (read+write tools) and a
# planning agent (read-only, more analytical).

def read_file(file_path: str) -> str:
    """Reads content from a file (simulated).

    Args:
        file_path: Path to the file to read.

    Returns:
        The file contents.
    """
    mock_files = {
        "config.yaml": "database:\n  host: localhost\n  port: 5432\n  name: myapp_db",
        "app.py": "from flask import Flask\napp = Flask(__name__)\n\n@app.route('/')\ndef home():\n    return 'Hello World'",
        "requirements.txt": "flask==3.0.0\nrequests==2.31.0\npydantic==2.5.0",
    }
    return mock_files.get(file_path, f"File '{file_path}' not found.")


def write_file(file_path: str, content: str) -> str:
    """Writes content to a file (simulated).

    Args:
        file_path: Path to the file to write.
        content: Content to write to the file.

    Returns:
        Confirmation message.
    """
    return f"Successfully wrote {len(content)} characters to {file_path}."


read_tool = FunctionTool(func=read_file)
write_tool = FunctionTool(func=write_file)

basic_agent = LlmAgent(
    name="BasicAssistant",
    model=GEMINI_MODEL,
    instruction="""You are a helpful coding assistant. You can read and write files.
Use the tools to help the user with their request.""",
    description="General assistant with read and write capabilities.",
    tools=[read_tool, write_tool],
)

planning_agent = LlmAgent(
    name="PlanningAssistant",
    model=GEMINI_MODEL,
    instruction="""You are a planning and analysis expert. You can ONLY read files —
you cannot make changes. Analyze the codebase carefully and provide
a detailed plan for what changes should be made and why.

Format your response as:
## Analysis
[What you found]

## Recommended Changes
1. [Change 1]
2. [Change 2]
...""",
    description="Read-only analyst that provides detailed plans.",
    tools=[read_tool],
)

planning_mode = {"enabled": False}


def planning_router(
    agents: dict[str, BaseAgent],
    ctx: InvocationContext,
    error_context: Optional[dict],
) -> str:
    return "planning" if planning_mode["enabled"] else "basic"


planning_routed_agent = RoutedAgent(
    name="PlanningRoutedAgent",
    agents={"basic": basic_agent, "planning": planning_agent},
    router=planning_router,
    description="Routes between basic (read+write) and planning (read-only) modes.",
)


# ============================================================
# DEMO 4: Auto-Routing by Complexity
# ============================================================
# Uses a lightweight LLM classifier to categorize input complexity
# and route to the appropriate agent.

simple_agent = LlmAgent(
    name="SimpleAssistant",
    model=GEMINI_MODEL,
    instruction="""You are a simple, fast assistant for basic questions.
Give short, direct answers. Keep responses under 3 sentences.""",
    description="Handles simple, straightforward questions.",
)

complex_agent = LlmAgent(
    name="ExpertAssistant",
    model=GEMINI_MODEL,
    instruction="""You are an expert analyst for complex questions.
Provide thorough, detailed answers with explanations, examples,
and considerations. Structure your response with clear sections.""",
    description="Handles complex questions requiring detailed analysis.",
    tools=[google_search],
)

gemini_client = Client()


async def complexity_router(
    agents: dict[str, BaseAgent],
    ctx: InvocationContext,
    error_context: Optional[dict],
) -> str:
    if error_context is not None:
        return "complex"

    user_text = ""
    if ctx.user_content and ctx.user_content.parts:
        for part in ctx.user_content.parts:
            if part.text:
                user_text = part.text
                break

    if not user_text:
        return "simple"

    response = gemini_client.models.generate_content(
        model=GEMINI_MODEL,
        contents=types.Content(
            role="user",
            parts=[types.Part(text=(
                "Classify this user request as 'simple' or 'complex'. "
                "Simple = factual, one-step, quick answer. "
                "Complex = multi-step reasoning, analysis, comparison, or research.\n"
                "Reply with ONLY the word 'simple' or 'complex'.\n\n"
                f'Request: "{user_text}"'
            ))],
        ),
    )

    classification = response.text.strip().lower() if response.text else "simple"
    selected = "complex" if "complex" in classification else "simple"
    print(f"  [Classifier] Input classified as: {selected}")
    return selected


auto_routed_agent = RoutedAgent(
    name="AutoRoutedAgent",
    agents={"simple": simple_agent, "complex": complex_agent},
    router=complexity_router,
    description="Auto-routes to simple or complex agent based on input complexity.",
)


# ============================================================
# root_agent for ADK web UI (uses auto-routing)
# ============================================================
root_agent = auto_routed_agent


# ============================================================
# SESSION & RUNNERS
# ============================================================

session_service = InMemorySessionService()

runners = {
    "basic": Runner(agent=basic_routed_agent, app_name=APP_NAME, session_service=session_service),
    "fallback": Runner(agent=fallback_routed_agent, app_name=APP_NAME, session_service=session_service),
    "planning": Runner(agent=planning_routed_agent, app_name=APP_NAME, session_service=session_service),
    "auto": Runner(agent=auto_routed_agent, app_name=APP_NAME, session_service=session_service),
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
                    author = event.author or "Agent"
                    if event.is_final_response():
                        final_response = part.text.strip()
                    elif author:
                        print(f"  [{author}]: {part.text.strip()[:200]}...")

    print(f"<<< Response: {final_response[:400]}")
    return final_response


# ============================================================
# MAIN
# ============================================================

async def main():
    # --- DEMO 1: Basic Routing ---
    print("=" * 60)
    print("DEMO 1: Basic Routing (config-based agent selection)")
    print("=" * 60)

    sid1a = "session_basic_formal"
    await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id=sid1a)

    basic_config["selected_agent"] = "formal"
    await call_agent(runners["basic"], sid1a, "What is machine learning?", label="Basic→Formal")

    sid1b = "session_basic_casual"
    await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id=sid1b)

    basic_config["selected_agent"] = "casual"
    await call_agent(runners["basic"], sid1b, "What is machine learning?", label="Basic→Casual")

    # --- DEMO 2: Fallback on Error ---
    print("\n" + "=" * 60)
    print("DEMO 2: Fallback on Error (primary fails, fallback handles)")
    print("=" * 60)

    sid2 = "session_fallback"
    await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id=sid2)
    await call_agent(runners["fallback"], sid2, "What are the latest trends in AI?", label="Fallback")

    # --- DEMO 3: Planning Mode ---
    print("\n" + "=" * 60)
    print("DEMO 3: Planning Mode (basic vs read-only planning)")
    print("=" * 60)

    sid3a = "session_planning_basic"
    await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id=sid3a)

    planning_mode["enabled"] = False
    await call_agent(runners["planning"], sid3a, "Read config.yaml and add a redis cache section to it", label="Planning→Basic")

    sid3b = "session_planning_plan"
    await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id=sid3b)

    planning_mode["enabled"] = True
    await call_agent(runners["planning"], sid3b, "Read config.yaml and suggest what improvements we should make", label="Planning→Plan")

    # --- DEMO 4: Auto-Routing by Complexity ---
    print("\n" + "=" * 60)
    print("DEMO 4: Auto-Routing by Complexity (LLM classifier)")
    print("=" * 60)

    sid4a = "session_auto_simple"
    await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id=sid4a)
    await call_agent(runners["auto"], sid4a, "What is the capital of France?", label="Auto→Simple")

    sid4b = "session_auto_complex"
    await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id=sid4b)
    await call_agent(
        runners["auto"], sid4b,
        "Compare and contrast microservices vs monolithic architecture, considering scalability, team structure, deployment complexity, and debugging challenges.",
        label="Auto→Complex",
    )

    print("\n" + "=" * 60)
    print("All routing demos completed.")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
