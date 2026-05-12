"""Custom Agent: StoryFlowAgent

Demonstrates building a custom agent by inheriting from BaseAgent and implementing
_run_async_impl with custom orchestration logic.

Why custom? The conditional regeneration based on tone check result cannot be done
with standard SequentialAgent/LoopAgent/ParallelAgent — we need an if/else branch
based on a sub-agent's output.

Workflow:
  1. StoryGenerator - writes initial story based on a topic
  2. CriticReviserLoop (LoopAgent) - iteratively critiques and revises (max 2 iterations)
  3. PostProcessing (SequentialAgent) - grammar check then tone check
  4. Conditional: if tone is "negative", regenerate the story from scratch
"""

import json
import asyncio
import logging
from typing import AsyncGenerator
try:
    from typing import override
except ImportError:
    from typing_extensions import override

from dotenv import load_dotenv
load_dotenv()

from google.adk.agents import LlmAgent, LoopAgent, SequentialAgent, BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events.event import Event
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

APP_NAME = "custom_agent_app"
USER_ID = "user_1"
SESSION_ID = "session_1"
GEMINI_MODEL = "gemini-2.5-flash"


# ============================================================
# 1. CUSTOM AGENT CLASS
# ============================================================

class StoryFlowAgent(BaseAgent):
    """Custom agent for a story generation and refinement workflow.

    Orchestrates: generate -> critique/revise loop -> grammar/tone check
    -> conditional regeneration if tone is negative.
    """

    story_generator: LlmAgent
    critic: LlmAgent
    reviser: LlmAgent
    grammar_check: LlmAgent
    tone_check: LlmAgent
    loop_agent: LoopAgent
    sequential_agent: SequentialAgent

    model_config = {"arbitrary_types_allowed": True}

    def __init__(
        self,
        name: str,
        story_generator: LlmAgent,
        critic: LlmAgent,
        reviser: LlmAgent,
        grammar_check: LlmAgent,
        tone_check: LlmAgent,
    ):
        loop_agent = LoopAgent(
            name="CriticReviserLoop",
            sub_agents=[critic, reviser],
            max_iterations=2,
        )
        sequential_agent = SequentialAgent(
            name="PostProcessing",
            sub_agents=[grammar_check, tone_check],
        )

        sub_agents_list = [story_generator, loop_agent, sequential_agent]

        super().__init__(
            name=name,
            story_generator=story_generator,
            critic=critic,
            reviser=reviser,
            grammar_check=grammar_check,
            tone_check=tone_check,
            loop_agent=loop_agent,
            sequential_agent=sequential_agent,
            sub_agents=sub_agents_list,
        )

    @override
    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        logger.info(f"[{self.name}] Starting story generation workflow.")

        # Step 1: Generate initial story
        logger.info(f"[{self.name}] Running StoryGenerator...")
        async for event in self.story_generator.run_async(ctx):
            yield event

        if "current_story" not in ctx.session.state or not ctx.session.state["current_story"]:
            logger.error(f"[{self.name}] Failed to generate initial story. Aborting.")
            return

        logger.info(f"[{self.name}] Story generated ({len(ctx.session.state.get('current_story', ''))} chars)")

        # Step 2: Critic-Reviser loop
        logger.info(f"[{self.name}] Running CriticReviserLoop...")
        async for event in self.loop_agent.run_async(ctx):
            yield event

        logger.info(f"[{self.name}] Story revised ({len(ctx.session.state.get('current_story', ''))} chars)")

        # Step 3: Sequential post-processing (grammar + tone check)
        logger.info(f"[{self.name}] Running PostProcessing...")
        async for event in self.sequential_agent.run_async(ctx):
            yield event

        # Step 4: Conditional logic based on tone check result
        tone_check_result = ctx.session.state.get("tone_check_result", "")
        logger.info(f"[{self.name}] Tone check result: '{tone_check_result}'")

        if "negative" in tone_check_result.lower():
            logger.info(f"[{self.name}] Tone is negative — regenerating story...")
            async for event in self.story_generator.run_async(ctx):
                yield event
            logger.info(f"[{self.name}] Story regenerated.")
        else:
            logger.info(f"[{self.name}] Tone is acceptable. Keeping current story.")

        logger.info(f"[{self.name}] Workflow finished.")


# ============================================================
# 2. LLM SUB-AGENTS
# ============================================================

story_generator = LlmAgent(
    name="StoryGenerator",
    model=GEMINI_MODEL,
    instruction="""You are a story writer. Write a short story (around 100 words) on the following topic:
{topic}""",
    output_key="current_story",
)

critic = LlmAgent(
    name="Critic",
    model=GEMINI_MODEL,
    instruction="""You are a story critic. Review the story provided:
{current_story}
Provide 1-2 sentences of constructive criticism on how to improve it. Focus on plot or character.""",
    output_key="criticism",
)

reviser = LlmAgent(
    name="Reviser",
    model=GEMINI_MODEL,
    instruction="""You are a story reviser. Revise the story provided:
{current_story}
Based on the criticism:
{criticism}
Output only the revised story.""",
    output_key="current_story",
)

grammar_check = LlmAgent(
    name="GrammarCheck",
    model=GEMINI_MODEL,
    instruction="""You are a grammar checker. Check the grammar of the story provided:
{current_story}
Output only the suggested corrections as a list, or output 'Grammar is good!' if there are no errors.""",
    output_key="grammar_suggestions",
)

tone_check = LlmAgent(
    name="ToneCheck",
    model=GEMINI_MODEL,
    instruction="""You are a tone analyzer. Analyze the tone of the story provided:
{current_story}
Output only one word: 'positive' if the tone is generally positive, 'negative' if the tone is generally negative, or 'neutral' otherwise.""",
    output_key="tone_check_result",
)


# ============================================================
# 3. INSTANTIATE CUSTOM AGENT
# ============================================================

story_flow_agent = StoryFlowAgent(
    name="StoryFlowAgent",
    story_generator=story_generator,
    critic=critic,
    reviser=reviser,
    grammar_check=grammar_check,
    tone_check=tone_check,
)

root_agent = story_flow_agent

INITIAL_STATE = {"topic": "a brave kitten exploring a haunted house"}


# ============================================================
# 4. RUN
# ============================================================

async def main():
    session_service = InMemorySessionService()
    runner = Runner(
        agent=story_flow_agent,
        app_name=APP_NAME,
        session_service=session_service,
    )

    session = await session_service.create_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=SESSION_ID,
        state=INITIAL_STATE,
    )

    topic = "a lonely robot finding a friend in a junkyard"
    session.state["topic"] = topic
    print(f"Topic: {topic}\n")

    content = types.Content(role='user', parts=[types.Part(text="Generate a story about the preset topic.")])

    final_response = "No final response captured."
    async for event in runner.run_async(user_id=USER_ID, session_id=SESSION_ID, new_message=content):
        if event.is_final_response() and event.content and event.content.parts:
            final_response = event.content.parts[0].text

    print("\n--- Agent Interaction Result ---")
    print(f"Final Response:\n{final_response}\n")

    final_session = await session_service.get_session(
        app_name=APP_NAME, user_id=USER_ID, session_id=SESSION_ID
    )
    print("Final Session State:")
    state_summary = {
        k: v[:100] + "..." if isinstance(v, str) and len(v) > 100 else v
        for k, v in final_session.state.items()
    }
    print(json.dumps(state_summary, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
