"""Review/Critique Pattern (Generator-Critic)

From https://adk.dev/agents/multi-agents/#reviewcritique-pattern-generator-critic

Demonstrates two multi-agent patterns:

  DEMO 1: Basic Review/Critique (Generator-Critic)
    - SequentialAgent: DraftWriter -> FactChecker -> Reviser
    - Generator writes a draft, critic reviews it, reviser improves based on feedback

  DEMO 2: Iterative Refinement (LoopAgent)
    - LoopAgent: CodeRefiner -> QualityChecker -> StopChecker
    - Code is iteratively refined until quality check passes or max_iterations is reached
"""

import json
import asyncio
from typing import AsyncGenerator

from dotenv import load_dotenv
load_dotenv()

try:
    from typing import override
except ImportError:
    from typing_extensions import override

from google.adk.agents import LlmAgent, LoopAgent, SequentialAgent, BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events.event import Event, EventActions
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

APP_NAME = "review_critique_app"
USER_ID = "user_1"
GEMINI_MODEL = "gemini-2.5-flash"


# ============================================================
# DEMO 1: Review/Critique Pattern (Generator-Critic)
# ============================================================

# Step 1: Generator writes a draft
draft_writer = LlmAgent(
    name="DraftWriter",
    model=GEMINI_MODEL,
    instruction="""You are a technical writer. Write a short, informative paragraph (3-5 sentences)
about the topic the user provides. Focus on including specific facts, dates, and figures.
Output only the paragraph text.""",
    description="Writes an initial draft paragraph on a given topic.",
    output_key="draft_text",
)

# Step 2: Critic reviews the draft
fact_checker = LlmAgent(
    name="FactChecker",
    model=GEMINI_MODEL,
    instruction="""You are a meticulous fact checker. Review the following text for factual accuracy:

{draft_text}

For each claim in the text:
- Mark it as CORRECT if accurate
- Mark it as NEEDS CORRECTION if inaccurate, and provide the correct information
- Mark it as UNVERIFIABLE if you cannot confirm

Output your review as a structured list. End with an overall verdict: "VALID" or "NEEDS REVISION".""",
    description="Reviews draft text for factual accuracy.",
    output_key="review_feedback",
)

# Step 3: Reviser improves based on feedback
reviser = LlmAgent(
    name="Reviser",
    model=GEMINI_MODEL,
    instruction="""You are an editor. You have the original draft and fact-check feedback:

**Original Draft:**
{draft_text}

**Fact-Check Feedback:**
{review_feedback}

If the feedback says "VALID", return the original draft unchanged.
If it says "NEEDS REVISION", incorporate all corrections into a revised paragraph.
Output only the final paragraph text.""",
    description="Revises the draft based on fact-check feedback.",
    output_key="final_text",
)

# Pipeline: Write -> Review -> Revise
review_critique_pipeline = SequentialAgent(
    name="ReviewCritiquePipeline",
    sub_agents=[draft_writer, fact_checker, reviser],
    description="Generates a draft, fact-checks it, and revises based on feedback.",
)


# ============================================================
# DEMO 2: Iterative Refinement Pattern
# ============================================================

# Agent to generate/refine code
code_refiner = LlmAgent(
    name="CodeRefiner",
    model=GEMINI_MODEL,
    include_contents='none',
    instruction="""You are a Python developer. Your task:

**Requirements:**
{requirements}

**Current Code (if any):**
{current_code}

**Quality Feedback (if any):**
{quality_feedback}

If there is no current code, write Python code from scratch to meet the requirements.
If there is existing code with quality feedback, refine the code to address the feedback.

Output ONLY the complete Python code, no explanations.""",
    description="Generates or refines Python code based on requirements and feedback.",
    output_key="current_code",
)

# Agent to evaluate code quality
quality_checker = LlmAgent(
    name="QualityChecker",
    model=GEMINI_MODEL,
    include_contents='none',
    instruction="""You are a code quality reviewer. Evaluate this Python code against the requirements:

**Requirements:**
{requirements}

**Code to Review:**
```python
{current_code}
```

Check for:
1. Correctness: Does it meet the requirements?
2. Edge cases: Does it handle edge cases?
3. Style: Does it follow PEP 8?
4. Documentation: Does it have docstrings?

If ALL checks pass, output exactly: pass
If ANY check fails, output exactly: fail
Then on the next line, provide specific feedback on what needs improvement.""",
    description="Evaluates code quality and provides feedback.",
    output_key="quality_status",
)

# Agent to extract feedback from quality check for the refiner
feedback_extractor = LlmAgent(
    name="FeedbackExtractor",
    model=GEMINI_MODEL,
    include_contents='none',
    instruction="""Extract the actionable feedback from this quality check result:

{quality_status}

If the status starts with "pass", output: No changes needed.
If the status starts with "fail", output only the specific improvement suggestions as a concise bulleted list.""",
    description="Extracts feedback from quality check for the refiner.",
    output_key="quality_feedback",
)

# Custom agent to check quality_status and escalate if "pass"
class CheckStatusAndEscalate(BaseAgent):
    @override
    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        status = ctx.session.state.get("quality_status", "fail")
        should_stop = status.strip().lower().startswith("pass")
        if should_stop:
            print(f"  [StopChecker] Quality passed — exiting loop.")
        else:
            print(f"  [StopChecker] Quality failed — continuing refinement.")
        yield Event(author=self.name, actions=EventActions(escalate=should_stop))


refinement_loop = LoopAgent(
    name="CodeRefinementLoop",
    max_iterations=3,
    sub_agents=[code_refiner, quality_checker, feedback_extractor, CheckStatusAndEscalate(name="StopChecker")],
)

# Wrap in a SequentialAgent so we can set initial state
iterative_refinement_pipeline = refinement_loop


# ============================================================
# root_agent for ADK web UI (uses the review/critique pipeline)
# ============================================================
root_agent = review_critique_pipeline


# ============================================================
# SESSION & RUNNERS
# ============================================================

session_service = InMemorySessionService()

runners = {
    "review": Runner(agent=review_critique_pipeline, app_name=APP_NAME, session_service=session_service),
    "iterative": Runner(agent=iterative_refinement_pipeline, app_name=APP_NAME, session_service=session_service),
}


# ============================================================
# HELPERS
# ============================================================

async def call_agent(runner_instance, session_id, query, label=""):
    print(f"\n>>> [{label}] Query: {query}")
    user_content = types.Content(role='user', parts=[types.Part(text=query)])

    async for event in runner_instance.run_async(user_id=USER_ID, session_id=session_id, new_message=user_content):
        if event.content and event.content.parts and event.content.parts[0].text:
            author = event.author or "Agent"
            text = event.content.parts[0].text.strip()
            if text:
                print(f"  [{author}]: {text[:250]}{'...' if len(text) > 250 else ''}")


# ============================================================
# MAIN
# ============================================================

async def main():
    # --- DEMO 1: Review/Critique Pattern ---
    print("=" * 60)
    print("DEMO 1: Review/Critique Pattern (Generator-Critic)")
    print("=" * 60)
    sid1 = "session_review"
    await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id=sid1)
    await call_agent(runners["review"], sid1, "Write about the history of the Python programming language", label="Review/Critique")

    session = await session_service.get_session(app_name=APP_NAME, user_id=USER_ID, session_id=sid1)
    print("\n--- Session State ---")
    for key in ["draft_text", "review_feedback", "final_text"]:
        val = session.state.get(key, "N/A")
        print(f"  [{key}]: {str(val)[:200]}{'...' if len(str(val)) > 200 else ''}")
    print("-" * 60)

    # --- DEMO 2: Iterative Refinement Pattern ---
    print("\n" + "=" * 60)
    print("DEMO 2: Iterative Refinement Pattern (LoopAgent)")
    print("=" * 60)
    sid2 = "session_iterative"
    await session_service.create_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=sid2,
        state={
            "requirements": "Write a Python function called 'fibonacci' that returns the nth Fibonacci number. Handle edge cases (n < 0, n = 0, n = 1). Include a docstring and type hints.",
            "current_code": "",
            "quality_feedback": "",
        },
    )
    await call_agent(runners["iterative"], sid2, "Generate code meeting the requirements", label="Iterative")

    session2 = await session_service.get_session(app_name=APP_NAME, user_id=USER_ID, session_id=sid2)
    print("\n--- Final Code ---")
    print(session2.state.get("current_code", "N/A")[:600])
    print(f"\n--- Quality Status: {session2.state.get('quality_status', 'N/A')[:100]}")
    print("-" * 60)


if __name__ == "__main__":
    asyncio.run(main())
