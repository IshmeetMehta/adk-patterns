"""Parallel Fan-Out/Gather Pattern

From https://adk.dev/agents/multi-agents/#parallel-fan-outgather-pattern

Executes independent tasks simultaneously using ParallelAgent (Fan-Out),
then a subsequent agent aggregates all results (Gather).

  ParallelAgent(Fan-Out):
    - SentimentAnalyzer  -> state['sentiment_result']
    - KeywordExtractor   -> state['keyword_result']
    - SummaryWriter      -> state['summary_result']

  SequentialAgent(Gather):
    -> ParallelAgent -> Synthesizer reads all three state keys
"""

import json
import asyncio

from dotenv import load_dotenv
load_dotenv()

from google.adk.agents import LlmAgent
from google.adk.agents.sequential_agent import SequentialAgent
from google.adk.agents.parallel_agent import ParallelAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

APP_NAME = "parallel_fanout_app"
USER_ID = "user_1"
GEMINI_MODEL = "gemini-2.5-flash"


# ============================================================
# 1. FAN-OUT: Three independent analysis agents
# ============================================================

sentiment_analyzer = LlmAgent(
    name="SentimentAnalyzer",
    model=GEMINI_MODEL,
    instruction="""You are a sentiment analysis expert. Analyze the sentiment of the following text:

{input_text}

Output a JSON object with:
- "sentiment": one of "positive", "negative", "neutral", "mixed"
- "confidence": a percentage (e.g., "85%")
- "explanation": one sentence explaining why

Output ONLY the JSON object.""",
    description="Analyzes the sentiment of input text.",
    output_key="sentiment_result",
)

keyword_extractor = LlmAgent(
    name="KeywordExtractor",
    model=GEMINI_MODEL,
    instruction="""You are a keyword extraction specialist. Extract the top 5 keywords or key phrases from the following text:

{input_text}

Output a JSON object with:
- "keywords": a list of 5 strings
- "primary_topic": the single most important topic

Output ONLY the JSON object.""",
    description="Extracts keywords and key phrases from text.",
    output_key="keyword_result",
)

summary_writer = LlmAgent(
    name="SummaryWriter",
    model=GEMINI_MODEL,
    instruction="""You are a summarization expert. Write a concise 1-2 sentence summary of the following text:

{input_text}

Output ONLY the summary text, nothing else.""",
    description="Writes a concise summary of input text.",
    output_key="summary_result",
)

# ParallelAgent runs all three concurrently
parallel_analysis = ParallelAgent(
    name="ParallelTextAnalysis",
    sub_agents=[sentiment_analyzer, keyword_extractor, summary_writer],
    description="Runs sentiment, keyword, and summary analysis in parallel.",
)


# ============================================================
# 2. GATHER: Synthesizer combines all results
# ============================================================

synthesizer = LlmAgent(
    name="Synthesizer",
    model=GEMINI_MODEL,
    instruction="""You are a report writer. Combine the following analysis results into a structured report:

**Sentiment Analysis:**
{sentiment_result}

**Keywords:**
{keyword_result}

**Summary:**
{summary_result}

Create a clean, formatted report with sections for each analysis. Add a brief "Overall Assessment" section at the end that ties the findings together in 1-2 sentences.""",
    description="Combines parallel analysis results into a structured report.",
    output_key="final_report",
)


# ============================================================
# 3. PIPELINE: Fan-Out then Gather
# ============================================================

root_agent = SequentialAgent(
    name="TextAnalysisPipeline",
    sub_agents=[parallel_analysis, synthesizer],
    description="Parallel text analysis (fan-out) followed by synthesis (gather).",
)


# ============================================================
# SESSION & RUNNER
# ============================================================

session_service = InMemorySessionService()
runner = Runner(agent=root_agent, app_name=APP_NAME, session_service=session_service)


# ============================================================
# MAIN
# ============================================================

async def main():
    print("=" * 60)
    print("Parallel Fan-Out/Gather Pattern")
    print("=" * 60)

    sid = "session_fanout"
    input_text = (
        "Tesla reported record quarterly earnings, with revenue up 20% year-over-year. "
        "However, the company warned about increasing competition in the EV market and "
        "potential supply chain disruptions. CEO Elon Musk announced plans for a new "
        "affordable model targeting the mass market, expected to launch in 2026. "
        "Analysts remain divided, with some praising the growth trajectory while others "
        "express concern about margin compression."
    )

    await session_service.create_session(
        app_name=APP_NAME, user_id=USER_ID, session_id=sid,
        state={"input_text": input_text},
    )

    print(f"\nInput Text:\n  {input_text}\n")

    content = types.Content(role='user', parts=[types.Part(text="Analyze this text")])

    async for event in runner.run_async(user_id=USER_ID, session_id=sid, new_message=content):
        if event.content and event.content.parts and event.content.parts[0].text:
            author = event.author or "Agent"
            text = event.content.parts[0].text.strip()
            if text:
                print(f"  [{author}]: {text[:250]}{'...' if len(text) > 250 else ''}")

    session = await session_service.get_session(app_name=APP_NAME, user_id=USER_ID, session_id=sid)
    print("\n--- Session State Keys ---")
    for key in ["sentiment_result", "keyword_result", "summary_result", "final_report"]:
        val = session.state.get(key, "N/A")
        print(f"  [{key}]: {str(val)[:200]}{'...' if len(str(val)) > 200 else ''}")
    print("-" * 60)


if __name__ == "__main__":
    asyncio.run(main())
