"""Hierarchical Task Decomposition Pattern

From https://adk.dev/agents/multi-agents/#hierarchical-task-decomposition

A multi-level tree of agents where higher-level agents break down complex
goals and delegate sub-tasks to lower-level agents via AgentTool.

  ReportWriter (high-level)
    └── tools: [ResearchAssistant (AgentTool)]
                  └── tools: [WebResearcher (AgentTool),
                              Summarizer (AgentTool)]

Results flow back up the hierarchy: WebResearcher/Summarizer -> ResearchAssistant -> ReportWriter.
"""

import json
import asyncio

from dotenv import load_dotenv
load_dotenv()

from google.adk.agents import LlmAgent
from google.adk.tools.agent_tool import AgentTool
from google.adk.tools import FunctionTool, google_search
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

APP_NAME = "hierarchical_app"
USER_ID = "user_1"
GEMINI_MODEL = "gemini-2.5-flash"


# ============================================================
# LEVEL 0 (Leaf): Low-level specialist agents
# ============================================================

web_researcher = LlmAgent(
    name="WebResearcher",
    model=GEMINI_MODEL,
    instruction="""You are a web research specialist. When given a research query,
use the google_search tool to find relevant information. Return a concise
list of 3-5 key facts you found, with sources where possible.

Format your response as:
- Fact 1 (source)
- Fact 2 (source)
- Fact 3 (source)
...""",
    description="Searches the web for facts on a given topic and returns key findings.",
    tools=[google_search],
)

summarizer = LlmAgent(
    name="Summarizer",
    model=GEMINI_MODEL,
    instruction="""You are a summarization specialist. When given raw research notes
or text, distill it into a clear, well-organized summary.

Rules:
- Keep the summary to 3-4 sentences
- Preserve the most important facts and figures
- Use clear, professional language""",
    description="Takes raw research notes or text and produces a concise summary.",
)


# ============================================================
# LEVEL 1 (Mid): Research assistant using leaf agents as tools
# ============================================================

research_assistant = LlmAgent(
    name="ResearchAssistant",
    model=GEMINI_MODEL,
    instruction="""You are a research assistant. When given a research topic:

1. Use the WebResearcher tool to gather facts about the topic
2. Use the Summarizer tool to create a clean summary of your findings

Always use both tools in sequence: research first, then summarize.
Return the final summary to your caller.""",
    description="Finds and summarizes information on a topic using web research and summarization.",
    tools=[
        AgentTool(agent=web_researcher),
        AgentTool(agent=summarizer),
    ],
)


# ============================================================
# LEVEL 2 (Root): Report writer delegating to research assistant
# ============================================================

root_agent = LlmAgent(
    name="ReportWriter",
    model=GEMINI_MODEL,
    instruction="""You are a report writer. When asked to write a report on a topic:

1. Break the topic into 2-3 key subtopics that need research
2. For each subtopic, call the ResearchAssistant tool to gather information
3. Combine all research results into a well-structured report

Report format:
# [Report Title]

## [Subtopic 1]
[Research findings]

## [Subtopic 2]
[Research findings]

## Conclusion
[Brief synthesis of all findings]

Always call ResearchAssistant for each subtopic before writing the report.""",
    description="Writes structured reports by decomposing topics and delegating research.",
    tools=[AgentTool(agent=research_assistant)],
)


# ============================================================
# SESSION & RUNNER
# ============================================================

session_service = InMemorySessionService()
runner = Runner(agent=root_agent, app_name=APP_NAME, session_service=session_service)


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
                if part.function_call:
                    print(f"  [TOOL CALL] {event.author} -> {part.function_call.name}")
                if part.text and part.text.strip():
                    author = event.author or "Agent"
                    if event.is_final_response():
                        final_response = part.text.strip()
                    else:
                        print(f"  [{author}]: {part.text.strip()[:150]}...")

    print(f"\n<<< Final Report:\n{final_response[:1000]}{'...' if len(final_response) > 1000 else ''}")
    return final_response


# ============================================================
# MAIN
# ============================================================

async def main():
    print("=" * 60)
    print("Hierarchical Task Decomposition Pattern")
    print("=" * 60)
    print("Agent Hierarchy:")
    print("  ReportWriter (Level 2)")
    print("    └── ResearchAssistant (Level 1) [AgentTool]")
    print("          ├── WebResearcher (Level 0) [AgentTool]")
    print("          └── Summarizer (Level 0) [AgentTool]")
    print("=" * 60)

    sid = "session_hierarchical"
    await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id=sid)

    await call_agent(
        runner, sid,
        "Write a brief report on renewable energy trends in 2025, covering solar, wind, and battery storage.",
        label="Hierarchical",
    )

    print("-" * 60)


if __name__ == "__main__":
    asyncio.run(main())
