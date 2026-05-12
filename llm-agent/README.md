# LLM Agent — ADK Feature Showcase

Demonstrates all major `LlmAgent` features from the [ADK docs](https://adk.dev/agents/llm-agents/) in a single file with 7 self-contained demos.

## Prerequisites

1. Activate the virtual environment from the project root:
   ```bash
   cd /home/ishmeetm/adk_patterns
   source .venv/bin/activate
   ```

2. Ensure your GCP credentials are configured. The `.env` file contains:
   ```
   GOOGLE_GENAI_USE_VERTEXAI=TRUE
   GOOGLE_CLOUD_PROJECT=my-project-4-386519
   GOOGLE_CLOUD_LOCATION=us-central1
   ```

## Demos

| Demo | Feature | Agent Name | Key Config |
|------|---------|------------|------------|
| 1 | Tool use + input_schema + output_key | `capital_agent_tool` | `tools=[get_capital_city]`, `input_schema=CountryInput` |
| 2 | Structured output (multi-field) | `structured_info_agent` | `output_schema=CapitalInfoOutput`, no tools |
| 2b | Simple structured output | `structured_capital_agent` | `output_schema=CapitalOutput`, `output_key="found_capital"` |
| 3 | Managing context (stateless) | `stateless_translate_agent` | `include_contents="none"` |
| 4 | BuiltInPlanner (Gemini thinking) | `planner_builtin_agent` | `BuiltInPlanner(thinking_budget=1024)` |
| 5 | PlanReActPlanner | `planner_react_agent` | `PlanReActPlanner()` |
| 6 | Code Execution | `code_exec_agent` | `BuiltInCodeExecutor()` |

## Run All Demos

Runs all 7 demos sequentially and prints results:

```bash
cd llm-agent
python agent.py
```

## Run Individual Demos

You can test a specific agent in isolation:

### Demo 1 — Tool Agent
```bash
cd llm-agent
python -c "
import asyncio
from dotenv import load_dotenv
load_dotenv()
from agent import capital_agent_with_tool, session_service, runners, USER_ID, SESSION_ID_TOOL, APP_NAME
from google.genai import types

async def main():
    await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id=SESSION_ID_TOOL)
    msg = types.Content(role='user', parts=[types.Part(text='{\"country\": \"France\"}')])
    async for event in runners['tool'].run_async(user_id=USER_ID, session_id=SESSION_ID_TOOL, new_message=msg):
        if event.is_final_response() and event.content and event.content.parts:
            print('Response:', event.content.parts[0].text)
    session = await session_service.get_session(app_name=APP_NAME, user_id=USER_ID, session_id=SESSION_ID_TOOL)
    print('State:', session.state.get('capital_tool_result'))

asyncio.run(main())
"
```

### Demo 2 — Structured Output (output_schema)
```bash
cd llm-agent
python -c "
import asyncio
from dotenv import load_dotenv
load_dotenv()
from agent import structured_info_agent, session_service, runners, USER_ID, SESSION_ID_SCHEMA, APP_NAME
from google.genai import types

async def main():
    await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id=SESSION_ID_SCHEMA)
    msg = types.Content(role='user', parts=[types.Part(text='{\"country\": \"Japan\"}')])
    async for event in runners['schema'].run_async(user_id=USER_ID, session_id=SESSION_ID_SCHEMA, new_message=msg):
        if event.is_final_response() and event.content and event.content.parts:
            print('Response:', event.content.parts[0].text)

asyncio.run(main())
"
```

### Demo 3 — Stateless Agent (include_contents='none')
```bash
cd llm-agent
python -c "
import asyncio
from dotenv import load_dotenv
load_dotenv()
from agent import stateless_translate_agent, session_service, runners, USER_ID, SESSION_ID_CONTEXT, APP_NAME
from google.genai import types

async def main():
    await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id=SESSION_ID_CONTEXT)
    msg = types.Content(role='user', parts=[types.Part(text='The weather is beautiful today.')])
    async for event in runners['context'].run_async(user_id=USER_ID, session_id=SESSION_ID_CONTEXT, new_message=msg):
        if event.is_final_response() and event.content and event.content.parts:
            print('Response:', event.content.parts[0].text)

asyncio.run(main())
"
```

### Demo 4 — BuiltInPlanner
```bash
cd llm-agent
python -c "
import asyncio
from dotenv import load_dotenv
load_dotenv()
from agent import planner_builtin_agent, session_service, runners, USER_ID, SESSION_ID_PLANNER_BUILTIN, APP_NAME
from google.genai import types

async def main():
    await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id=SESSION_ID_PLANNER_BUILTIN)
    msg = types.Content(role='user', parts=[types.Part(text='What is the weather and current time in New York?')])
    async for event in runners['planner_builtin'].run_async(user_id=USER_ID, session_id=SESSION_ID_PLANNER_BUILTIN, new_message=msg):
        if event.content and event.content.parts:
            for part in event.content.parts:
                if hasattr(part, 'thought') and part.thought:
                    print('[Thinking]:', part.text[:150])
        if event.is_final_response() and event.content and event.content.parts:
            print('Response:', event.content.parts[0].text)

asyncio.run(main())
"
```

### Demo 5 — PlanReActPlanner
```bash
cd llm-agent
python -c "
import asyncio
from dotenv import load_dotenv
load_dotenv()
from agent import planner_react_agent, session_service, runners, USER_ID, SESSION_ID_PLANNER_REACT, APP_NAME
from google.genai import types

async def main():
    await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id=SESSION_ID_PLANNER_REACT)
    msg = types.Content(role='user', parts=[types.Part(text='What is the weather and current time in Paris?')])
    async for event in runners['planner_react'].run_async(user_id=USER_ID, session_id=SESSION_ID_PLANNER_REACT, new_message=msg):
        if event.is_final_response() and event.content and event.content.parts:
            print('Response:', event.content.parts[0].text)

asyncio.run(main())
"
```

### Demo 6 — Code Execution
```bash
cd llm-agent
python -c "
import asyncio
from dotenv import load_dotenv
load_dotenv()
from agent import code_exec_agent, session_service, runners, USER_ID, SESSION_ID_CODE_EXEC, APP_NAME
from google.genai import types

async def main():
    await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id=SESSION_ID_CODE_EXEC)
    msg = types.Content(role='user', parts=[types.Part(text='What is 10 factorial?')])
    async for event in runners['code_exec'].run_async(user_id=USER_ID, session_id=SESSION_ID_CODE_EXEC, new_message=msg):
        if event.content and event.content.parts:
            for part in event.content.parts:
                if hasattr(part, 'executable_code') and part.executable_code:
                    print('[Code]:', part.executable_code.code.strip())
                elif hasattr(part, 'code_execution_result') and part.code_execution_result:
                    print('[Result]:', part.code_execution_result.output.strip())

asyncio.run(main())
"
```

## Run with ADK Web UI

You can also test any agent interactively via the ADK web interface:

```bash
cd llm-agent
adk web .
```

This starts a local web server where you can chat with the agents and inspect traces.
