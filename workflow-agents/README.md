# Workflow Agents

Three ADK workflow agent patterns demonstrating deterministic orchestration of sub-agents.

## Prerequisites

1. Activate the virtual environment from the project root:
   ```bash
   cd /home/ishmeetm/adk_patterns
   source .venv/bin/activate
   ```

2. Ensure your GCP credentials are configured (each agent has a `.env` with Vertex AI settings).

## Agents

### 1. Sequential Agent — Code Development Pipeline

Runs three LLM agents in strict order: **CodeWriter → CodeReviewer → CodeRefactorer**.
Data flows between agents via `output_key` stored in session state.

**Run with ADK web UI:**
```bash
cd workflow-agents/sequential_agent
adk web .
```

**Run as a script:**
```bash
cd workflow-agents/sequential_agent
python -c "
import asyncio
from dotenv import load_dotenv
load_dotenv()
from agent import root_agent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

async def main():
    svc = InMemorySessionService()
    runner = Runner(agent=root_agent, app_name='test', session_service=svc)
    await svc.create_session(app_name='test', user_id='u1', session_id='s1')
    msg = types.Content(role='user', parts=[types.Part(text='Write a Python function to check if a number is prime')])
    async for event in runner.run_async(user_id='u1', session_id='s1', new_message=msg):
        if event.content and event.content.parts and event.content.parts[0].text:
            print(f'[{event.author}]: {event.content.parts[0].text[:300]}')
    session = await svc.get_session(app_name='test', user_id='u1', session_id='s1')
    print('State keys:', list(session.state.keys()))

asyncio.run(main())
"
```

**Expected output:** Three sequential responses from `CodeWriterAgent`, `CodeReviewerAgent`, and `CodeRefactorerAgent`. Session state will contain keys: `generated_code`, `review_comments`, `refactored_code`.

---

### 2. Loop Agent — Iterative Document Improvement

Runs an initial writer, then loops **Critic → Refiner** until completion criteria are met or `max_iterations=5` is reached. The refiner calls `exit_loop` when the critic approves.

**Run with ADK web UI:**
```bash
cd workflow-agents/loop_agent
adk web .
```

**Run as a script:**
```bash
cd workflow-agents/loop_agent
python -c "
import asyncio
from dotenv import load_dotenv
load_dotenv()
from agent import root_agent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

async def main():
    svc = InMemorySessionService()
    runner = Runner(agent=root_agent, app_name='test', session_service=svc)
    await svc.create_session(app_name='test', user_id='u1', session_id='s1')
    msg = types.Content(role='user', parts=[types.Part(text='Write a short story about a robot developing unexpected emotions')])
    async for event in runner.run_async(user_id='u1', session_id='s1', new_message=msg):
        if event.content and event.content.parts and event.content.parts[0].text:
            print(f'[{event.author}]: {event.content.parts[0].text[:200]}')
    session = await svc.get_session(app_name='test', user_id='u1', session_id='s1')
    print('Final document:', session.state.get('current_document', 'N/A')[:500])

asyncio.run(main())
"
```

**Expected output:** `InitialWriterAgent` produces a draft, then `CriticAgent` and `RefinerAgent` iterate. When all criteria are met, you'll see `[Tool Call] exit_loop triggered`. Session state contains `current_document` and `criticism`.

---

### 3. Parallel Agent — Parallel Web Research

Runs three researcher agents **concurrently** (renewable energy, EVs, carbon capture), then a `SynthesisAgent` merges results into a structured report.

**Run with ADK web UI:**
```bash
cd workflow-agents/parallel_agent
adk web .
```

**Run as a script:**
```bash
cd workflow-agents/parallel_agent
python -c "
import asyncio
from dotenv import load_dotenv
load_dotenv()
from agent import root_agent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

async def main():
    svc = InMemorySessionService()
    runner = Runner(agent=root_agent, app_name='test', session_service=svc)
    await svc.create_session(app_name='test', user_id='u1', session_id='s1')
    msg = types.Content(role='user', parts=[types.Part(text='Research sustainable technology advancements')])
    async for event in runner.run_async(user_id='u1', session_id='s1', new_message=msg):
        if event.content and event.content.parts and event.content.parts[0].text:
            print(f'[{event.author}]: {event.content.parts[0].text[:200]}')
    session = await svc.get_session(app_name='test', user_id='u1', session_id='s1')
    print('State keys:', list(session.state.keys()))

asyncio.run(main())
"
```

**Expected output:** Three researcher responses arrive (order may vary since they run in parallel), followed by a structured synthesis report from `SynthesisAgent`. Session state contains `renewable_energy_result`, `ev_technology_result`, `carbon_capture_result`.
