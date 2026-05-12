# Multi-Agent Systems

Demonstrates **all** multi-agent patterns from the [ADK Multi-Agent docs](https://adk.dev/agents/multi-agents/), covering:

1. **ADK Primitives** — Agent hierarchy, workflow orchestrators, interaction mechanisms
2. **Common Multi-Agent Patterns** — All 7 design patterns + combining patterns

## Files

| File | Patterns Covered |
|------|-----------------|
| `agent.py` | Shared Session State, LLM-Driven Delegation, AgentTool (Explicit Invocation) |
| `review_critique_agent.py` | Review/Critique (Generator-Critic), Iterative Refinement |
| `parallel_fanout_agent.py` | Parallel Fan-Out/Gather |
| `hierarchical_agent.py` | Hierarchical Task Decomposition |
| `human_in_the_loop_agent.py` | Human-in-the-Loop (Simulated Approval + LongRunningFunctionTool) |

## Prerequisites

1. Activate the virtual environment from the project root:
   ```bash
   cd /home/ishmeetm/adk_patterns
   source .venv/bin/activate
   ```

2. GCP credentials configured via `.env`.

---

## Section 1: ADK Primitives for Agent Composition

These demos cover the three foundational primitives described in the docs.

### 1.1 Agent Hierarchy (Parent/Sub-Agents)

Demonstrated across all files. Every multi-agent setup uses `sub_agents` to establish parent-child relationships. The framework auto-sets `parent_agent` on each child.

### 1.2 Workflow Agents as Orchestrators

| Orchestrator | Demo | File |
|-------------|------|------|
| `SequentialAgent` | Demo 1 (pipeline), Demo 4 (review), Demo 7 (approval) | `agent.py`, `review_critique_agent.py`, `human_in_the_loop_agent.py` |
| `ParallelAgent` | Demo 6 (fan-out) | `parallel_fanout_agent.py` |
| `LoopAgent` | Demo 5 (iterative refinement) | `review_critique_agent.py` |

### 1.3 Interaction & Communication Mechanisms

| Mechanism | Demo | File |
|-----------|------|------|
| **Shared Session State** (`output_key` + `{var}` templating) | Demo 1 | `agent.py` |
| **LLM-Driven Delegation** (`transfer_to_agent`) | Demo 2 | `agent.py` |
| **Explicit Invocation** (`AgentTool`) | Demo 3, Demo 9 | `agent.py`, `hierarchical_agent.py` |

---

## Section 2: Common Multi-Agent Patterns

### Demo 1: Coordinator/Dispatcher Pattern + Sequential Pipeline

**Coordinator/Dispatcher** (Demo 2): A `TravelCoordinator` agent dynamically routes requests to specialist sub-agents using `transfer_to_agent`:

```
TravelCoordinator
  ├── BookingAgent    — flight/hotel bookings
  ├── FAQAgent        — travel policies, baggage, loyalty
  └── ComplaintAgent  — service issues, complaints
```

**Sequential Pipeline** (Demo 1): Three agents in a `SequentialAgent` pipeline communicate via `output_key` and state templating:

```
CapitalFinder  →  CityDetailer  →  TravelAdvisor
 (output_key:      (reads {capital_city},    (reads {capital_city}
  capital_city)     output_key: city_details)  and {city_details})
```

### Demo 3: AgentTool (Explicit Invocation)

A `FactCheckedWriter` agent calls a `FactChecker` agent wrapped as an `AgentTool`:

```
FactCheckedWriter
  └── tools: [FactChecker (AgentTool)]
```

#### Run Demos 1-3

```bash
cd multi_agents_systems
python agent.py
```

#### Run with ADK Web UI

Uses the `TravelCoordinator` (Demo 2) as `root_agent` for interactive testing:

```bash
cd multi_agents_systems
adk web .
```

Try queries like:
- "Book a flight from NYC to Tokyo" (routes to BookingAgent)
- "What's the cancellation policy?" (routes to FAQAgent)
- "My luggage was lost!" (routes to ComplaintAgent)

#### Run Individual Demos

**Demo 1 — Shared Session State / Sequential Pipeline:**
```bash
cd multi_agents_systems
python -c "
import asyncio
from dotenv import load_dotenv
load_dotenv()
from agent import runners, session_service, call_agent, APP_NAME, USER_ID

async def main():
    await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id='s1')
    await call_agent(runners['shared_state'], 's1', 'Tell me about France', label='SharedState')
    session = await session_service.get_session(app_name=APP_NAME, user_id=USER_ID, session_id='s1')
    for k in ['capital_city', 'city_details', 'travel_tip']:
        print(f'{k}: {session.state.get(k, \"N/A\")[:200]}')

asyncio.run(main())
"
```

**Demo 2 — Coordinator/Dispatcher (LLM-Driven Delegation):**
```bash
cd multi_agents_systems
python -c "
import asyncio
from dotenv import load_dotenv
load_dotenv()
from agent import runners, session_service, call_agent, APP_NAME, USER_ID

async def main():
    await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id='s2')
    await call_agent(runners['delegation'], 's2', 'I want to book a hotel in Paris for 3 nights', label='Booking')

asyncio.run(main())
"
```

**Demo 3 — AgentTool (Explicit Invocation):**
```bash
cd multi_agents_systems
python -c "
import asyncio
from dotenv import load_dotenv
load_dotenv()
from agent import runners, session_service, call_agent, APP_NAME, USER_ID

async def main():
    await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id='s3')
    await call_agent(runners['agent_tool'], 's3', 'Write a short paragraph about the Great Wall of China', label='AgentTool')

asyncio.run(main())
"
```

---

### Demo 4: Review/Critique Pattern (Generator-Critic)

A `SequentialAgent` pipeline where a draft is written, fact-checked, and revised:

```
DraftWriter  →  FactChecker  →  Reviser
(output_key:    (reads {draft_text},    (reads {draft_text} and
 draft_text)    output_key:              {review_feedback},
                 review_feedback)         output_key: final_text)
```

### Demo 5: Iterative Refinement Pattern (LoopAgent)

A `LoopAgent` that iteratively refines code until quality checks pass:

```
┌─────────────────────────────────────────────┐
│  LoopAgent (max 3 iterations)               │
│                                             │
│  CodeRefiner → QualityChecker →             │
│  FeedbackExtractor → StopChecker            │
│                                             │
│  StopChecker escalates if quality == "pass" │
└─────────────────────────────────────────────┘
```

#### Run Demos 4-5

```bash
cd multi_agents_systems
python review_critique_agent.py
```

#### Run Individual Demos

**Demo 4 — Generator-Critic:**
```bash
cd multi_agents_systems
python -c "
import asyncio
from dotenv import load_dotenv
load_dotenv()
from review_critique_agent import runners, session_service, call_agent, APP_NAME, USER_ID

async def main():
    await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id='s4')
    await call_agent(runners['review'], 's4', 'Write about the Apollo 11 moon landing', label='Review')
    session = await session_service.get_session(app_name=APP_NAME, user_id=USER_ID, session_id='s4')
    for k in ['draft_text', 'review_feedback', 'final_text']:
        print(f'{k}: {session.state.get(k, \"N/A\")[:200]}')

asyncio.run(main())
"
```

**Demo 5 — Iterative Refinement:**
```bash
cd multi_agents_systems
python -c "
import asyncio
from dotenv import load_dotenv
load_dotenv()
from review_critique_agent import runners, session_service, call_agent, APP_NAME, USER_ID

async def main():
    await session_service.create_session(
        app_name=APP_NAME, user_id=USER_ID, session_id='s5',
        state={
            'requirements': 'Write a Python function called is_palindrome that checks if a string is a palindrome. Ignore case and non-alphanumeric characters. Include docstring and type hints.',
            'current_code': '',
            'quality_feedback': '',
        },
    )
    await call_agent(runners['iterative'], 's5', 'Generate code meeting the requirements', label='Iterative')
    session = await session_service.get_session(app_name=APP_NAME, user_id=USER_ID, session_id='s5')
    print('Final code:', session.state.get('current_code', 'N/A')[:500])
    print('Quality:', session.state.get('quality_status', 'N/A')[:100])

asyncio.run(main())
"
```

---

### Demo 6: Parallel Fan-Out/Gather Pattern

Three analysis agents run in parallel via `ParallelAgent` (Fan-Out), then a `Synthesizer` combines all results (Gather):

```
ParallelAgent (Fan-Out):
  ├── SentimentAnalyzer  → state['sentiment_result']
  ├── KeywordExtractor   → state['keyword_result']
  └── SummaryWriter      → state['summary_result']

SequentialAgent (Gather):
  → ParallelAgent → Synthesizer (reads all three state keys)
```

#### Run Demo 6

```bash
cd multi_agents_systems
python parallel_fanout_agent.py
```

#### Run Individually
```bash
cd multi_agents_systems
python -c "
import asyncio
from dotenv import load_dotenv
load_dotenv()
from parallel_fanout_agent import runner, session_service, APP_NAME, USER_ID
from google.genai import types

async def main():
    sid = 'test_fanout'
    await session_service.create_session(
        app_name=APP_NAME, user_id=USER_ID, session_id=sid,
        state={'input_text': 'The new iPhone 16 features a faster chip and improved cameras, but costs \$100 more than its predecessor.'},
    )
    content = types.Content(role='user', parts=[types.Part(text='Analyze this text')])
    async for event in runner.run_async(user_id=USER_ID, session_id=sid, new_message=content):
        if event.content and event.content.parts and event.content.parts[0].text:
            print(f'[{event.author}]: {event.content.parts[0].text.strip()[:200]}')
    session = await session_service.get_session(app_name=APP_NAME, user_id=USER_ID, session_id=sid)
    for k in ['sentiment_result', 'keyword_result', 'summary_result', 'final_report']:
        print(f'{k}: {session.state.get(k, \"N/A\")[:200]}')

asyncio.run(main())
"
```

---

### Demo 7-8: Human-in-the-Loop Pattern

#### Demo 7: Simulated Human Approval (FunctionTool)

An expense approval workflow using `SequentialAgent` with a custom tool that simulates human approval decisions:

```
PrepareExpense  →  RequestApproval  →  ProcessDecision
(extracts           (calls mock           (generates formal
 details)           approval tool)         response)
```

Three scenarios tested:
- **Small expense** ($250): auto-approved
- **Large expense** ($15,000): rejected
- **Mid-range expense** ($2,500): approved with conditions

#### Demo 8: LongRunningFunctionTool (Deployment Gate)

Demonstrates ADK's `LongRunningFunctionTool` for async human input. The tool returns `None` to pause execution, signaling the framework that the operation is pending. A UI or client sends back the human's response as a `FunctionResponse`.

```
User request → DeploymentGatekeeper
                 └── get_deployment_approval (LongRunningFunctionTool)
                       └── Returns None → [PENDING]
                              └── Human sends FunctionResponse → Agent continues
```

#### Run Demos 7-8

```bash
cd multi_agents_systems
python human_in_the_loop_agent.py
```

#### Run Individual Demos

**Demo 7 — Simulated Approval:**
```bash
cd multi_agents_systems
python -c "
import asyncio
from dotenv import load_dotenv
load_dotenv()
from human_in_the_loop_agent import runners, session_service, call_agent, APP_NAME, USER_ID

async def main():
    await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id='s7')
    await call_agent(runners['approval'], 's7', 'Sarah needs \$800 for a software license renewal', label='Approval')
    session = await session_service.get_session(app_name=APP_NAME, user_id=USER_ID, session_id='s7')
    for k in ['expense_details', 'approval_decision', 'final_response']:
        print(f'{k}: {session.state.get(k, \"N/A\")[:200]}')

asyncio.run(main())
"
```

**Demo 8 — LongRunningFunctionTool (Deployment Gate):**
```bash
cd multi_agents_systems
python -c "
import asyncio, json
from dotenv import load_dotenv
load_dotenv()
from human_in_the_loop_agent import runners, session_service, APP_NAME, USER_ID
from google.genai import types

async def main():
    sid = 's8'
    await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id=sid)
    msg = types.Content(role='user', parts=[types.Part(text='Deploy auth-service v1.0.0 to staging')])
    function_call_id = None
    async for event in runners['deployment'].run_async(user_id=USER_ID, session_id=sid, new_message=msg):
        if event.content and event.content.parts:
            for part in event.content.parts:
                if part.function_call:
                    function_call_id = part.function_call.id
                    print(f'[TOOL CALL] {part.function_call.name}')
        if event.long_running_tool_ids:
            print(f'[PENDING] Tool IDs: {event.long_running_tool_ids}')
    if function_call_id:
        print('Sending human approval...')
        resp = types.Content(role='user', parts=[types.Part(function_response=types.FunctionResponse(
            id=function_call_id, name='get_deployment_approval',
            response={'result': {'decision': 'approved', 'approver': 'DevOps Lead'}},
        ))])
        async for event in runners['deployment'].run_async(user_id=USER_ID, session_id=sid, new_message=resp):
            if event.content and event.content.parts:
                for part in event.content.parts:
                    if part.text and part.text.strip():
                        print(f'[{event.author}]: {part.text.strip()[:300]}')

asyncio.run(main())
"
```

---

### Demo 9: Hierarchical Task Decomposition

A multi-level tree of agents where higher-level agents break down complex goals and delegate sub-tasks to lower-level agents via `AgentTool`. Results flow back up the hierarchy.

```
ReportWriter (Level 2)
  └── ResearchAssistant (Level 1) [AgentTool]
        ├── WebResearcher (Level 0) [AgentTool + google_search]
        └── Summarizer (Level 0) [AgentTool]
```

#### Run Demo 9

```bash
cd multi_agents_systems
python hierarchical_agent.py
```

#### Run Individually
```bash
cd multi_agents_systems
python -c "
import asyncio
from dotenv import load_dotenv
load_dotenv()
from hierarchical_agent import runner, session_service, call_agent, APP_NAME, USER_ID

async def main():
    await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id='s9')
    await call_agent(runner, 's9', 'Write a brief report on AI in healthcare, covering diagnosis, drug discovery, and patient care.', label='Hierarchical')

asyncio.run(main())
"
```

---

## Run All Demos

```bash
cd multi_agents_systems

# Demos 1-3: Interaction patterns
python agent.py

# Demos 4-5: Review/Critique + Iterative Refinement
python review_critique_agent.py

# Demo 6: Parallel Fan-Out/Gather
python parallel_fanout_agent.py

# Demos 7-8: Human-in-the-Loop
python human_in_the_loop_agent.py

# Demo 9: Hierarchical Task Decomposition
python hierarchical_agent.py
```

---

## Expected Output

**Demo 1:** Three sequential agent responses, session state populated with `capital_city`, `city_details`, `travel_tip`.

**Demo 2:** Coordinator greets user, transfers to the appropriate specialist agent which handles the request directly.

**Demo 3:** Writer produces content, calls FactChecker tool mid-flow, presents verified final paragraph.

**Demo 4:** `DraftWriter` writes a paragraph, `FactChecker` reviews each claim, `Reviser` outputs final corrected text.

**Demo 5:** `CodeRefiner` generates code, `QualityChecker` evaluates it. Loop exits early if quality passes, otherwise refines up to 3 iterations.

**Demo 6:** Three analysis agents run concurrently, then `Synthesizer` produces a combined report. State: `sentiment_result`, `keyword_result`, `summary_result`, `final_report`.

**Demo 7:** `PrepareExpense` extracts details, `RequestApproval` calls the mock approval tool, `ProcessDecision` generates a formal response. Decisions vary by amount.

**Demo 8:** `DeploymentGatekeeper` calls `get_deployment_approval` which returns `None` (pending). The script simulates sending back a human `FunctionResponse`, and the agent continues.

**Demo 9:** `ReportWriter` decomposes the topic into subtopics, calls `ResearchAssistant` for each, which in turn calls `WebResearcher` and `Summarizer`. Results flow back up to produce a structured report.

---

## Complete Pattern Coverage

### ADK Primitives (Section 1 of docs)

| Primitive | Coverage |
|-----------|----------|
| Agent Hierarchy (`sub_agents`, `parent_agent`) | All demos |
| `SequentialAgent` | Demos 1, 4, 6, 7 |
| `ParallelAgent` | Demo 6 |
| `LoopAgent` | Demo 5 |
| Shared Session State (`output_key`, `{var}`) | Demos 1, 4, 5, 6 |
| LLM-Driven Delegation (`transfer_to_agent`) | Demo 2 |
| Explicit Invocation (`AgentTool`) | Demos 3, 9 |

### Common Multi-Agent Patterns (Section 2 of docs)

| # | Pattern | Demo | File |
|---|---------|------|------|
| 1 | Coordinator/Dispatcher | Demo 2 | `agent.py` |
| 2 | Sequential Pipeline | Demo 1 | `agent.py` |
| 3 | Parallel Fan-Out/Gather | Demo 6 | `parallel_fanout_agent.py` |
| 4 | Hierarchical Task Decomposition | Demo 9 | `hierarchical_agent.py` |
| 5 | Review/Critique (Generator-Critic) | Demo 4 | `review_critique_agent.py` |
| 6 | Iterative Refinement | Demo 5 | `review_critique_agent.py` |
| 7 | Human-in-the-Loop | Demos 7-8 | `human_in_the_loop_agent.py` |

> **Combining Patterns:** The docs note that these patterns can be mixed and matched. Several demos already combine patterns — e.g., Demo 6 combines `ParallelAgent` + `SequentialAgent`, Demo 9 nests multiple `AgentTool` levels, and Demo 5 uses `LoopAgent` + custom `BaseAgent` with `escalate`.
