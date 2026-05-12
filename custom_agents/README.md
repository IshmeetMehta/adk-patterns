# Custom Agent — StoryFlowAgent

Demonstrates building a custom agent by inheriting from `BaseAgent` and implementing `_run_async_impl` with custom orchestration logic, based on the [ADK Custom Agents docs](https://adk.dev/agents/custom-agents/).

## Why Custom?

Standard workflow agents (Sequential, Loop, Parallel) don't support **conditional branching** based on a sub-agent's output. This custom agent adds an `if/else` branch: if the tone check returns "negative", the story is regenerated from scratch.

## Workflow

```
StoryGenerator  ->  CriticReviserLoop (max 2 iterations)  ->  PostProcessing (Grammar + Tone)
                                                                         |
                                                                   tone == "negative"?
                                                                    /           \
                                                                 YES            NO
                                                                  |              |
                                                          Regenerate story    Keep story
```

## Sub-Agents

| Agent | Role | State Key |
|-------|------|-----------|
| `StoryGenerator` | Writes initial story from topic | `current_story` |
| `Critic` | Critiques the current draft | `criticism` |
| `Reviser` | Revises story based on criticism | `current_story` (overwrites) |
| `GrammarCheck` | Checks grammar | `grammar_suggestions` |
| `ToneCheck` | Analyzes tone (positive/negative/neutral) | `tone_check_result` |

## Prerequisites

1. Activate the virtual environment from the project root:
   ```bash
   cd /home/ishmeetm/adk_patterns
   source .venv/bin/activate
   ```

2. GCP credentials must be configured. The `.env` file contains:
   ```
   GOOGLE_GENAI_USE_VERTEXAI=TRUE
   GOOGLE_CLOUD_PROJECT=my-project-4-386519
   GOOGLE_CLOUD_LOCATION=us-central1
   ```

## Run

### As a standalone script

Runs the full workflow with topic "a lonely robot finding a friend in a junkyard":

```bash
cd custom_agents
python agent.py
```

### With ADK web UI

```bash
cd custom_agents
adk web .
```

### Custom topic via script

```bash
cd custom_agents
python -c "
import asyncio
from dotenv import load_dotenv
load_dotenv()
from agent import story_flow_agent, APP_NAME
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

async def main():
    svc = InMemorySessionService()
    runner = Runner(agent=story_flow_agent, app_name=APP_NAME, session_service=svc)
    await svc.create_session(
        app_name=APP_NAME, user_id='u1', session_id='s1',
        state={'topic': 'a detective cat solving mysteries in a library'}
    )
    msg = types.Content(role='user', parts=[types.Part(text='Generate a story about the preset topic.')])
    async for event in runner.run_async(user_id='u1', session_id='s1', new_message=msg):
        if event.is_final_response() and event.content and event.content.parts:
            print(f'[{event.author}]:', event.content.parts[0].text[:300])
    session = await svc.get_session(app_name=APP_NAME, user_id='u1', session_id='s1')
    print('Tone:', session.state.get('tone_check_result'))
    print('Grammar:', session.state.get('grammar_suggestions', '')[:200])

asyncio.run(main())
"
```

## Expected Output

The agent logs each step:

```
[StoryFlowAgent] Starting story generation workflow.
[StoryFlowAgent] Running StoryGenerator...
[StoryFlowAgent] Story generated (632 chars)
[StoryFlowAgent] Running CriticReviserLoop...
[StoryFlowAgent] Story revised (2691 chars)
[StoryFlowAgent] Running PostProcessing...
[StoryFlowAgent] Tone check result: 'positive'
[StoryFlowAgent] Tone is acceptable. Keeping current story.
[StoryFlowAgent] Workflow finished.
```

Final session state contains: `current_story`, `criticism`, `grammar_suggestions`, `tone_check_result`.

If the tone is "negative", you'll see an additional `Regenerating story...` step.
