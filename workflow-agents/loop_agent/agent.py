"""Loop Agent: Iterative Document Improvement

Demonstrates LoopAgent executing sub-agents in a loop:
  1. InitialWriterAgent - writes a basic first draft (runs once, before the loop)
  2. CriticAgent - critiques the current draft against completion criteria
  3. RefinerAgent - refines the draft based on critique, or calls exit_loop to stop

Uses SequentialAgent to orchestrate: InitialWriter -> LoopAgent(Critic, Refiner)
The loop terminates when criteria are met (via exit_loop tool) or after max_iterations.
"""

from dotenv import load_dotenv
load_dotenv()

from google.adk.agents import LoopAgent, LlmAgent, SequentialAgent
from google.adk.tools.tool_context import ToolContext
from google.adk.agents.callback_context import CallbackContext

GEMINI_MODEL = "gemini-2.5-flash"

STATE_CURRENT_DOC = "current_document"
STATE_CRITICISM = "criticism"
COMPLETION_PHRASE = "No major issues found."


# --- Tool Definition ---
def exit_loop(tool_context: ToolContext):
    """Call this function ONLY when the critique indicates no further changes are needed, signaling the iterative process should end."""
    print(f"  [Tool Call] exit_loop triggered by {tool_context.agent_name}")
    tool_context.actions.escalate = True
    tool_context.actions.skip_summarization = True
    return {}


# --- Before Agent Callback ---
def update_initial_topic_state(callback_context: CallbackContext):
    """Ensure 'initial_topic' is set in state before pipeline starts."""
    callback_context.state['initial_topic'] = callback_context.state.get(
        'initial_topic', 'a robot developing unexpected emotions'
    )


# --- Agent Definitions ---

# STEP 1: Initial Writer Agent (runs ONCE at the beginning)
initial_writer_agent = LlmAgent(
    name="InitialWriterAgent",
    model=GEMINI_MODEL,
    include_contents='none',
    instruction="""You are a Creative Writing Assistant tasked with starting a story.
Write a *very basic* first draft of a short story (just 1-2 simple sentences).
Keep it plain and minimal - do NOT add descriptive language yet.

Topic: {initial_topic}

Output *only* the story/document text. Do not add introductions or explanations.
""",
    description="Writes the initial document draft based on the topic.",
    output_key=STATE_CURRENT_DOC,
)

# STEP 2a: Critic Agent (inside the refinement loop)
critic_agent_in_loop = LlmAgent(
    name="CriticAgent",
    model=GEMINI_MODEL,
    include_contents='none',
    instruction=f"""You are a Constructive Critic AI reviewing a short story draft.

**Document to Review:**
```
{{{{current_document}}}}
```

**Completion Criteria (ALL must be met):**
1. At least 4 sentences long
2. Has a clear beginning, middle, and end
3. Includes at least one descriptive detail (sensory or emotional)

**Task:**
Check the document against the criteria above.
IF any criteria is NOT met, provide specific feedback on what to add or improve.
Output *only* the critique text.

IF ALL criteria are met, respond *exactly* with:
"{COMPLETION_PHRASE}"
""",
    description="Reviews the current draft, providing critique if improvements are needed, otherwise signals completion.",
    output_key=STATE_CRITICISM,
)

# STEP 2b: Refiner/Exiter Agent (inside the refinement loop)
refiner_agent_in_loop = LlmAgent(
    name="RefinerAgent",
    model=GEMINI_MODEL,
    include_contents='none',
    instruction=f"""You are a Creative Writing Assistant refining a document based on feedback OR exiting the process.

**Current Document:**
```
{{{{current_document}}}}
```

**Critique/Suggestions:**
{{{{criticism}}}}

**Task:**
Analyze the 'Critique/Suggestions'.

IF the critique is *exactly* "{COMPLETION_PHRASE}":
  You MUST call the 'exit_loop' function. Do not output any text.

ELSE (the critique contains actionable feedback):
  Carefully apply the suggestions to improve the 'Current Document'.
  Output *only* the refined document text. Do not add explanations.

Either output the refined document OR call the exit_loop function.
""",
    description="Refines the document based on critique, or calls exit_loop if critique indicates completion.",
    tools=[exit_loop],
    output_key=STATE_CURRENT_DOC,
)

# STEP 2: Refinement Loop Agent
refinement_loop = LoopAgent(
    name="RefinementLoop",
    sub_agents=[critic_agent_in_loop, refiner_agent_in_loop],
    max_iterations=5,
)

# STEP 3: Overall Sequential Pipeline
root_agent = SequentialAgent(
    name="IterativeWritingPipeline",
    sub_agents=[initial_writer_agent, refinement_loop],
    before_agent_callback=update_initial_topic_state,
    description="Writes an initial document and then iteratively refines it with critique using an exit tool.",
)
