import os
import random
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain.tools import tool
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder

# ==========================================
# STEP 1: PROJECT SETUP & ENVIRONMENT
# ==========================================
# Load environment variables (API Keys) from .env file
load_dotenv() 

# Initialize the Large Language Model (GPT-4o-mini)
# Temperature is set to 0.7 to balance accuracy with creative "Chaos Mode"
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

# ==========================================
# STEP 5 (PART A): TOOL USAGE TRACKER
# ==========================================
class ToolUsageTracker:
    """Class to track which tools the agent chooses to use for Step 5 analysis"""
    def __init__(self):
        self.usage_count = {}
        self.tool_sequences = []

    def setup_counts(self, tool_list):
        """Initialize counters for all available tools"""
        self.usage_count = {t.name: 0 for t in tool_list}

    def track_usage(self, tool_name: str):
        """Log each tool invocation to analyze chaining patterns"""
        if tool_name in self.usage_count:
            self.usage_count[tool_name] += 1
            self.tool_sequences.append(tool_name)

    def get_statistics(self):
        """Return gathered data for the final analysis document"""
        return {
            "total_tool_calls": sum(self.usage_count.values()),
            "tool_counts": self.usage_count,
            "most_used": max(self.usage_count.items(), key=lambda x: x[1])[0] if any(self.usage_count.values()) else None,
            "tool_sequences": self.tool_sequences
        }

# Initialize the global tracker instance
tracker = ToolUsageTracker()

# ==========================================
# STEP 2: CREATIVE TOOLS DEFINITION
# ==========================================
# Each function is wrapped with the @tool decorator so the Agent can 'see' it.

@tool
def consult_demogorgon(complaint: str) -> str:
    """Get the Demogorgon's perspective. Useful for chaotic or non-human insights."""
    tracker.track_usage("consult_demogorgon") # Step 5 Tracking
    responses = [
        f"The Demogorgon tilts its head at '{complaint}'. It suggests interdimensional chaos.",
        f"The Demogorgon screeches. It suggests your 3D logic is the problem."
    ]
    return random.choice(responses)

@tool
def check_hawkins_records(query: str) -> str:
    """Search historical records for patterns or data-driven explanations."""
    tracker.track_usage("check_hawkins_records") # Step 5 Tracking
    records = {
        "portal": "Records show portals open during high emotional stress.",
        "monsters": "Creatures behave differently based on environmental factors.",
        "lights": "Electromagnetic anomalies are recorded near creature sightings."
    }
    for key, value in records.items():
        if key in query.lower(): return value
    return f"Records show unexplained activity regarding {query}."

@tool
def cast_interdimensional_spell(problem: str) -> str:
    """Suggest an imaginative, creative fix for Upside Down problems."""
    tracker.track_usage("cast_interdimensional_spell") # Step 5 Tracking
    return f"Try chanting 'Becma' three times while holding a compass to fix: {problem}"

@tool
def gather_party_wisdom(question: str) -> str:
    """Ask the D&D party for collaborative team perspectives."""
    tracker.track_usage("gather_party_wisdom") # Step 5 Tracking
    return "Dustin: 'It's like the Vale of Shadows!' Mike: 'We need to find the gate!'"

# Compile tools into a list for the Agent
tools = [consult_demogorgon, check_hawkins_records, cast_interdimensional_spell, gather_party_wisdom]
tracker.setup_counts(tools)

# ==========================================
# STEP 3: AGENT & PROMPT CREATION
# ==========================================
# Define the Agent's personality and instructions
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are Becma's Chaos Mode, a creative AI agent. Handle complaints creatively and use your tools in any order you choose to solve problems."),
    ("human", "{input}"),
    # Placeholder for the agent's internal reasoning and tool history
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

# Build the agent with the LLM, Tools, and Prompt
agent = create_openai_tools_agent(llm, tools, prompt)

# Create the Executor (the runtime loop that handles the agent's actions)
# verbose=True allows us to see the 'Thought' process in the terminal
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# ==========================================
# STEP 4: TESTING & STEP 5: ANALYSIS
# ==========================================
if __name__ == "__main__":
    # Test cases representing different 'Normal Objects' complaints
    complaints = [
        "Why do the lights flicker when the monsters are near?",
        "Is there a schedule for the portal opening?",
        "Why do some psychics have more power than others?"
    ]
    
    print("--- STARTING AGENT EVALUATION ---\n")
    for complaint in complaints:
        print(f"\n>>> PROCESSING COMPLAINT: {complaint}")
        agent_executor.invoke({"input": complaint})

    # Output the required statistics for Step 5
    print("\n" + "="*40)
    print("LAB 1: FINAL TOOL USAGE ANALYSIS")
    print("="*40)
    stats = tracker.get_statistics()
    print(f"Total Tool Invocations: {stats['total_tool_calls']}")
    print(f"Usage Breakdown: {stats['tool_counts']}")
    print(f"Most Influential Tool: {stats['most_used']}")
    print(f"Chaining Sequence: {' -> '.join(stats['tool_sequences'])}")
    print("="*40)