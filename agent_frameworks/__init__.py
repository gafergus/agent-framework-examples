"""Six agent architectures applied to one task: a US population density map."""

from .cot import ChainOfThoughtAgent
from .llm import LLM
from .mrkl import MRKLAgent
from .multi_agent import MultiAgentTeam
from .react import ReActAgent
from .react_team_custom import ReActTeam
from .react_team_langgraph import LangGraphReActTeam

__all__ = [
    "LLM",
    "ChainOfThoughtAgent",
    "LangGraphReActTeam",
    "MRKLAgent",
    "MultiAgentTeam",
    "ReActAgent",
    "ReActTeam",
]
