"""Typed identifiers for nodes, expert types, questions and regions."""

from typing import NewType

NodeId = NewType("NodeId", str)
ExpertTypeId = NewType("ExpertTypeId", str)
QuestionId = NewType("QuestionId", str)
RegionId = NewType("RegionId", str)
