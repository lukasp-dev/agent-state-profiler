"""Nodes and edges of the adapter's Action-State graph.

The Action-State graph has two kinds of node: actions (LLM calls, memory operations,
environment steps) and states (units of data seen at an API boundary). An Edge records that
an action created, read, updated or deleted a state; a Relation records that one state was
derived from another. Field names follow the design doc and state_graph.json, so the graph
the adapter builds (Adapter.graph()) has the same schema as the offline one.

These are plain dataclasses: the Adapter (core.py) creates and updates them, the hint policy
(hints.py) reads them.

    o = StateObject('mem0:memory:42', 'mem0.memory', size=120)
    o.hints.taxonomy_state = 'Semantic'
    o.to_dict()          # JSON-ready, as written to adapter_graph.json
"""
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional


@dataclass
class Action:
    """One timed operation of the agent, its memory system or its environment."""
    action_id: str
    op: str
    agent_id: Optional[str] = None
    task_id: Optional[object] = None
    parent: Optional[str] = None
    status: str = 'running'          # running / ok / error
    start_ns: Optional[int] = None
    end_ns: Optional[int] = None


@dataclass
class Edge:
    """One access of an action to a state."""
    relation_id: str
    action_id: str
    state_handle: str
    access: str                      # CREATE / READ / UPDATE / DELETE
    scope: str = 'whole'             # whole / ranges / unknown
    phase: str = 'completed'         # planned / active / completed
    access_pattern: str = 'unknown'  # sequential / non-sequential / unknown
    t_ns: Optional[int] = None
    ranges: Optional[List[List[int]]] = None   # scope 'ranges': [[offset, length], ...]


@dataclass
class Relation:
    """A state derived from another state (source -> target)."""
    relation_id: str
    source_state: str
    target_state: str
    relation_type: str               # COPY_OF / SPLIT_OF / EXTRACTED_FROM / SUMMARY_OF / CONTAINS


@dataclass
class Hints:
    """The hints of one state. hints.pack encodes them into the hint word, the integer the
    OS receives per state (see hints.py for the values and the bit layout)."""
    taxonomy_state: str = 'Unknown'  # Semantic / Episodic / Procedural / Execution / Persona / Unknown
    location: str = 'internal'       # internal / external (kept by the adapter, not in the hint word)
    volatile: bool = False
    expected_reuse: str = 'unknown'  # next_turn / in_task / later_task / none / unknown
    discardable: bool = False
    reconstructability: str = 'unknown'   # exact / inexact / impossible / unknown
    reconstruction_cost_s: Optional[float] = None
    priority: str = 'medium'         # high / medium / low
    sharing: int = 0                 # distinct actions that used it (observed + planned)


@dataclass
class StateObject:
    """One state as the adapter tracks it: identity, lifetime, users and current hints."""
    state_handle: str
    kind: str
    size: int = 0
    created_ns: Optional[int] = None
    last_ns: Optional[int] = None
    released_ns: Optional[int] = None
    task_id: Optional[object] = None      # task that created it
    hints: Hints = field(default_factory=Hints)
    users: Dict[str, str] = field(default_factory=dict)   # action_id -> 'used' / 'planned'
    agents: set = field(default_factory=set)
    tasks: set = field(default_factory=set)
    reads: int = 0
    hint_updates: int = 0
    word: Optional[int] = None            # last hint word sent to the backend
    write_cost_s: Optional[float] = None  # share of the action that wrote the current content
    write_tokens: Optional[int] = None
    flags: set = field(default_factory=set)   # read, retrieved, included, mixed (policy inputs)
    taxonomy_src: Optional[str] = None    # fixed / label / mix (Adapter._write_taxonomy_state)
    taxonomy_ns: Optional[int] = None     # when its taxonomy state was last written
    label_ns: Optional[int] = None        # when the run-time labeler labeled it
    first_use_ns: Optional[int] = None    # first READ or inclusion into a container
    taxonomy_info: Optional[dict] = None  # label details (runtime_labeler.py)

    def to_dict(self):
        """JSON-ready dict; the sets become sorted lists."""
        d = asdict(self)
        d['agents'] = sorted(map(str, self.agents))
        d['tasks'] = sorted(map(str, self.tasks))
        d['flags'] = sorted(self.flags)
        return d
