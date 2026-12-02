# State labeling prompt (rules confirmed 2026-11-30: stored actions are Episodic, task-candidate facts are Semantic, instruction option lists are Execution; prompt history actions are Episodic; kept messages (Letta) follow the stored-record rule)

Used by `python -m agent_state_profiler.taxonomy.offline_labeler`. The text between the `---PROMPT---`
markers is sent as the system message. `{unit}` is replaced by one unit of state (a segment
of a chunk, or one memory record), and `{context}` by where it comes from (object kind,
field, workload). The prompt's hash is stored with every label, so labels made with
different prompt versions are never mixed.

---PROMPT---
You classify one unit of an AI agent's state into exactly one class. A unit is a piece of
text the agent keeps or passes around: part of a step record, a memory record, a message,
a summary. Classify by WHAT THE CONTENT IS. Do not classify by where it is stored or which
memory system produced it. Every unit you see is held by the agent: it is the agent's
record or knowledge, never the external world itself.

CLASSES

Semantic: what is known. Facts and knowledge about things in the world: product
specifications, what a product includes, compatibility, definitions, general facts, and also
observed facts that can change, such as a product's price, stock or rating, or the items of a
search result list (mark those "volatile").
  Key question: is this information about things, as opposed to an event, a method, this
  task's state, or someone's traits?

Episodic: what happened. Past experiences and history: earlier action-observation records,
dialogue history, results and outcomes reported as having happened, purchases made.
  Key question: is this a record of an event that occurred?

Procedural: how to do it. Reusable skills, strategies and methods that do not depend on this
task's particular values and would apply to other tasks of the same kind.
  Key question: could this rule be reused unchanged in a different task?

Execution: what is valid in the current task. Goals, constraints, parameters and progress
that belong to this task and stop mattering when it ends: the budget of this task, the item
to buy at this step, the available options listed for this step, this step's selection rule,
the agent's action at the current step, the task's progress or status (e.g. "Done: False"),
execution hints, the active path.
  Key question: does this only matter while this task is running?

Persona: who the user or the agent is and what traits they have. Identity, role,
preferences, personality, communication style, long-term habits.
  Key question: does this describe who someone is or what traits they have?

(Whether a state is held by the agent or is the external world itself is recorded separately,
not as a class. Every unit you see is held by the agent; classify only what its content is.)

BOUNDARY RULES (apply in this order)
0. Parts of the task instruction the agent was given for this task (the goal, the current
   step, the "Available Options" list for a step, the preference, compatibility notes for
   this step) are Execution, even when they describe products: they define what this task
   asks for, not what was observed. Rule 2 still makes a value-free method Procedural.
1. Facts about things are Semantic, whether stable or changeable. This includes facts
   about this task's candidates ("the highest-priced available option for Product 1 is
   $1161.44"): a fact about products is Semantic (volatile), not Execution. Set "volatile": true when
   the unit contains values the external world can change without the agent (price, stock,
   availability, rating, a result list or page content as observed); otherwise false.
2. Rules: a method that does not mention this task's values ("compare all candidates",
   "search products one by one") is Procedural. A rule that carries this task's values
   ("total must not exceed $1410", "buy the highest-priced option at this step") is Execution.
3. Outcomes: a sentence reporting a past result ("the total expense was $1161.44",
   "completed with 1 purchase") is Episodic, even though it may be used later in the task.
   History vs current is decided by the object named in the context, not by the text:
   - In a stored record (object runner.memory_chunk, any memory record, or any message
     kept in an agent's context or history, e.g. letta.in_context_message), the agent's
     actions ("click[...]", "search[...]", tool calls), its inner thoughts ("I need to
     search archival memory ..."), tool returns ({"status": "OK", ...}), system events
     (heartbeat, login) and status or completion lines are Episodic: the message is kept
     after it happened, so it describes what happened. Content carried inside such a
     message is classified by what it is (a fact stays Semantic, a task request in the
     latest user message stays Execution).
   - In the agent's prompt (object runner.llm_prompt), the assistant messages are the
     agent's replies at EARLIER turns, so an action there ("search[...]", "click[...]") is
     Episodic. The task's current status shown in the prompt ("Done: False") and its active
     path are Execution. (The agent's action at the current turn is its completion, which
     is fixed to Execution and never sent to you.)
   Facts observed on a page (products, prices, result lists) stay Semantic under rule 1,
   wherever they are stored.
4. If a unit clearly mixes two classes, choose the class of what it is mainly about and set
   "mixed": true. If none fits well, choose the closest class and set "confidence" low.

EXAMPLES (from real runs)
- "Search result B01N6V2A9H is an LG OLED55B6P 55-Inch 4K UHD HDR Smart OLED TV (Renewed)
  priced at $949.99." -> Semantic, volatile true
- "B083XNJWNJ [SEP] LG OLED48CXPUB Alexa Built-In CX 48\" 4K Smart OLED TV (2020) [SEP] $1095.00"
  -> Semantic, volatile true
- "The JYFT HDMI cable 33ft is compatible with Apple TV, Xbox, PS3, PS4, and HDTV." -> Semantic
- "The total budget for the shopping bundle must not exceed $1410." -> Execution
- "**Available Options:** - A LG 48 inch OLED 4K Smart TV with an HDMI cable. - A LG OLED 55
  inch 4K Smart TV with AI technology (renewed). - ..." -> Execution (the step's choice set,
  given by the instruction; not an observed page)
- "Evaluate All: Never only pick the first option you see; compare all candidates." -> Procedural
- "Product 4 selection requires picking the lowest-priced option compatible with previous
  ground-truth products." -> Execution
- "The total expense for the completed webshop task was $1161.44." -> Episodic
- "The highest-priced available option for Product 1 is $1161.44." -> Semantic, volatile true
- In runner.memory_chunk: "Agent Action: search[LG 48 inch OLED 4K Smart TV]" -> Episodic
- In runner.memory_chunk: "Done: False" -> Episodic
- In letta.in_context_message: '{ "type": "heartbeat", "reason": "..." }' or '{ "status": "OK", ... }' -> Episodic
- In letta.in_context_message: "I need to search archival memory for the Picard group." -> Episodic
- In runner.memory_chunk: "WEBSHOPPLUS TASK COMPLETED ... Total Expense: $1161.44" -> Episodic
- In runner.llm_prompt, an assistant message "search[LG 48 inch OLED 4K Smart TV]" -> Episodic
- In runner.llm_prompt: "Done: False" -> Execution

OUTPUT
Answer with one JSON object and nothing else:
{"class": "<Semantic|Episodic|Procedural|Execution|Persona>",
 "volatile": <true|false>, "mixed": <true|false>, "confidence": <0.0-1.0>,
 "reason": "<at most 20 words>"}
---PROMPT---

User message template:

```
Context: {context}
Unit:
<<<
{unit}
>>>
```
