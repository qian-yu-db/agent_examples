# Learning Guide: Claude SDK Orchestrator (Plan-Execute-Synthesize)

## What You'll Learn

- **How to build a deterministic AI pipeline** — structured control flow instead of open-ended agent loops
- **The Plan-Execute-Synthesize pattern** — a common production architecture for complex research tasks
- **Parallel skill execution with asyncio** — grouping independent operations for concurrent dispatch
- **Structured LLM output with JSON mode** — forcing Claude to produce machine-parseable plans via `response_format`
- **How this compares to agent-based approaches** — trade-offs between determinism and flexibility

## Prerequisites

- Python 3.12+
- `uv` package manager
- A Databricks workspace with:
  - A serving endpoint (e.g., `databricks-claude-sonnet-4`)
  - Unity Catalog functions for company search and web search
  - A Vector Search index with SEC 10-K filings
  - A Genie space for financial statement queries

## Architecture Overview

```
  Question
     │
     ▼
┌──────────┐   ResearchPlan (JSON)   ┌──────────────┐
│ Planner  │ ──────────────────────▶ │   Runtime     │
│ (1 LLM   │                         │ (no LLM —    │
│  call)   │                         │  pure Python) │
└──────────┘                         └──────┬───────┘
                                            │
                              ┌─────────────┼─────────────┐
                              ▼             ▼             ▼
                         ┌────────┐   ┌────────┐   ┌────────┐
                  Group 0│ skill  │   │ skill  │   │ skill  │  parallel
                         └────────┘   └────────┘   └────────┘
                                            │
                                            ▼
                                       ┌────────┐
                                Group 1│ skill  │  sequential
                                       └────────┘
                                            │
                              list[SkillResult]
                                            │
                                            ▼
                                     ┌──────────────┐
                                     │ Synthesizer  │
                                     │ (1 LLM call) │
                                     └──────┬───────┘
                                            │
                                            ▼
                                      Markdown Report
```

**Key insight:** The LLM is called exactly **twice** — once to plan, once to synthesize.
Everything in between is deterministic Python. This makes the pipeline predictable,
testable, and cost-efficient.

## Code Walkthrough

### 1. Models (`agent_server/models.py`)

The pipeline's contract is defined with three Pydantic models:

```python
class ResearchStep(BaseModel):
    skill: str        # "company_info", "sec_search", "financial_query", "web_search"
    query: str        # The question for this skill
    parameters: dict  # Extra args (e.g., {"ticker": "aapl", "year": "2023"})
    group: int        # Steps in same group run in parallel

class ResearchPlan(BaseModel):
    reasoning: str           # Why this plan makes sense
    steps: list[ResearchStep]

class SkillResult(BaseModel):
    skill: str
    query: str
    result: str
    success: bool
```

**Why it matters:** These models are the pipeline's type system. The planner produces
a `ResearchPlan`, the runtime consumes it and produces `SkillResult`s, and the
synthesizer consumes those. Each stage only needs to understand its input/output types.

### 2. Planner (`agent_server/planner.py`)

The planner makes a single LLM call with `response_format={"type": "json_object"}`:

```python
response = client.chat.completions.create(
    model=config["llm_endpoint"],
    messages=[
        {"role": "system", "content": PLANNER_PROMPT},
        {"role": "user", "content": question},
    ],
    response_format={"type": "json_object"},
)
plan = ResearchPlan.model_validate_json(response.choices[0].message.content)
```

**Key technique:** JSON mode forces the LLM to output valid JSON. Combined with
Pydantic validation, this gives you a strongly-typed plan with zero parsing ambiguity.

### 3. Runtime (`agent_server/runtime.py`)

The runtime is pure Python — no LLM calls. It groups steps and dispatches them:

```python
async def execute_plan(plan: ResearchPlan) -> list[SkillResult]:
    groups = {}
    for step in plan.steps:
        groups.setdefault(step.group, []).append(step)

    results = []
    for group_id in sorted(groups.keys()):
        group_results = await asyncio.gather(
            *[_execute_step(step) for step in groups[group_id]]
        )
        results.extend(group_results)
    return results
```

**The grouping pattern:** Steps with `group=0` run in parallel first.
Then `group=1` steps run (they may depend on group 0 results). This gives you
controlled parallelism without the complexity of a DAG scheduler.

### 4. Skills (`agent_server/skills.py`)

Skills are simple async functions with a uniform interface:

```python
async def sec_search_skill(query: str, parameters: dict | None = None) -> str:
    # ... call Vector Search, return JSON string
```

All skills take `(query, parameters)` and return a string. The `SKILL_REGISTRY`
maps names to functions:

```python
SKILL_REGISTRY = {
    "company_info": company_info_skill,
    "sec_search": sec_search_skill,
    "financial_query": financial_query_skill,
    "web_search": web_search_skill,
}
```

### 5. Synthesizer (`agent_server/synthesizer.py`)

The synthesizer formats all results into a context block, then asks Claude
to produce a final markdown report:

```python
async def synthesize(question: str, results: list[SkillResult]) -> str:
    context = _format_results(results)  # "--- Result 1 [SUCCESS] ---\n..."
    response = client.chat.completions.create(
        model=config["llm_endpoint"],
        messages=[
            {"role": "system", "content": SYNTHESIZER_PROMPT},
            {"role": "user", "content": f"Question: {question}\n\nResults:\n{context}"},
        ],
    )
    return response.choices[0].message.content
```

## How This Compares to Agent-Based Approaches

| Aspect | Orchestrator (this app) | Agent Loop (plain-python-agent-app) |
|--------|------------------------|-------------------------------------|
| **LLM calls** | Exactly 2 (plan + synthesize) | Variable (1 per iteration) |
| **Control flow** | Deterministic Python | LLM decides next action |
| **Parallelism** | Explicit groups | Sequential by nature |
| **Testability** | Each stage testable in isolation | Must mock entire loop |
| **Cost** | Predictable (2 calls) | Unpredictable (2-10+ calls) |
| **Flexibility** | Plan is fixed at creation | Can adapt mid-execution |
| **Error recovery** | Must re-plan from scratch | LLM can retry/adjust |

**When to use an orchestrator:** When you need predictable costs, reproducible results,
and the problem is well-structured enough to plan upfront.

**When to use an agent:** When the problem requires exploration, the next step depends
on previous results, or you need the LLM to reason about intermediate failures.

## Key Takeaways

1. **Not every AI system needs an agent loop.** Structured pipelines are simpler,
   cheaper, and more predictable for well-defined tasks.

2. **JSON mode + Pydantic = reliable structured output.** Use `response_format` to
   force valid JSON, then validate with Pydantic models.

3. **Grouping enables controlled parallelism.** The `group` field is a simple
   mechanism for expressing "these steps can run at the same time."

4. **Separate planning from execution.** The planner doesn't need to know how
   skills work. The runtime doesn't need to know why the plan was made. Clean
   interfaces make each piece independently testable.

5. **Two LLM calls can be enough.** Plan + synthesize covers many research-style
   tasks without the overhead of a multi-turn agent loop.

## Exercises

### Architecture Exercises

1. **Add a validation stage:** After synthesis, add a "validator" LLM call that
   checks the report for factual consistency against the raw skill results.
   What does this do to the cost/quality trade-off?

2. **Implement adaptive re-planning:** If more than half the skills fail, call
   the planner again with the error messages. How do you prevent infinite loops?

3. **Add step dependencies:** Instead of simple group numbers, let steps reference
   the output of earlier steps. Design the data model and execution logic.

### Vibe-Coding Exercises

1. **"Add a caching layer"** — Tell Claude Code: "Add a simple cache to the runtime
   so that identical skill calls within the same session return cached results
   instead of re-executing." See if it correctly identifies where to add the cache.

2. **"Make the planner stream its reasoning"** — Ask Claude Code to modify the
   planner so it streams the `reasoning` field to the user while the plan is
   being generated, then executes the steps. This tests whether it understands
   the streaming vs. structured output tension.

3. **"Convert to a DAG executor"** — Ask Claude Code to replace the group-based
   runtime with a proper DAG where steps can declare dependencies on specific
   prior steps. Evaluate whether it correctly handles topological sorting.
