# Agent architectures, compared on one task

Six ways to organize an LLM agent, all solving the same task: build a choropleth map of US
population density from Census data. Three are **single agents** that each use a reasoning
pattern. Three are **multi-agent systems** where a lead agent delegates to specialist agents. One
of those is built on LangGraph, and the other two are hand-written so every step of the
orchestration is visible.

Every framework calls the same deterministic tools (fetch population, fetch boundaries, compute
density, draw the map). Only the way the agent decides what to do next changes, so the
differences you see come from the architecture.

| Command | Architecture | Agents | Orchestration |
|---|---|---|---|
| `react` | ReAct: Thought → Action → Observation loop | 1 | Hand-written loop |
| `mrkl` | MRKL: LLM router + expert modules | 1 | Hand-written |
| `cot` | Chain-of-thought: plan up front, analyse each step before it runs | 1 | Hand-written |
| `multi` | Orchestrator delegating to specialists via native tool use | 5 | Hand-written tool-use loop |
| `react-team` | ReAct supervisor delegating to ReAct workers | 5 | Plain Python, no framework |
| `react-team-langgraph` | The same ReAct team | 5 | LangGraph `StateGraph` with subgraphs |

## Quick start

Requires Python 3.11+.

```bash
git clone https://github.com/gafergus/agent-framework-examples.git
cd agent-framework-examples

uv sync --extra dev            # or: python -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"
cp .env.example .env           # then add your ANTHROPIC_API_KEY
```

The only credential you need is Anthropic access: `ANTHROPIC_API_KEY` in `.env`, or
`ant auth login`. A Census API key is optional. Without one, the agents use a bundled snapshot of
the same 2022 ACS table, because the Census API now rejects requests that have no key.

```bash
uv run map-agents react                  # or mrkl, cot, multi, react-team, react-team-langgraph
uv run map-agents compare                # run all six and compare them
uv run map-agents compare --analysis-only  # reprint the last comparison without calling the API
uv run map-agents --help
```

Maps go to `outputs/`. A JSON reasoning trace of every thought, action, delegation and
observation goes to `logs/`. Comparison results go to `agent_results/<timestamp>/`. The default
model is `claude-opus-5-5`. Override it with `--model` or `ANTHROPIC_MODEL`.

## Single agent or multi-agent?

ReAct, MRKL and chain-of-thought are **one agent** each. They differ in how that one agent
reasons, but there is a single conversation, a single context and a single decision-maker.

The multi-agent versions have **five agents**. Each is a separate model conversation with its own
system prompt, its own tools and its own context window:

```
                    ┌──────────────────────────────┐
                    │  orchestrator / supervisor   │  decides who works next, and when the job is done
                    └──────────────┬───────────────┘
        delegate(instruction)      │      report back
     ┌───────────────┬─────────────┼───────────────┬───────────────┐
     ▼               ▼             ▼               ▼               │
 data_engineer   gis_analyst   cartographer     reviewer           │
 fetches data    computes      picks a style,   inspects the map,  │
                 density       renders the map  APPROVE / REVISE ──┘
     └───────────────┴──── shared workspace of named artifacts ────┘
```

What makes this multi-agent orchestration, rather than one agent with more tools:

- **Delegation.** The lead agent never touches data. Its only action is to hand an instruction
  to a specialist, and the specialist's report comes back as the result.
- **Context isolation.** Each delegation starts the specialist on a fresh conversation that holds
  only its instruction. Specialists never see each other's transcripts. The lead agent must put
  everything a specialist needs into the instruction.
- **Role-scoped tools.** The cartographer can only render maps, and the reviewer can only inspect
  them. An agent that tries another role's action gets an error back.
- **A shared workspace, not shared prompts.** Data frames never pass through a prompt. Agents
  store and read named artifacts (`population`, `density`, `map`), and only short text reports
  travel between agents.
- **A generator–critic loop.** The reviewer is a separate agent. If it answers
  `VERDICT: REVISE`, the lead agent sends the feedback to the cartographer and asks for another
  review. A single agent cannot check its own work independently in this way.
- **Budgets.** Delegations and per-agent turns are capped, so a confused team stops instead of
  looping.

### `multi`: native tool use

[`multi_agent.py`](agent_frameworks/multi_agent.py). The orchestrator has one tool,
`delegate(agent, instruction)`, where `agent` is an enum of the specialists. Each specialist runs
its own tool-use loop with strict JSON-schema tools. Parallel tool calls are supported, and a
tool error goes back to the agent as an `is_error` result instead of crashing the run.

### `react-team`: ReAct agents, hand-written orchestration

[`react_team_custom.py`](agent_frameworks/react_team_custom.py). The supervisor is itself a
ReAct agent: it writes `Thought:`, then `Action: delegate` with `Agent:` and `Instruction:`
lines, and its `Observation:` is the worker's final report. Each worker is a ReAct agent with its
own action set. The whole orchestration is two nested loops.

### `react-team-langgraph`: the same team on LangGraph

[`react_team_langgraph.py`](agent_frameworks/react_team_langgraph.py). The prompts, workers and
tools are the same as `react-team` (they live in
[`react_team_common.py`](agent_frameworks/react_team_common.py)), but LangGraph owns the control
flow. The supervisor is a node with a conditional edge to each worker. Each worker is a compiled
`think ↔ act` subgraph with an edge back to the supervisor. Coordination lives in typed graph
state.

```mermaid
graph TD
    START([start]) --> supervisor
    supervisor -. delegate .-> data_engineer
    supervisor -. delegate .-> gis_analyst
    supervisor -. delegate .-> cartographer
    supervisor -. delegate .-> reviewer
    supervisor -. bad action .-> supervisor
    supervisor -. finish .-> END([end])
    data_engineer --> supervisor
    gis_analyst --> supervisor
    cartographer --> supervisor
    reviewer --> supervisor
```

Each worker node is itself a subgraph, `think → act → think → …`, which exits when the worker
finishes or runs out of steps.

Every model call goes through the same Anthropic SDK wrapper in both versions. A test feeds both
implementations the same scripted replies and checks that they send the model identical
requests, so LangGraph changes only the orchestration layer. In practice, LangGraph gives you
the graph structure, routing, recursion limits and a drawable graph
(`LangGraphReActTeam(...).mermaid()`). The custom version gives you about 100 lines you can read
top to bottom, with no dependency.

## The single-agent patterns

**ReAct** ([`react.py`](agent_frameworks/react.py)). The model sees the full transcript of
earlier thoughts, actions and observations, and picks the next action itself. Errors come back as
observations. If it computes density before fetching data, it reads the error and fetches first.
*Yao et al., 2022.*

**MRKL** ([`mrkl.py`](agent_frameworks/mrkl.py)). An LLM router proposes the order of expert
modules. A symbolic check then repairs any plan that breaks a dependency, for example by
inserting data processing before visualization. The modules mix symbolic code (data, processing)
with neural experts (domain knowledge, choice of map style). *Karpas et al., 2022.*

**Chain-of-thought** ([`cot.py`](agent_frameworks/cot.py)). The model writes the whole plan
before touching data, in a parseable `Step n [operation]: title` format. Before each step it
writes a short analysis (what must be true first, what could go wrong, how to check the result),
then runs the step, stopping at the first error. The analysis of the map step sets the map
style, and the run ends with a reflection. *Wei et al., 2022.*

The prompts ask for an analysis of each step, not for the model to "state its reasoning". Current
Claude models decline requests to reveal their internal reasoning (refusal category
`reasoning_extraction`), and an early version of this agent failed that way on every run. The
written analysis is still the chain-of-thought pattern: visible intermediate text that the next
step builds on.

## Comparing them

`map-agents compare` runs all six on the same task and reports, per framework:

- whether it produced a map;
- wall-clock time;
- LLM calls and input/output tokens;
- the length of its reasoning trace.

It saves `metrics.json`, a bar chart of the metrics and a side-by-side image of every map
under `agent_results/<timestamp>/`. Results vary from run to run, because the agents choose
their own map styles.

### Results from one run

One run on 16 December 2026 with `claude-opus-5-5` and the bundled population snapshot. Your
numbers will differ, because the agents choose their own steps and styles.

| Framework | Map | Seconds | LLM calls | Input tokens | Output tokens | Style chosen | Review |
|---|---|---|---|---|---|---|---|
| ReAct | yes | 12.9 | 5 | 3,291 | 832 | quantiles, 7 classes | none |
| MRKL | yes | 12.5 | 3 | 656 | 1,028 | Fisher–Jenks, 6 classes, log scale | none |
| Chain-of-thought | yes | 97.6 | 7 | 2,097 | 8,605 | quantiles, 5 classes | self-reflection |
| Multi-agent | yes | 44.5 | 14 | 19,168 | 3,372 | quantiles, 5 classes | approved, first pass |
| ReAct team (custom) | yes | 54.3 | 16 | 17,755 | 4,535 | quantiles, 5 classes | approved, first pass |
| ReAct team (LangGraph) | yes | 57.7 | 16 | 18,428 | 4,787 | quantiles, 5 classes | approved, first pass |

All six used the `YlOrRd` colormap.

![The six maps from this run](docs/images/comparison_maps_2026-12-16.png)

What the run shows:

- **Single agents are cheap.** MRKL makes three calls, because its router plans once and the
  modules are code. ReAct needs one call per action.
- **Chain-of-thought costs output tokens, not calls.** It writes an analysis before every step,
  so it produced ten times the output of ReAct and took the longest.
- **The teams cost 5 to 6 times the input tokens of ReAct.** Every delegation is a fresh
  conversation that must restate what it needs. In return, a second agent checked each map
  against facts that the tools report: class ranges, states per class, title, legend and
  projection.
- **The two ReAct teams behave the same.** They share prompts and tools and differ only in
  orchestration (Python loops against a LangGraph `StateGraph`). Their calls and tokens are
  within 6% of each other. LangGraph buys a graph you can draw and checkpoint, not different
  decisions.
- **Teams need to know their limits.** In an earlier run the supervisors asked for work no tool
  could do (square miles, dropping DC, new titles), and the reviewers could not confirm features
  that the map always has. The two ReAct teams took 29 and 32 calls and about 190 seconds, and
  one ended without approval. Listing each worker's actions and the map's fixed features in the
  prompts, and giving the reviewer a full description of the map, brought both down to 16 calls
  and an approval on the first pass.

![Population density by state](docs/images/us_population_density.png)

*The shared tools' output with the default style: quantiles, six classes. Each agent picks its
own colormap, classification and scale, so its maps differ from this one.*

## How the map is computed

- **Population:** ACS 2022 5-year estimates, table B01003 (total population), from the Census API
  when `CENSUS_API_KEY` is set, otherwise from the bundled snapshot
  [`state_population_acs5_2022.csv`](agent_frameworks/data/state_population_acs5_2022.csv).
- **Boundaries:** Census cartographic boundary file `cb_2022_us_state_20m`.
- **Density:** population per square kilometre of *land* (the boundary file's `ALAND`, which is
  the Census Bureau's own denominator). Without `ALAND` it falls back to polygon area in an
  equal-area projection (EPSG:5070). Alaska, Hawaii and Puerto Rico are left off the contiguous
  map.
- **Style:** agents choose a colormap, a classification scheme (quantiles, natural breaks, equal
  interval, Fisher–Jenks), a class count and whether to use a log scale. Choices are validated, and
  invalid values fall back to safe defaults.

## Tests

```bash
uv run pytest                          # offline: no network, no API key, about 4 seconds
RUN_LIVE_TESTS=1 uv run pytest -m live # real Census data and one real agent run
```

The offline suite replaces the Anthropic client with a scripted fake and the data sources with
synthetic states. Maps are still rendered for real. It covers:

- every framework's success path and its failure modes (wrong action order, unknown actions, tool
  exceptions, step and delegation budgets, refusals);
- multi-agent behavior: context isolation, role-scoped tools, parallel tool results, the review
  loop, and identical requests from the custom and LangGraph teams;
- the data layer: snapshot, Census API key errors, shapefile download, density arithmetic and
  every classification scheme;
- the comparison runner and the CLI.

CI runs the suite on Python 3.11, 3.12 and 3.13 with uv, plus a plain `pip install` job.

## Project layout

```
agent_frameworks/
  census.py                 shared tools: population, boundaries, density, map style, plotting
  llm.py                    Anthropic SDK wrapper: model choice, usage counting, refusal handling
  trace.py                  JSON reasoning traces and the common result type
  react.py                  ReAct
  mrkl.py                   MRKL
  cot.py                    chain-of-thought
  multi_agent.py            orchestrator + specialists, native tool use
  react_team_common.py      workers, prompts and tools shared by both ReAct teams
  react_team_custom.py      ReAct team, plain Python
  react_team_langgraph.py   ReAct team, LangGraph
  compare.py                run and compare frameworks
  __main__.py               the map-agents CLI
  data/                     bundled ACS 2022 population snapshot
tests/                      offline suite + opt-in live tests
docs/images/                reference map and the maps from one comparison run
```

## License

MIT. See [LICENSE](LICENSE).
