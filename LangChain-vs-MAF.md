# LangChain vs Microsoft Agent Framework (MAF)

A comparison of the two frameworks' agent APIs, Python versions. Sources: [Docs by LangChain](https://docs.langchain.com) and [Microsoft Learn: Agent Framework](https://learn.microsoft.com/agent-framework/overview/), read through their MCP servers. Written from doc excerpts; I have not run the code, so check the linked pages before relying on a detail.

Back to [Concepts](Concepts.md).

## Comparison

| | **LangChain** | **MAF** |
|---|---|---|
| **Agent entry point** | `create_agent(model, tools, middleware, checkpointer, ...)` | `Agent(client=..., instructions=..., tools=..., middleware=..., context_providers=...)` |
| **Batteries-included agent** | Not separate. You build it from middleware. | `create_harness_agent(...)` adds planning and todos, context compaction, memory, tool approval and observability. |
| **Install** | `pip install -U langchain` (Python 3.11+) | `pip install agent-framework` |
| **Languages** | Python and JS/TS | Python, C# and Go (Go is in preview) |
| **Execution style** | Sync (`invoke`) or async | Async-first (`await agent.run(...)`) |
| **Model access** | Provider strings like `"anthropic:..."`, or a model object | A client object such as `FoundryChatClient`, OpenAI, Anthropic or Ollama |
| **Tools** | `@tool` functions | Plain functions or `@tool`, with `Annotated[..., Field(...)]` for parameter descriptions |
| **Conversation memory** | A checkpointer (`InMemorySaver`) plus a `thread_id` in the config | An `AgentSession` (`agent.create_session()`) passed to `run`, plus context providers such as `InMemoryHistoryProvider` |
| **State** | `AgentState` with `messages`, extended with a custom `state_schema` | Session state and `AgentContext.metadata` |
| **Per-run data** | `context_schema` and `runtime.context` | `function_invocation_kwargs` and `FunctionInvocationContext` |
| **Middleware** | `@before_model`, `@after_model`, `@wrap_model_call`, or an `AgentMiddleware` class | Agent, chat and function middleware, written as `async def f(context, call_next)` |
| **Human approval** | `HumanInTheLoopMiddleware(interrupt_on=...)`, which needs a checkpointer | `ToolApprovalMiddleware` (the harness installs it by default), which needs a session |
| **Loop limits** | Middleware, for example a call counter that jumps to `end` | `max_function_calls` and `max_duration_seconds` on the client, plus `AgentLoopMiddleware` |
| **Multi-agent** | Subagents as tools, handoffs, and agents as nodes in a graph | Workflows, background agents, and workflows wrapped as agents |
| **Orchestration layer** | LangGraph. `create_agent` returns a compiled LangGraph. | The built-in Workflows module (`WorkflowBuilder`, executors, edges) |
| **Observability** | LangSmith | Built-in telemetry spans, OpenTelemetry-style |

## Orchestration (LangGraph vs MAF Workflows)

- **LangGraph:** you use `StateGraph` with `add_node`, `add_edge` and `add_conditional_edges`. State is a shared schema that nodes update.
- **MAF Workflows:** you use `WorkflowBuilder` with executors connected by edges. The edge types are direct, conditional, switch-case, multi-selection (fan-out) and fan-in. Agents passed to the builder are wrapped in an `AgentExecutor` automatically.
- **Both:** a whole agent can sit inside a graph as a node.

## Differences to remember

1. **State:** LangChain keeps state in a graph that a checkpointer saves and restores. MAF keeps it in a session object you pass to each `run`.
2. **Middleware:** LangChain hooks sit around the model call and tool call nodes of the agent loop. MAF middleware wraps the whole run, each model call and each function call, in a pipeline.
3. **Packaging:** LangChain offers a minimal agent and you add behavior with middleware. MAF has a plain `Agent` and a feature-rich harness agent.
4. **Lineage:** MAF is the direct successor to Semantic Kernel and AutoGen. LangChain 1.0 is built on LangGraph.
5. **Choosing between agents and workflows:** both docs say to use an agent for open-ended tasks. Use a workflow or graph when you need explicit control over the steps.
