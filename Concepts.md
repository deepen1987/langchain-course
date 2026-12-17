# Concepts

My working glossary for LLM apps and agents. It grows over time.

## Contents

1. [LLM Fundamentals](#1-llm-fundamentals)
2. [LLM Architecture](#2-llm-architecture)
3. [Prompt](#3-prompt)
4. [Prompt Engineering](#4-prompt-engineering)
5. [ReAct Agent](#5-react-agent)
6. [RAG](#6-rag)
7. [Evals](#7-evals)
8. [Cost](#8-cost)
9. [Web Crawling for Agents](#9-web-crawling-for-agents)
10. [Generative UI (Chat)](#10-generative-ui-chat)
11. [Applications](#11-applications)
12. [Agent](#12-agent)
13. [MCP (Model Context Protocol)](#13-mcp-model-context-protocol)

See also: [LangChain vs Microsoft Agent Framework (MAF)](LangChain-vs-MAF.md)

---

## 1. LLM Fundamentals

A Large Language Model predicts the next token from the tokens before it. Everything else is built on that loop.

- **Token:** the unit the model reads and writes (a word or part of a word). Limits and pricing are counted in tokens.
- **Context window:** the maximum tokens the model can attend to in one call, shared by input and output.
- **Inference:** running the trained model to produce output, one token at a time.
- **Temperature / top-p:** control randomness. Lower is more repeatable, higher is more varied.
- **Hallucination:** fluent output that is not true or not supported by the input.
- **Stateless:** the model keeps nothing between calls. "Memory" is whatever you send again.
- **Tool calling:** the model returns a structured request to call a function; your code runs it.

## 2. LLM Architecture

Most current LLMs are transformer-based.

- **Tokenizer:** turns text into token IDs.
- **Token embeddings + position information:** turn IDs into vectors that also carry order.
- **Self-attention:** lets each token weigh the other tokens it can see.
- **Feed-forward layers:** transform each position; attention and feed-forward blocks are stacked many times.
- **Decoder-only:** the common design for text generation; each token sees only earlier tokens.
- **Training stages:** pre-training (next-token prediction), then post-training (instruction tuning, preference or reinforcement learning).
- **Variants to know:** Mixture of Experts (only some weights run per token), reasoning models (spend extra tokens thinking before answering).

## 3. Prompt

The input the model conditions on.

- **System prompt:** role, rules and tone that apply to the whole conversation.
- **User message:** the current request.
- **Assistant message:** earlier model replies.
- **Tool message:** the result of a tool call.
- **Context:** documents, examples or data added to the prompt.
- **Prompt template:** a reusable prompt with variables (`PromptTemplate`, `ChatPromptTemplate` in LangChain).

## 4. Prompt Engineering

Designing the input so the output is reliable.

- **Be specific:** state the task, audience, constraints and what "done" looks like.
- **Zero-shot / few-shot:** no examples, or a few input-output examples.
- **Chain of thought:** ask for step-by-step reasoning. Reasoning models do much of this on their own.
- **Structured output:** ask for a schema (JSON, Pydantic) instead of free text.
- **Delimiters:** separate instructions from data with tags or sections.
- **Prompt chaining:** split a big task into smaller calls.
- **Context engineering:** choose what goes into the context window, not just how it is worded.
- **Iterate with evals:** test prompt changes against the same examples (see [Evals](#7-evals)).

## 5. ReAct Agent

**Reason + Act:** the model alternates between deciding and doing until it can answer.

1. **Reason:** decide what is needed next.
2. **Act:** call a tool.
3. **Observe:** read the result.
4. Repeat, or give the final answer.

- Needs a stop condition (max iterations) to avoid endless loops.
- Good tool names and descriptions matter, because the model picks tools from them.
- In LangChain v1, `create_agent` builds this loop on top of LangGraph.
- Diagram: see [Agent Graph](#121-agent-graph).

## 6. RAG

**Retrieval-Augmented Generation:** fetch relevant information at query time and give it to the model, so answers can use private or recent data.

### 6.1 Architecture

| Type | How it works | Trade-off |
|------|--------------|-----------|
| **2-Step RAG** | Always retrieve, then generate | Simple, fast, predictable; not flexible |
| **Agentic RAG** | The agent decides when and how to retrieve | Flexible; latency and cost vary |
| **Adaptive RAG** | Routes each question to a retrieval strategy, such as a vector store or web search | Uses different sources when appropriate; routing adds a model call |
| **Self-RAG** | Evaluates retrieved evidence and/or its draft answer, then revises, retrieves again or abstains when needed | Can improve grounding; adds grading calls and may need retries |
| **Corrective RAG (CRAG)** | Grades retrieved documents and supplements weak or irrelevant retrieval with another source, often web search | Recovers from poor retrieval; adds retrieval and grading work |

These labels describe different design choices and can overlap. **Adaptive RAG** is about choosing whether and where to retrieve. **Self-RAG** is about evaluating evidence and the answer during generation. A pipeline that grades retrieved documents and falls back to web search is often described as corrective RAG; answer-grounding checks and retries add self-correction, but are not by themselves the full Self-RAG method that uses explicit reflection signals to decide whether to retrieve, use evidence or revise.

In this project, the router selects the vector store or web search (Adaptive RAG). Retrieved documents are graded, and weak retrieval triggers web search; generated answers are checked for grounding and relevance (corrective/self-corrective steps). Describe it as a full **Self-RAG** implementation only if it also implements the Self-RAG reflection and retrieval decisions intended by that method.

#### Adaptive RAG

The system chooses a retrieval path based on the question. The routes and retrieval strategies depend on the application.

![Adaptive RAG](static/diagrams/adaptive-rag.png)

#### Self-RAG

The system reflects on the need for retrieval, the quality of evidence and the draft answer. It can retrieve again, revise or abstain based on those checks.

![Self-RAG](static/diagrams/self-rag.png)

### 6.2 Store (indexing)

Load → Split → Embed → Store

#### Data Ingestion
- Load sources (files, PDFs, web pages, databases, SaaS tools) with **document loaders**.
- A LangChain `Document` has `page_content` and `metadata`.
- Clean the text and keep metadata (source, page, date, access rights) for filtering and citations.

#### Text Splitters
Break documents into pieces small enough to retrieve and fit in context.
- `RecursiveCharacterTextSplitter`: the usual default; tries paragraphs, then lines, then words.
- `TokenTextSplitter`: splits by token count.
- Markdown, HTML and code splitters: follow the document's structure.
- Try it: [LangChain Text Splitter Playground](https://langchain-text-splitter.streamlit.app/)

#### Chunking Strategies
- **Fixed size:** simple; can cut ideas in half.
- **Recursive:** respects natural boundaries where it can.
- **Structure-based:** by heading, section or function.
- **Semantic:** split where the meaning changes.
- **Parent-child:** search small chunks, return the larger parent.
- **Overlap:** repeat some text between neighbors to keep context.
- Chunk size is a trade-off: small is precise but loses context; large keeps context but adds noise. Measure it.

#### Embeddings
- A vector of numbers that represents meaning; similar texts land close together.
- Use the **same embedding model** for indexing and querying.
- Changing the model means re-embedding everything.

#### Vector Stores
- Store vectors and search by similarity. Examples: Pinecone, FAISS, Chroma, pgvector.
- **Store the original text with the vector.** Embedding is effectively one-way: you can't reliably turn a vector back into its text.
- Store metadata too, for filtering.

### 6.3 Retrieve

Query → Embed → Search → Add results to the prompt → Generate

#### Embedding
- The query is embedded with the same model used at indexing.

#### Search
- **Semantic search:** nearest neighbors by meaning (cosine similarity, dot product or distance).
- **Keyword search (BM25):** matches exact terms; good for names, IDs and error codes.
- **Hybrid search:** semantic + keyword. This is about search, and is different from Hybrid RAG.
- **Top-k:** how many chunks to return.
- **MMR:** balances relevance with variety, to avoid near-duplicates.
- **Reranking:** a second model reorders the top results.
- **Metadata filtering:** narrow by source, date or permissions.

## 7. Evals

Repeatable tests for output quality, since the same input can give different output.

- **Offline evals:** run a fixed dataset before shipping.
- **Online evals:** score real traffic.
- **Graders:** code checks (exact match, schema), LLM as judge, human review.
- **RAG metrics:** context precision and recall (retrieval); faithfulness and answer relevance (generation).
- **Agent evals:** right tools, right arguments, sensible path, task completed.
- **Also track:** latency, cost, failure rate.
- **Tools:** LangSmith, Ragas.

## 8. Cost

- Cost is roughly input tokens × input price + output tokens × output price. Output usually costs more.
- Agents multiply cost: each step is another call, often resending the history.
- **Ways to reduce it:**
  - Prompt caching for repeated prefixes
  - A smaller model for simple steps (model routing)
  - Shorter context: trim or summarize history, retrieve fewer chunks
  - Cap output length and agent iterations
  - Batch APIs for work that can wait
- Measure cost per task, not only per call.

## 9. Web Crawling for Agents

Getting live web content into an agent.

- **Search:** find pages for a query (e.g. Tavily).
- **Scrape / extract:** turn one page into clean text or Markdown.
- **Crawl / map:** follow links across a site.
- **Browser automation:** for pages that need JavaScript or interaction (e.g. Playwright).
- **Site guides for LLMs** ([llmstxt.org](https://llmstxt.org)):
  - **`llms.txt`:** a Markdown file at a site's root or subpath with a short, curated list of a site's key pages for LLMs. A proposal, not a formal standard.
  - **`llms-full.txt`:** a non-spec convention where the full docs are in one file, for pasting into a prompt.
- **Cautions:** respect `robots.txt` and site terms; treat page text as untrusted, since it can carry prompt injection.

## 10. Generative UI (Chat)

The chat returns interface components, not only text.

- The model picks a component and fills its data, usually through a tool call or structured output.
- The frontend renders it: table, chart, form, card.
- Stream partial results so the UI updates as the model works.
- Prefer a fixed set of approved components over running model-written code.

## 11. Applications

### 11.1 LLM as Judge
A model grades another model's output against a rubric.

- Used for evals, guardrails and retry decisions.
- Give clear criteria, and check the judge against human labels.

**Open question:** can decision models like **Jev** handle tool calling and agentic RAG retrieval decisions?

Notes as of December 2026:
- Jev (from TypeSafe AI) returns a **choice**, a **yes/no probability** ("Noul") or a **score**. It does not generate text.
- So it can plausibly help choose *which* tool or *whether* to retrieve; an LLM is still needed to write queries, free-text arguments and the answer.
- Research is early (preprints) and mixed: [delegating agent decisions](https://arxiv.org/pdf/2611.39088) helped in some setups and hurt in others.
- As a [RAG claim judge](https://arxiv.org/pdf/2610.20634), it matched a frontier LLM's accuracy at far lower cost on 495 claims, but passed more unsupported claims.
- Verdict: still open. Test on my own data before relying on it.

### 11.2 Simple LLM Calls
One prompt, one response: summarize, classify, extract, translate.

### 11.3 LLM + Vector Store (RAG Apps)
2-Step RAG: document Q&A, support bots, documentation search.

### 11.4 Agentic RAG Apps
The agent chooses sources, rewrites queries and retrieves again if the results are weak.

### 11.5 Agent + Vector Store
The vector store acts as long-term memory or a knowledge tool.

- **Multi-level agents:** agents that plan, break work into tasks and execute them.
  - **AutoGPT:** goal-driven loop with tools and memory.
  - **BabyAGI:** creates, prioritizes and runs a task list.
  - **GPT-Engineer:** generates a codebase from a written spec.

## 12. Agent

A model that decides its own steps and uses tools to reach a goal.

### 12.1 Agent Graph

The flow is defined as a graph: **nodes** do work, **edges** say what runs next, and **conditional edges** let the agent choose the path by reasoning.

**LangGraph**
- The graph has a **shared state**.
- Each node reads it and returns **updates** to it; reducers control how updates merge.
- Checkpointers save state, so a run can resume or pause for a human.

**Microsoft Agent Framework (MAF) workflows** work differently
- Nodes are **executors**, and **edges** route **typed messages** between them.
- Data mainly travels in the messages. Shared state is available through the workflow context for data that is impractical to pass along.
- Runs in **supersteps**; a state update is visible to other executors from the next superstep.
- Docs: [workflows](https://learn.microsoft.com/agent-framework/workflows/workflows), [state](https://learn.microsoft.com/agent-framework/workflows/state)

**Example: the ReAct loop** (Start → Agent ⇄ Act → End), shown with LangGraph-style shared state

![Agent graph](static/diagrams/agent-graph.png)

### 12.2 Reflection Agent

Evaluates the final answer against your acceptance criteria and triggers a retry if it falls short. This continues until the model decides it is good, or a max retry threshold is hit.

- **Generate:** write a draft.
- **Reflect:** critique it (same or different model).
- **Retry:** revise using the feedback.
- **Trade-off:** generally slow, because multiple LLM calls add latency and cost.
- **Use when:** quality matters more than speed and the criteria are clear.

![Reflection agent](static/diagrams/reflection-agent.png)

### 12.3 Reflexion Agent

Reflection plus **memory** and **external feedback**: the agent writes down what went wrong and uses that on the next attempt ([Shinn et al., 2023](https://arxiv.org/abs/2303.11366)).

- **Actor:** produces the answer or takes actions.
- **Evaluator:** scores the result (tests, rules, environment signal or LLM).
- **Self-reflection:** turns the score and history into written lessons.
- **Memory:** keeps those lessons for later attempts. The model weights do not change.
- **LangGraph course version:** draft with self-critique and search queries → run tools → revise with citations, up to a max number of loops.
- **Use when:** there is a real feedback signal, such as failing tests or missing facts.

![Reflexion agent](static/diagrams/reflexion-agent.png)

## 13. MCP (Model Context Protocol)

An open protocol that lets AI apps connect to tools and data through one standard interface, instead of a custom integration per tool ([modelcontextprotocol.io](https://modelcontextprotocol.io)). Think of it as a USB-C port for LLM apps.

**Architecture**
- **Host:** the AI app the user runs (Claude Desktop, Claude Code, an IDE, your own agent).
- **Client:** lives inside the host and keeps one connection to one server.
- **Server:** a program that exposes capabilities, either local or remote.
- Messages use **JSON-RPC 2.0**. A connection starts with a handshake where both sides declare what they support.

**What a server exposes (primitives)**
- **Tools:** functions the model can call (search, query a DB, create a ticket). Model-controlled.
- **Resources:** read-only data identified by a URI (files, records, docs). Application-controlled.
- **Prompts:** reusable prompt templates the user can pick. User-controlled.

**What a client can offer back**
- **Sampling:** the server asks the host's model for a completion.
- **Roots:** the host tells the server which files or directories it may work in.
- **Elicitation:** the server asks the user for more input.

**Transports**
- **stdio:** the host launches the server as a local subprocess. Simple, good for local tools.
- **Streamable HTTP:** a remote server over HTTP, usually with OAuth-based authorization.

**With agents and LangChain**
- MCP tools are discovered at runtime (`tools/list`) and called like any other tool (`tools/call`), so an agent can use them without custom glue code.
- `langchain-mcp-adapters` converts MCP tools into LangChain tools, so a ReAct agent or LangGraph graph can use them. `MultiServerMCPClient` connects to several servers at once.
- **Function calling vs MCP:** function calling is how a model asks to run a tool. MCP standardizes where the tools come from and how they are described and run.

**Debugging**
- **[MCP Inspector](https://modelcontextprotocol.io/docs/2026-07-28/tools/inspector):** an interactive developer tool for testing and debugging MCP servers, where you can connect to one and list and call its tools, resources and prompts without a full host app. Source code: [modelcontextprotocol/inspector](https://github.com/modelcontextprotocol/inspector).

**Cautions**
- Tool descriptions and results are untrusted input and can carry prompt injection.
- Install only servers you trust, give them least privilege, and keep a human approval step for risky actions.

---

*Diagram sources are the `.mmd` files in `static/diagrams/`. To regenerate one:*
`mmdc -i name.mmd -o name.png -c theme.json -b white -s 2 -w 1400`
