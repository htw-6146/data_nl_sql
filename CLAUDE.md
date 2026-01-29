# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

<!-- OPENSPEC:START -->
# OpenSpec Instructions

These instructions are for AI assistants working in this project.

Always open `@/openspec/AGENTS.md` when the request:
- Mentions planning or proposals (words like proposal, spec, change, plan)
- Introduces new capabilities, breaking changes, architecture shifts, or big performance/security work
- Sounds ambiguous and you need the authoritative spec before coding

Use `@/openspec/AGENTS.md` to learn:
- How to create and apply change proposals
- Spec format and conventions
- Project structure and guidelines

Keep this managed block so 'openspec update' can refresh the instructions.

<!-- OPENSPEC:END -->

## Development Commands

### Installation
```bash
# Install dependencies with LangGraph CLI
pip install -e "."
pip install -e ".[dev]"
```

### Running the Server
```bash
# Start LangGraph development server (with hot reload)
langgraph dev

# Start with in-memory checkpointer
pip install "langgraph-cli[inmem]"
```

### Linting and Type Checking
```bash
# Run Ruff linter
ruff check .

# Run MyPy strict type checking
mypy --strict src/

# Auto-fix Ruff issues
ruff check . --fix
```

### Testing
```bash
# Run all unit tests
pytest tests/unit_tests

# Run all integration tests
pytest tests/integration_tests

# Run specific test file
pytest tests/unit_tests/test_configuration.py

# Run with verbose output
pytest -v tests/
```

## Architecture

### Graph Structure
The agent is a LangGraph `StateGraph` using `MessagesState`. The workflow implements a SQL query agent with validation:

1. **list_tables** - Automatically lists available database tables on startup
2. **call_get_schema** - Forces the LLM to call the schema tool with `tool_choice="any"`
3. **get_schema** - ToolNode that retrieves table schemas using `sql_db_schema`
4. **generate_query** - LLM generates SQL queries (no forced tool call, allows natural responses)
5. **should_continue** - Conditional edge: routes to `check_query` if tool_calls present, otherwise END
6. **check_query** - Validates SQL for common mistakes before execution, uses `tool_choice="any"`
7. **run_query** - ToolNode that executes validated queries using `sql_db_query`
8. **Loop** - After `run_query`, returns to `generate_query` until answer is found

### Key Patterns

**Tool Binding**: Tools are bound per-node using `model.bind_tools([tool], tool_choice="any")` to force tool execution, or without `tool_choice` to allow natural responses.

**ToolNode Usage**: LangGraph's `ToolNode` wraps LangChain tools. Extract tools from `SQLDatabaseToolkit` using `next(tool for tool in tools if tool.name == "tool_name")`.

**System Prompts**: Dynamically formatted with database dialect (`{dialect}`) and query limit (`{top_k=5}`). Prepend system messages via `[system_message] + state["messages"]`.

**Message ID Preservation**: In `check_query`, the response ID is set to match the previous message: `response.id = state["messages"][-1].id` to maintain conversation continuity.

### Configuration

- **LLM**: GLM-4.6 via SiliconFlow API (`ChatOpenAI` with custom `base_url`)
- **Database**: MySQL via `SQLDatabase.from_uri()` using SQLAlchemy connection string
- **Toolkit**: `SQLDatabaseToolkit` provides tools: `sql_db_list_tables`, `sql_db_schema`, `sql_db_query`, `sql_db_query_checker`

### File Structure
```
src/agent/
├── __init__.py      # Exports the graph
└── graph.py         # Main graph definition
```

### Important Notes
- The graph always starts by listing tables and fetching schema automatically
- Query validation catches NULL handling, UNION vs UNION ALL, BETWEEN ranges, type mismatches
- DML statements (INSERT, UPDATE, DELETE, DROP) are explicitly blocked via system prompt
- Default query limit is 5 results (`top_k=5`)
- Use `uv` as a faster pip alternative in CI/CD pipelines
