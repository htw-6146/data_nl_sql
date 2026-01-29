# Project Context

## Purpose
A SQL query agent built with LangGraph that enables natural language querying of a Chinese HR/personnel database (`人员数据` table). The agent:
- Automatically fetches database schema on startup
- Generates and validates SQL queries before execution
- Supports generating business questions based on schema
- Provides query validation to catch common SQL mistakes
- Uses Chinese language for questions and responses

## Tech Stack
- **Framework**: LangGraph (`>=1.0.0`) for agent orchestration
- **LLM**: GLM-4.6 via SiliconFlow API (`ChatOpenAI` with custom base_url)
- **Database**: MySQL with SQLAlchemy (`mysql+pymysql://`)
- **LangChain**: `langchain-core`, `langchain-openai`, `langchain-community` for tools and integrations
- **Data**: `pandas` for CSV export functionality
- **Python**: `>=3.10`

## Project Conventions

### Code Style
- **Linter**: Ruff with rules for pycodestyle (E), pyflakes (F), isort (I), pydocstyle (D)
- **Type Checking**: MyPy in strict mode
- **Docstrings**: Google convention via pydocstyle
- **Per-file ignores**: Tests directory excludes docstring and update rules
- **Line length**: E501 ignored (long lines allowed)

### Architecture Patterns
- **State Management**: LangGraph `MessagesState` for conversation state
- **Graph Structure**: `StateGraph` with conditional edges and tool nodes
- **Tool Binding**: Per-node tool binding with `tool_choice="any"` to force execution, or without for natural responses
- **ToolNode Usage**: Extract specific tools from `SQLDatabaseToolkit` using `next(tool for tool in tools if tool.name == "...")`
- **System Prompts**: Dynamically formatted with database dialect (`{dialect}`) and query limit (`{top_k=5}`)
- **Message ID Preservation**: Set `response.id = state["messages"][-1].id` to maintain conversation continuity

### Testing Strategy
- **Framework**: pytest with async support (`anyio`)
- **Test Organization**: `tests/unit_tests/` and `tests/integration_tests/`
- **Markers**: `@pytest.mark.anyio` for async tests, `@pytest.mark.langsmith` for LangSmith integration
- **Placeholders**: Current tests are placeholder - TODO: add actual unit tests

### Git Workflow
- Not currently configured as a git repository
- Consider adding `.gitignore` for API keys and sensitive data

## Domain Context
- **Database**: MySQL database named `info` with a `人员数据` (Personnel Data) table
- **Language**: Chinese language support for questions and responses
- **Use Case**: HR/personnel data queries with natural language interface
- **Query Limits**: Default 5 results per query (`top_k=5`)
- **Security**: DML statements (INSERT, UPDATE, DELETE, DROP) are explicitly blocked

## Important Constraints
- **API Key**: Currently hardcoded in `graph.py:25` - should move to environment variables
- **Database Credentials**: Currently hardcoded in `graph.py:29` - should move to secrets
- **DML Blocking**: System prompt explicitly prevents data modification queries
- **Query Validation**: Catches NULL handling, UNION vs UNION ALL, BETWEEN ranges, type mismatches
- **Tool Choice**: Schema fetching uses `tool_choice="any"` to force execution

## External Dependencies
- **SiliconFlow API**: LLM provider for GLM-4.6 model (`https://api.siliconflow.cn/v1`)
- **MySQL Database**: Local database at `localhost:3306`
- **SQLDatabaseToolkit**: LangChain toolkit providing SQL tools
  - `sql_db_list_tables` - List available tables
  - `sql_db_schema` - Get table schema
  - `sql_db_query` - Execute SQL queries
  - `sql_db_query_checker` - Validate SQL syntax
