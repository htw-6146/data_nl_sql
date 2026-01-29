"""LangGraph SQL Query Agent with Parallel CSV Question Processing."""

import os
import ast
from datetime import datetime
from typing import Annotated, List, Literal, TypedDict
from operator import add

import pandas as pd
from langchain.messages import AIMessage, HumanMessage, SystemMessage
from langchain_community.utilities import SQLDatabase
from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send, interrupt, Command
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver

# =============================================================================
# Configuration
# =============================================================================
# LLM Configuration - load from environment variables
model = ChatOpenAI(
    model=os.getenv("LLM_MODEL", "zai-org/GLM-4.6"),
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL", "https://api.siliconflow.cn/v1"),
)

# Database Configuration - load from environment variables
db_user = os.getenv("DB_USER", "root")
db_password = os.getenv("DB_PASSWORD")
db_host = os.getenv("DB_HOST", "localhost")
db_name = os.getenv("DB_NAME", "info")
db_uri = f"mysql+pymysql://{db_user}:{db_password}@{db_host}/{db_name}"
db = SQLDatabase.from_uri(db_uri)

from langchain_community.agent_toolkits import SQLDatabaseToolkit

toolkit = SQLDatabaseToolkit(db=db, llm=model)
tools = toolkit.get_tools()

get_schema_tool = next(tool for tool in tools if tool.name == "sql_db_schema")
get_schema_node = ToolNode([get_schema_tool], name="get_schema")

run_query_tool = next(tool for tool in tools if tool.name == "sql_db_query")
run_query_node = ToolNode([run_query_tool], name="run_query")

# =============================================================================
# State Definitions
# =============================================================================

class OverallState(TypedDict):
    """Main graph state - tracks overall workflow."""
    messages: Annotated[List, add_messages]  # Message history
    questions: List[dict]  # List of questions from CSV
    results: Annotated[List[dict], add]  # Accumulate results from parallel processing
    csv_path: str  # Path to the generated questions CSV file

class QuestionState(TypedDict):
    """State for processing a single question."""
    messages: Annotated[List, add_messages]  # Schema context + query history
    question_data: dict  # The question being processed
    results: Annotated[List[dict], add]  # Result to be added to parent results
    loop_count: int  # Track number of query generation iterations

# Input state - what the user needs to provide
class InputState(TypedDict):
    """Input state - only requires a simple string input."""
    input: str  # Simple user input string

# =============================================================================
# Main Graph Nodes
# =============================================================================

def call_get_schema(state: OverallState):
    """Convert user input to message and get the schema for the 人员数据 table."""
    messages = []

    # Convert user input to message if input field exists
    if "input" in state and isinstance(state.get("input"), str):
        user_message = HumanMessage(content=state["input"])
        messages.append(user_message)

    # Create tool call to get schema
    tool_call = {
        "name": "sql_db_schema",
        "args": {"table_names": "人员数据"},
        "id": "get_schema_123",
        "type": "tool_call",
    }
    tool_call_message = AIMessage(content="", tool_calls=[tool_call])
    messages.append(tool_call_message)

    return {"messages": messages}

def generate_business_questions(state: OverallState):
    """Generate business questions based on the schema and save to CSV."""
    # Get schema from messages
    schema_content = ""
    for msg in state["messages"]:
        if hasattr(msg, "content") and "CREATE TABLE" in msg.content:
            schema_content = msg.content
            break

    # System prompt for generating questions
    question_prompt = f"""
你是一个专业的业务分析师。根据以下数据库表结构，生成100个口语化的业务查询问题。

表结构：
{schema_content}

要求：
1. 问题必须是口语化的，像用户实际会问的那样
2. 每个问题涉及至少2-3个不同维度的复合条件（如：年龄+性别+职级、学历+部门+入职时间等）
3. 问题要多样化，覆盖不同的字段组合
4. 只返回问题列表，每行一个问题，格式：序号. 问题
5. 不要重复相同类型的问题
6. 问题示例：
   - 80后正处级男干部有哪些？
   - 本科学历且在技术部门工作超过5年的员工是谁？
   - 35岁以下的女副科长有哪些人？
   - 研究生学历且去年绩效考核为优秀的员工有哪些？

请直接输出2个问题，每行一个：
"""

    response = model.invoke([HumanMessage(content=question_prompt)])

    # Parse questions from response
    questions = []
    for line in response.content.strip().split('\n'):
        line = line.strip()
        if line and (line[0].isdigit() or line.startswith('-') or line.startswith('•')):
            question = line
            if '. ' in question:
                question = question.split('. ', 1)[1]
            elif '- ' in question:
                question = question.split('- ', 1)[1]
            elif '• ' in question:
                question = question.split('• ', 1)[1]
            questions.append(question.strip())

    questions = [q for q in questions if q][:100]

    # Create DataFrame and save to CSV
    output_dir = "generated_questions"
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = f"{output_dir}/business_questions_{timestamp}.csv"

    df = pd.DataFrame({
        "id": range(1, len(questions) + 1),
        "question": questions
    })
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')

    return {"csv_path": csv_path}

def read_questions_csv(state: OverallState) -> dict:
    """Read questions from the CSV just generated by generate_business_questions."""
    csv_path = state.get("csv_path")

    if not csv_path or not os.path.exists(csv_path):
        return {"questions": []}

    # Read CSV
    df = pd.read_csv(csv_path, encoding='utf-8-sig')
    questions = df.to_dict("records")

    return {"questions": questions}

def route_to_questions(state: OverallState) -> List[Send]:
    """Route to question_subgraph for each question in parallel using Send."""
    questions = state.get("questions", [])

    if not questions:
        return []

    sends = []
    for question in questions:
        # Create state for each question
        question_state = {
            "messages": state["messages"],  # Include schema context
            "question_data": question,
            "results": [],
            "loop_count": 0  # Initialize loop counter
        }
        sends.append(Send("question_subgraph", question_state))

    return sends

def should_aggregate(state: OverallState) -> Literal["aggregate_results"]:
    """After each subgraph completes, always route to aggregate_results."""
    # Always route to aggregate_results, let it decide if we're done
    return "aggregate_results"

def check_if_done(state: OverallState) -> Literal["aggregate_results", END]:
    """Check if aggregate_results returned messages (completion) or empty state (continue waiting)."""
    messages = state.get("messages", [])
    # If the last message is from aggregate_results (contains summary), we're done
    if messages:
        last_msg = messages[-1]
        if hasattr(last_msg, 'content') and "处理完成" in str(last_msg.content):
            return END
        if hasattr(last_msg, 'content') and "没有结果需要保存" in str(last_msg.content):
            return END
    # Otherwise, continue waiting by routing back to aggregate_results
    return "aggregate_results"

def aggregate_results(state: OverallState) -> dict:
    """Aggregate all processed question results and save to final CSV."""
    questions = state.get("questions", [])
    results = state.get("results", [])

    # Check if all questions have been processed
    if not questions or len(results) < len(questions):
        # Not all questions done yet, return empty to continue waiting
        return {}

    if not results:
        result_message = AIMessage(content="没有结果需要保存")
        return {"messages": [result_message]}

    # Create DataFrame from results
    df = pd.DataFrame(results)

    # Ensure correct column order
    df = df[["id", "question", "sql_statement", "execution_result"]]

    # Save to CSV
    output_dir = "generated_questions"
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_csv = f"{output_dir}/question_results_{timestamp}.csv"
    df.to_csv(output_csv, index=False, encoding='utf-8-sig')

    # Summary statistics
    success_count = sum(1 for r in results if r.get("sql_statement") and r.get("execution_result") and "错误" not in str(r.get("execution_result", "")))

    summary = f"""处理完成！
- 总问题数: {len(results)}
- 成功处理: {success_count}
- 结果保存至: {output_csv}"""

    result_message = AIMessage(content=summary)
    return {"messages": [result_message]}

# =============================================================================
# Question Subgraph Nodes
# =============================================================================

generate_query_system_prompt = """
你是一个专门与 SQL 数据库交互的智能助手。
根据用户的问题，创建一个语法正确的 {dialect} 查询来执行，
然后查看查询结果并返回答案。

**重要**：SQL 查询必须且只能 SELECT `姓名` 列，不要查询其他任何列。
除非用户明确指定要获取的结果数量，否则请将查询结果限制在最多 {top_k} 条。

禁止对数据库执行任何 DML 语句（INSERT、UPDATE、DELETE、DROP 等）。
""".format(
    dialect=db.dialect,
    top_k=5,
)

def q_generate_query(state: QuestionState):
    """Generate SQL query from question OR generate final answer from results."""
    messages = state["messages"]
    current_loop_count = state.get("loop_count", 0)
    question_data = state.get("question_data", {})

    # Check if we've exceeded the loop limit
    if current_loop_count >= 10:
        # Interrupt and ask user to modify the question
        modified_question = interrupt({
            "action": "modify_question",
            "message": f"问题已循环处理 {current_loop_count} 次仍未得到满意结果。请修改问题或取消。",
            "current_question": question_data.get("question", ""),
            "question_id": question_data.get("id", ""),
        })

        # If user provides a modified question, update it
        if isinstance(modified_question, str) and modified_question.strip():
            question_data["question"] = modified_question
            # Reset loop count to give the modified question a fresh start
            current_loop_count = 0
        elif isinstance(modified_question, dict):
            if "question" in modified_question:
                question_data["question"] = modified_question["question"]
                current_loop_count = 0
            # Check if user wants to cancel
            if modified_question.get("action") == "cancel":
                # Save result indicating cancellation
                result = {
                    "id": str(question_data.get("id", "")),
                    "question": question_data.get("question", ""),
                    "sql_statement": "",
                    "execution_result": "用户取消处理"
                }
                return {"results": [result], "loop_count": 0}

    system_message = SystemMessage(content=generate_query_system_prompt)
    llm_with_tools = model.bind_tools([run_query_tool])
    response = llm_with_tools.invoke([system_message] + messages)

    return {
        "messages": [response],
        "loop_count": current_loop_count + 1,
        "question_data": question_data
    }

check_query_system_prompt = """
你是一个注重细节的 SQL 专家，仅审核以下常见错误，不得查询表结构、表名及字段定义。
请仔细检查以下 {dialect} 查询中的常见错误，包括：
- 在 NULL 值上使用 NOT IN
- 在应该使用 UNION ALL 的地方使用了 UNION
- 使用 BETWEEN 处理排他范围
- 谓词中的数据类型不匹配
- 标识符引号问题
- 函数参数数量不正确
- 数据类型转换错误
- 连接使用了错误的列

如果存在上述任何错误，请重写查询。如果没有错误，
请直接输出原始查询。

检查完成后，你将调用相应的工具来执行查询。
""".format(dialect=db.dialect)

def q_check_query(state: QuestionState):
    """Validate the generated SQL query."""
    messages = state["messages"]

    if not messages:
        return {"messages": []}

    last_message = messages[-1]

    if not hasattr(last_message, 'tool_calls') or not last_message.tool_calls:
        return {"messages": []}

    tool_call = last_message.tool_calls[0]
    user_message = HumanMessage(content=tool_call["args"]["query"])
    system_message = SystemMessage(content=check_query_system_prompt)

    llm_with_tools = model.bind_tools([run_query_tool])
    response = llm_with_tools.invoke([system_message, user_message])
    response.id = last_message.id

    return {"messages": [response]}

def q_should_continue(state: QuestionState) -> Literal["q_check_query", "q_save_result"]:
    """Check if we should continue to query validation or save the result."""
    messages = state["messages"]
    last_message = messages[-1]
    if not last_message.tool_calls:
        return "q_save_result"
    else:
        return "q_check_query"

def q_extract_result(state: QuestionState):
    """Extract SQL and result after query execution."""
    question_data = state.get("question_data", {})
    messages = state["messages"]

    sql_statement = ""
    execution_result = ""

    # Find the last sql_db_query tool call
    last_tool_call_id = None
    for msg in reversed(messages):
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for tc in msg.tool_calls:
                if tc.get("name") == "sql_db_query":
                    sql_statement = tc.get("args", {}).get("query", "")
                    last_tool_call_id = tc.get("id")
                    break
            if last_tool_call_id:
                break

    # Find the ToolMessage that corresponds to the last sql_db_query tool call
    if last_tool_call_id:
        for msg in reversed(messages):
            if hasattr(msg, 'type') and msg.type == "tool":
                if hasattr(msg, 'tool_call_id') and msg.tool_call_id == last_tool_call_id:
                    raw_result = str(msg.content)
                    # Parse and format the result
                    execution_result = format_query_result(raw_result)
                    break

    if not execution_result:
        execution_result = "无执行结果"

    result = {
        "id": str(question_data.get("id", "")),
        "question": question_data.get("question", ""),
        "sql_statement": sql_statement,
        "execution_result": execution_result
    }

    return {"results": [result]}

def format_query_result(raw_result: str) -> str:
    """Format SQL query result from list of tuples to Chinese enumeration."""
    try:
        # Parse the string representation of list of tuples
        result_list = ast.literal_eval(raw_result)

        if not result_list:
            return "无结果"

        # Extract names from tuples
        names = []
        for item in result_list:
            if isinstance(item, tuple) and len(item) > 0:
                names.append(str(item[0]))
            elif isinstance(item, str):
                names.append(item)

        # Join with Chinese comma '、'
        return '、'.join(names)
    except (ValueError, SyntaxError):
        # If parsing fails, return original result
        return raw_result

# =============================================================================
# Build Question Subgraph
# =============================================================================

def build_question_subgraph():
    """Build the subgraph for processing a single question."""
    q_builder = StateGraph(QuestionState)

    # Add nodes
    q_builder.add_node("q_generate_query", q_generate_query)
    q_builder.add_node("q_check_query", q_check_query)
    q_builder.add_node("q_run_query", run_query_node)
    q_builder.add_node("q_save_result", q_extract_result)

    # Add edges
    q_builder.add_edge(START, "q_generate_query")
    q_builder.add_conditional_edges("q_generate_query", q_should_continue)
    q_builder.add_edge("q_check_query", "q_run_query")
    q_builder.add_edge("q_run_query", "q_generate_query")  # LOOP BACK
    q_builder.add_edge("q_save_result", END)

    # Add checkpointer for interrupt support
    checkpointer = MemorySaver()
    return q_builder.compile(checkpointer=checkpointer)

question_subgraph = build_question_subgraph()

# =============================================================================
# Build Main Graph
# =============================================================================

builder = StateGraph(OverallState, input_schema=InputState)

# Add all nodes
builder.add_node("call_get_schema", call_get_schema)
builder.add_node("get_schema", get_schema_node)
builder.add_node("generate_business_questions", generate_business_questions)
builder.add_node("read_questions_csv", read_questions_csv)
builder.add_node("question_subgraph", question_subgraph)
builder.add_node("aggregate_results", aggregate_results)

# Main workflow
builder.add_edge(START, "call_get_schema")
builder.add_edge("call_get_schema", "get_schema")
builder.add_edge("get_schema", "generate_business_questions")
builder.add_edge("generate_business_questions", "read_questions_csv")

# Fan out to parallel question processing using Send
builder.add_conditional_edges("read_questions_csv", route_to_questions, ["question_subgraph"])

# After each subgraph completes, route to should_aggregate
# This creates a loop: question_subgraph → should_aggregate → aggregate_results → should_aggregate
# The loop continues until aggregate_results returns messages (signaling completion)
builder.add_conditional_edges("question_subgraph", should_aggregate)
builder.add_conditional_edges("aggregate_results", check_if_done)

graph = builder.compile()
