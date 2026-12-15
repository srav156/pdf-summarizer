from dotenv import load_dotenv
load_dotenv()

from langchain_core.tools import tool
from langchain_anthropic import ChatAnthropic
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END, MessagesState
from langgraph.prebuilt import ToolNode

@tool
def read_pdf(filepath: str) -> str:
    """Reads a PDF file and returns its full text content, concatenated across all pages with no page boundaries preserved. 
    Any numbers appearing in this text (including near the end) are part of the document's content, not reliable page-count data. 
    Use this for full-document summaries or content questions only."""
    loader = PyPDFLoader(filepath)
    docs = loader.load()
    return "\n\n".join(doc.page_content for doc in docs)

@tool
def search_pdf_for_keyword(filepath: str, keyword: str) -> str:
    """Searches a PDF for a specific keyword or term and reports which pages it appears on. Use this when asked whether a specific term or topic is mentioned in a document, rather than a full summary."""
    loader = PyPDFLoader(filepath)
    docs = loader.load()
    matches = []
    for doc in docs:
        if keyword.lower() in doc.page_content.lower():
            page_num = doc.metadata["page"] + 1
            matches.append(f"Found on page {page_num}")
    if matches:
        return f"'{keyword}' found: " + ", ".join(matches)
    return f"'{keyword}' was not found in the document."

@tool
def get_pdf_page_count(filepath: str) -> int:
    """Returns the total, verified number of pages in a PDF file. This is the ONLY reliable way to get a page count. 
    Numbers that appear inside a document's extracted text (such as a printed page number on the last page) are NOT a trustworthy substitute — 
    text extraction can miss pages, merge pages, or include unrelated numbers that look like page counts. 
    Always call this tool for any page count or document length question, even if a number appears elsewhere in content you've already read."""
    loader = PyPDFLoader(filepath)
    docs = loader.load()
    return len(docs)

tools = [read_pdf, search_pdf_for_keyword, get_pdf_page_count]

llm = ChatAnthropic(model="claude-sonnet-5")
llm_with_tools = llm.bind_tools(tools)

system_prompt = SystemMessage(content=(
    "When a question has multiple parts, use the most specific, purpose-built tool "
    "for each part rather than inferring an answer from a different tool's output. "
    "Never estimate a fact (like page count) from raw text if a dedicated tool exists for it."
))

def agent_node(state: MessagesState) -> dict:
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}

tool_node = ToolNode(tools, handle_tool_errors=True)

def should_continue(state: MessagesState) -> str:
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        print(f"[Claude requested tool: {last_message.tool_calls[0]['name']}, args: {last_message.tool_calls[0]['args']}]")
        return "tools"
    print("[Claude gave a final answer, stopping]")
    return END

graph_builder = StateGraph(MessagesState)
graph_builder.add_node("agent", agent_node)
graph_builder.add_node("tools", tool_node)
graph_builder.set_entry_point("agent")
graph_builder.add_conditional_edges("agent", should_continue)
graph_builder.add_edge("tools", "agent")
graph = graph_builder.compile()

question = "Summarize the report in Flight_Delay_Prediction_SibiRavi.pdf and tell me how long it is"
result = graph.invoke({"messages": [system_prompt, HumanMessage(content=question)]})

tool_calls_made = [msg.name for msg in result["messages"] if hasattr(msg, "name") and msg.name in [t.name for t in tools]]
print(f"\n[ACTUAL tools called this run: {tool_calls_made}]")

print(f"\n--- Question: {question} ---")
print("--- Final answer ---")
print(result["messages"][-1].content)
