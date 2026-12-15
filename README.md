# PDF Summarizer (LangGraph Tool-Calling Agent)

An agent that answers questions about a PDF. Claude decides which tool to call, instead of Python logic making that choice.

## Tools

| Tool | What it does |
|---|---|
| `read_pdf` | Returns the full text, for summaries and content questions |
| `search_pdf_for_keyword` | Reports which pages mention a term |
| `get_pdf_page_count` | Returns the number of pages |

## How it works

1. The question goes to the `agent` node (Claude).
2. If Claude requests tools, the `tools` node runs them and returns the results to `agent`.
3. When Claude requests no more tools, the graph ends with its answer.

Built with LangGraph (`StateGraph`, `MessagesState`, `ToolNode`), LangChain (`ChatAnthropic`) and `PyPDFLoader`.

## Setup (first time only)

Built with Python 3.14. From this folder:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your key:

```
ANTHROPIC_API_KEY=your_key_here
```

## Run

```bash
source venv/bin/activate
python3 multi_tool_agent.py
```

## Ask something else

Edit the `question = ...` line near the bottom of `multi_tool_agent.py`. Name the PDF file in the question, and put that file in this folder.

Example: `"Does Flight_Delay_Prediction_SibiRavi.pdf mention SMOTE, and on which pages?"`

## Notes

- A `DeprecationWarning` about `langchain-community` appears on each run. The script still works.
- The `[Claude requested tool: ...]` line shows only the first tool of a request. `[ACTUAL tools called this run: ...]` lists them all.
- Do not share or commit `.env`.
