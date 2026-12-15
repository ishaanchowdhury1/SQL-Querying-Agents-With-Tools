# SQL Querying Agents With Tools

A LangGraph AI agent that answers questions about a SQLite database in plain English. You ask a question, the agent looks at the table layout, writes the SQL, runs it, and explains the result. No SQL knowledge needed.

**Live demo:** https://sql-query-agent-tool.streamlit.app/
You need your own OpenAI API key. Paste it in the sidebar. It is used only for your session and is never saved in the code or on disk.

## How it works

```
User Question
      │
      ▼
   Agent  ◄────►  Tools (get_schema, execute_sql)
      │
      ▼
 Final Answer
```

1. The agent calls `get_schema` to see the tables and columns.
2. It checks the real values in text columns (for example the exact spelling of `Completed`).
3. It writes a SQL query and runs it with `execute_sql`.
4. It answers in short, plain English. You can open "Show agent steps" to see every step.

## Features

- Plain English to SQL with an agent that uses tools
- Streaming view of the agent's steps
- Example questions in the sidebar
- Clear error messages for a wrong key, no credit or no connection

## Safety

- The SQL tool accepts a **single `SELECT` query** and nothing else
- The database connection is **read-only**, so a bad question cannot change or delete data
- Each query returns at most 50 rows, and the agent stops after 15 steps
- The OpenAI key goes straight into your session's model and is not saved anywhere

## Run it locally

You need Python 3.10 or newer.

```bash
git clone https://github.com/ishaanchowdhury1/SQL-Querying-Agents-With-Tools.git
cd SQL-Querying-Agents-With-Tools
pip install -r requirements.txt
streamlit run sql_app.py
```

Open http://localhost:8501 and enter your OpenAI API key in the sidebar.

## Sample database

- `Users` (5 rows): `id, name, email, signup_date`
- `Orders` (4 rows): `id, user_id, amount, status, order_date`. Status is `Pending`, `On the way` or `Completed`.

Questions to try:

- How many users have not placed any orders?
- What is the total revenue from completed orders?
- Which user has spent the most?
- Show all pending orders with user names.
- What is the average order amount?

## Tech stack

| Library | Purpose |
|---------|---------|
| langgraph | Agent graph and tool loop |
| langchain-core | Tool definitions |
| langchain-openai (GPT-4o-mini) | The model |
| streamlit | Web page |

## Project structure

```
├── sql_app.py          # Streamlit web page
├── sql_agents.py       # Agent, tools and database setup
├── requirements.txt    # Python dependencies
└── README.md
```

## Limitations

- It works on the built-in sample database only, not on your own database yet.
- Answers come from an AI model, so check the SQL in "Show agent steps" before trusting a number.
- Each question uses your own OpenAI credit.

## License

MIT License. See the `LICENSE` file.

## Author

Ishaan Chowdhury · [@ishaanchowdhury1](https://github.com/ishaanchowdhury1)
