# streamlit_ui

Simple Streamlit UI that calls `orchestrator_service`.

## Create with uv
```bash
uv init
uv add streamlit httpx python-dotenv
```

## Run
```bash
cp .env.example .env
uv run streamlit run app.py --server.port 8501
```
