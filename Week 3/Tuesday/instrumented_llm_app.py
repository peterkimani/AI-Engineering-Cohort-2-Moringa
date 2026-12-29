import time
from fastapi import FastAPI, Response
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from langchain_openai import ChatOpenAI

app = FastAPI()

REQUEST_COUNT = Counter("llm_requests_total", "Total LLM requests")
LATENCY       = Histogram("llm_response_latency_seconds", "Response latency")

@app.post("/query")
async def query_llm(question: str):
    start = time.time()
    llm      = ChatOpenAI(model="gpt-4o-mini")
    response = llm.invoke(question)
    elapsed  = time.time() - start
    REQUEST_COUNT.inc()
    LATENCY.observe(elapsed)
    return {"answer": response.content}

@app.get("/metrics")
async def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)