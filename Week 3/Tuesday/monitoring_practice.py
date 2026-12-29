import time
from prometheus_client import Counter, Histogram, generate_latest
from instrumented_llm_app import query_llm

# Renamed so they don't collide with the metrics the app already registered
REQUESTS = Counter("practice_llm_requests_total", "Total LLM requests (practice)")
LATENCY  = Histogram("practice_llm_latency_seconds", "LLM request latency (practice)")


def monitored_query(question):
    """
    Run query_llm and record its latency and the request count.

    How it works:
      - time.perf_counter() is read before and after the call; the difference
        is the elapsed time in seconds.
      - LATENCY.observe(elapsed) drops that value into the histogram buckets,
        which is what lets Grafana estimate p50/p95 later.
      - REQUESTS.inc() adds 1 to the counter.
      - try/finally makes sure both are recorded even if query_llm raises, so
        slow or failed calls still appear on the dashboard.
    """
    start = time.perf_counter()
    try:
        return query_llm(question)
    finally:
        LATENCY.observe(time.perf_counter() - start)
        REQUESTS.inc()


answer = monitored_query("What are the clinic's opening hours?")
print(answer)

# Confirm the new metrics exist (this is the same text /metrics would serve)
for line in generate_latest().decode().splitlines():
    if line.startswith("practice_llm"):
        print(line)