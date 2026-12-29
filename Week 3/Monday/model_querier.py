# model_querier.py
# Thin wrapper that sends a clinical question to an OpenAI chat model and returns
# its text answer. This is the component the evaluation pipeline calls to generate
# the responses (hypotheses) that the lexical suite, LLM judge, and perplexity
# filter then score. Keeping querying separate from scoring lets the pipeline swap
# or compare models (for example gpt-4o-mini vs gpt-4o) without touching the metrics.

from langchain_openai import ChatOpenAI  # LangChain wrapper around OpenAI chat models
from langchain_core.messages import HumanMessage, SystemMessage  # Chat message roles

# Fixed system prompt that sets the assistant's role and output constraints. Keeping
# it constant across models means any score differences come from the models, not
# from different instructions. The length limit keeps answers comparable and cheap.
SYSTEM_PROMPT = (
    "You are a clinical triage assistant for the AfyaPlus healthcare ecosystem. "
    "Answer questions clearly and concisely. Be specific about clinical metrics, "
    "timelines, and triage protocols. Keep your answer to 2-4 sentences."
)


def query_model(model_name: str, question: str) -> str:
    """
    Send one question to an OpenAI chat model and return its answer as plain text.

    What it does:
        Builds a two-message conversation (the fixed system prompt plus the user's
        question), calls the model once, and returns the response string.

    How it works:
        temperature=0 makes the output as deterministic as possible, so the same
        question gives the same answer on repeated runs. This matters for a fair,
        reproducible evaluation. max_tokens=300 caps the reply length (and cost),
        which fits the 2-4 sentence instruction in the system prompt.

    Args:
        model_name: the OpenAI model id to query (e.g. "gpt-4o-mini" or "gpt-4o").
        question:   the clinical question to ask.

    Returns:
        The model's answer text (response.content).
    """
    # Create the model client with deterministic, length-capped settings.
    llm = ChatOpenAI(model=model_name, temperature=0, max_tokens=300)
    # Order matters: system role first (instructions), then the user's question.
    messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=question)]
    # One synchronous call to the model.
    response = llm.invoke(messages)
    # response is a message object; .content is the plain string answer.
    return response.content