"""
AfyaPlus Cost Calculator
Estimates monthly OpenAI API costs for the AfyaPlus Health assistant
running on GPT-4o-mini.
"""


def estimate_monthly_cost(avg_input_tokens, avg_output_tokens,
                          daily_messages, days_per_month=30):
    """
    Estimate the monthly OpenAI API cost for AfyaPlus on GPT-4o-mini.

    What it does:
        Takes the average tokens per message (split into input and output),
        the number of messages handled per day, and the number of days in the
        billing month, then returns a breakdown of the projected cost.

    How the calculation works:
        1. Total messages for the month = daily_messages * days_per_month.
        2. Total input tokens  = monthly_messages * avg_input_tokens.
           Total output tokens = monthly_messages * avg_output_tokens.
        3. OpenAI prices GPT-4o-mini per 1,000,000 tokens, so each token
           total is divided by 1_000_000 to convert it into "millions of
           tokens", then multiplied by the per-million price:
               input_cost  = (total_input_tokens  / 1e6) * $0.15
               output_cost = (total_output_tokens / 1e6) * $0.60
        4. total_cost = input_cost + output_cost.
        5. cost_per_message = total_cost / monthly_messages, a useful unit
           economics figure for the CTO.

    Args:
        avg_input_tokens (int):  Average prompt (input) tokens per message.
        avg_output_tokens (int): Average completion (output) tokens per message.
        daily_messages (int):    Number of messages handled per day.
        days_per_month (int):    Billing days in the month (default 30).

    Returns:
        dict: monthly_messages, input_cost, output_cost, total_monthly,
              and cost_per_message.
    """
    # GPT-4o-mini pricing, expressed as US dollars per 1,000,000 tokens.
    INPUT_PRICE_PER_M = 0.15
    OUTPUT_PRICE_PER_M = 0.60

    # Scale the daily volume up to a full month.
    monthly_messages = daily_messages * days_per_month

    # Total tokens consumed over the month, split by direction.
    total_input_tokens = monthly_messages * avg_input_tokens
    total_output_tokens = monthly_messages * avg_output_tokens

    # Convert raw token counts into "per million" units, then apply the price.
    input_cost = (total_input_tokens / 1_000_000) * INPUT_PRICE_PER_M
    output_cost = (total_output_tokens / 1_000_000) * OUTPUT_PRICE_PER_M

    # Combined spend and the per-message unit cost.
    total_cost = input_cost + output_cost
    cost_per_message = total_cost / monthly_messages

    return {
        "monthly_messages": monthly_messages,
        "input_cost": input_cost,
        "output_cost": output_cost,
        "total_monthly": total_cost,
        "cost_per_message": cost_per_message,
    }


if __name__ == "__main__":
    # Test: 5,000 messages/day, averaging 100 input + 150 output tokens.
    result = estimate_monthly_cost(
        avg_input_tokens=100,
        avg_output_tokens=150,
        daily_messages=5000,
    )

    print("--- AfyaPlus Monthly Cost Estimate (GPT-4o-mini) ---")
    print(f"Monthly messages: {result['monthly_messages']:,}")
    print(f"Input cost:       ${result['input_cost']:.2f}")
    print(f"Output cost:      ${result['output_cost']:.2f}")
    print(f"Total monthly:    ${result['total_monthly']:.2f}")
    print(f"Cost per message: ${result['cost_per_message']:.6f}")