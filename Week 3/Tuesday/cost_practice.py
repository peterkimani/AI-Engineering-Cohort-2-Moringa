from cost_model import calculate_cost

USD_TO_KSH = 130
MODEL = "gpt-4o-mini"
DAYS_PER_MONTH = 30

# (feature, prompt_tokens, completion_tokens) for one day's calls
calls = [("triage", 220, 90), ("scheduling", 150, 40), ("faq", 300, 120)]


def cost_calls(calls: list, model: str) -> list:
    """
    Price each call and return (feature, cost_usd) pairs.

    How it works: passes each call's prompt and completion token counts to
    calculate_cost, which applies the model's input and output per-token rates.
    """
    return [(name, calculate_cost(model, p_tok, c_tok)) for name, p_tok, c_tok in calls]


def project_monthly_ksh(daily_usd: float, days: int = DAYS_PER_MONTH,
                        rate: float = USD_TO_KSH) -> float:
    """
    Project a daily USD spend to a monthly Shilling figure.

    How it works: daily_usd x days gives the monthly USD total, which is then
    multiplied by the exchange rate to convert to Ksh.
    """
    return daily_usd * days * rate


if __name__ == "__main__":
    per_call = cost_calls(calls, MODEL)

    # Per-call breakdown
    for name, cost in per_call:
        print(f"{name:11} ${cost:.6f}")

    # Sum the day, then project to 30 days in Ksh
    daily_usd = sum(cost for _, cost in per_call)
    monthly_ksh = project_monthly_ksh(daily_usd)

    print(f"\nDaily   ${daily_usd:.6f}")
    print(f"30-day  ~Ksh {monthly_ksh:,.2f}")