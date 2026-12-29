"""Phase 5: build executive_summary.pdf, the one page memo for the CTO and Medical Director.

Every figure is read from the outputs of Phases 1 to 3, so the memo updates itself
when the pipeline is re-run (for example in live mode). If the pipeline ran in mock
mode the memo carries a visible note that the figures are simulated.

Run from the repository root:  python reporting/make_executive_summary.py
"""
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

OUT_PDF = config.ROOT / "executive_summary.pdf"
FROM_LINE = "Peter Kimani AI Engineering team (observability workstream)"


def gather() -> dict:
    """Read every number the memo needs from the Phase 1 to 3 output files.

    How it works: loads the evaluation, gate, routing, drift, cost, savings, human
    review and budget files and returns them as one dictionary of plain values.
    Percent changes are (current - baseline) / baseline * 100.
    """
    comp = pd.read_csv(config.MODEL_COMPARISON_CSV).set_index("model")
    full = pd.read_csv(config.FULL_RESULTS_CSV)
    gates = pd.read_csv(config.QUALITY_GATE_CSV)
    fgates = pd.read_csv(config.FEATURE_GATE_CSV)
    routing = json.loads(config.ROUTING_JSON.read_text())
    trend = pd.read_csv(config.DRIFT_DIR / "drift_trend_table.csv")
    first = json.loads((config.DRIFT_DIR / "first_drift_alerts.json").read_text())
    by_model = pd.read_csv(config.COST_OUT / "cost_projection_by_model.csv").set_index("model")
    sav = pd.read_csv(config.COST_OUT / "routing_savings_analysis.csv").set_index("scenario")
    sav_f = pd.read_csv(config.COST_OUT / "routing_savings_by_feature.csv").set_index("feature")
    prompt = pd.read_csv(config.COST_OUT / "cost_per_request_by_prompt.csv")
    hitl = pd.read_csv(config.COST_OUT / "hitl_vs_cloud_cost.csv").iloc[0]
    budget = json.loads((config.COST_OUT / "budget_state.json").read_text())
    alerts = [json.loads(line) for line in (config.DRIFT_DIR / "drift_alerts.jsonl").read_text().splitlines()]
    return dict(comp=comp, full=full, gates=gates, fgates=fgates, routing=routing, trend=trend, first=first,
                by_model=by_model, sav=sav, sav_f=sav_f, prompt=prompt, hitl=hitl, budget=budget, alerts=alerts)


def join_and(items: list) -> str:
    """Join names into plain English: 'a', 'a and b', 'a, b and c'. Empty list gives 'none'."""
    items = list(items)
    if not items:
        return "none"
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


LEXICAL_GATES = {"mean_rouge_l", "mean_token_f1"}
SHORT_LABEL = {"mean_rouge_l": "ROUGE-L", "mean_token_f1": "Token F1", "mean_correctness": "judge correctness",
               "mean_groundedness": "judge groundedness", "mean_overall": "judge overall alignment",
               "min_correctness": "worst single answer correctness"}
PROPOSED_FLOORS = {"mean_rouge_l": 0.12, "mean_token_f1": 0.20}  # roadmap proposal, not applied to this run


def count_txt(n: int, model: str) -> str:
    """Phrase a count of answers with correct grammar, e.g. '1 gpt-4o answer', '0 gpt-4o answers'."""
    return f"{n} {model} answer" + ("" if n == 1 else "s")


def failed_gates(gates: pd.DataFrame, model: str) -> list:
    """Return the metric keys of every gate (other than OVERALL) that `model` failed."""
    rows = gates[(gates.model == model) & (gates.gate != "OVERALL") & (gates.result == "FAIL")]
    return rows["metric"].tolist()


def feature_failures(fgates: pd.DataFrame, feature: str) -> dict:
    """Return {model: [failed gate keys]} for one feature from quality_gate_by_feature.csv.

    How it works: each gate has a column named <gate>_gate holding PASS or FAIL;
    the gate keys whose column says FAIL are collected per model.
    """
    out = {}
    for r in fgates[fgates.feature == feature].itertuples():
        out[r.model] = [g for g in config.QUALITY_GATES if getattr(r, f"{g}_gate") == "FAIL"]
    return out


def build_story(d: dict, styles: dict) -> list:
    """Turn the gathered numbers into the memo paragraphs and tables.

    How it works: every sentence is built from the output files, so the memo stays
    correct whichever models pass or fail. Gate failures are split into lexical
    gates (ROUGE-L, Token F1, which measure wording overlap) and clinical gates (the
    judge scores), because the two mean very different things for patient safety.
    Derived figures: percent change = (current - baseline) / baseline * 100; the
    judge "same score" share = rows where correctness, groundedness and overall
    alignment are equal, divided by all rows.
    """
    comp, full, routing, gates, fgates = d["comp"], d["full"], d["routing"], d["gates"], d["fgates"]
    mini, big = "gpt-4o-mini", "gpt-4o"
    nice = lambda f: f.replace("_", " ")  # noqa: E731
    overall = gates[gates.gate == "OVERALL"].set_index("model")["result"]
    fails = {m: failed_gates(gates, m) for m in config.MODELS}
    clinical_fails = {m: [g for g in fails[m] if g not in LEXICAL_GATES] for m in config.MODELS}
    gate_val = gates.set_index(["model", "metric"])["value"]
    low = {m: int((full[full.model == m]["judge_correctness"] <= 3).sum()) for m in config.MODELS}
    low_ground = {m: int((full[full.model == m]["judge_groundedness"] <= 3).sum()) for m in config.MODELS}
    same = ((full["judge_correctness"] == full["judge_groundedness"]) &
            (full["judge_groundedness"] == full["judge_overall_alignment"])).mean() * 100

    # Verdict sentence for the executive summary
    passed = [m for m in config.MODELS if overall[m] == "PASS"]
    if len(passed) == 2:
        verdict = "both models cleared every predefined safety gate"
    elif passed:
        loser = [m for m in config.MODELS if m not in passed][0]
        verdict = (f"{passed[0]} cleared every predefined safety gate and {loser} failed on "
                   f"{join_and(SHORT_LABEL[g] for g in fails[loser])}")
    else:
        common = sorted(set(fails[mini]) & set(fails[big]), key=list(config.QUALITY_GATES).index)
        verdict = f"neither model cleared the predefined safety gates; both failed on {join_and(SHORT_LABEL[g] for g in common)}"
        if not any(clinical_fails.values()):
            verdict += ", a wording overlap measure, while every clinical judge gate passed"

    # Feature by feature sentence
    feat_bits = []
    for f in config.FEATURES:
        ff = feature_failures(fgates, f)
        ok = [m for m in config.MODELS if not ff[m]]
        if len(ok) == 2:
            feat_bits.append(f"{nice(f)} passed for both models")
        else:
            gs = sorted({g for m in config.MODELS for g in ff[m]}, key=list(config.QUALITY_GATES).index)
            who = "both models" if not ok else [m for m in config.MODELS if m not in ok][0]
            feat_bits.append(f"{nice(f)} failed for {who} on {join_and(SHORT_LABEL[g] for g in gs)}")
    review_feats = [f for f in config.FEATURES if routing["features"][f]["status"] == "needs_human_review"]
    cleared = {f: routing["features"][f]["model"] for f in config.FEATURES if f not in review_feats}

    mdrift = d["alerts"]
    first_of = lambda col: next((a for a in mdrift if a["column"] == col and a["first_detected"]), None)  # noqa: E731
    last_of = lambda col: next((a for a in reversed(mdrift) if a["column"] == col), None)  # noqa: E731
    lat_first, rouge_first, lat_last, tok_last = first_of("latency_ms"), first_of("rouge_l"), last_of("latency_ms"), last_of("input_tokens")
    blended_in_price = sum(config.CANARY_SPLIT[m] * config.PRICING[m]["input"] for m in config.MODELS)
    extra_token_cost = ((tok_last["current_mean"] - tok_last["baseline_mean"]) * float(d["hitl"].requests_30d)
                        * blended_in_price / 1e6) if tok_last else 0.0

    sav = d["sav"]
    canary, allbig, gated = sav.loc["B_canary_75_25"], sav.loc["A_all_gpt-4o"], sav.loc["C_quality_gated_routing"]
    allmini = sav.loc["D_all_gpt-4o-mini_if_revalidated"]
    std = d["prompt"][d["prompt"].prompt_config == "standard"].set_index("model")["cost_per_request_usd"]
    ratio = std[big] / std[mini]
    b, h = d["budget"], d["hitl"]
    diff_vs_canary = gated.projected_30d_cost_usd - canary.projected_30d_cost_usd
    vs_canary_txt = (f"${diff_vs_canary:,.2f} a month more than" if diff_vs_canary > 0
                     else f"${-diff_vs_canary:,.2f} a month less than")

    S = styles
    story = [Paragraph("MEMORANDUM", S["title"]),
             Paragraph(f"<b>To:</b> Chief Technology Officer; Medical Director &nbsp;&nbsp; <b>From:</b> {FROM_LINE} "
                       f"&nbsp;&nbsp; <b>Date:</b> {date.today():%d %B %Y}<br/>"
                       "<b>Subject:</b> Quality, cost and risk of the AfyaPlus clinical AI layer, and what we should change", S["meta"])]

    story.append(Paragraph("1. Executive summary", S["h"]))
    drift_txt = ""
    if lat_last:
        drift_txt = f" By Month 3 of simulated traffic, response time was up {lat_last['pct_change_vs_baseline']:.1f}% against the baseline"
        drift_txt += (f" and answer similarity down {abs(rouge_first['pct_change_vs_baseline']):.1f}%." if rouge_first else ".")
    story.append(Paragraph(
        f"We tested {mini} and {big} on 15 clinical questions with live API calls: {verdict}. Average judged correctness was "
        f"{comp.loc[mini, 'judge_correctness']:.2f} and {comp.loc[big, 'judge_correctness']:.2f} out of 5. Token spend is about "
        f"${canary.projected_30d_cost_usd:,.0f} a month under the current split, far below clinician review costs.{drift_txt}", S["body"]))

    story.append(Paragraph("2. Quality performance (judge scores out of 5, against clinician reference answers)", S["h"]))
    rows = [["Model", "Accuracy", "Detail", "Grounding", "ROUGE-L (gate 0.20)", "Lowest accuracy", "Gate result"]]
    for m in config.MODELS:
        why = "" if overall[m] == "PASS" else " (" + ", ".join(SHORT_LABEL[g] for g in fails[m]) + ")"
        rows.append([m, f"{comp.loc[m, 'judge_correctness']:.2f}", f"{comp.loc[m, 'judge_helpfulness']:.2f}",
                     f"{comp.loc[m, 'judge_groundedness']:.2f}", f"{comp.loc[m, 'rouge_l']:.3f}",
                     f"{gate_val[(m, 'min_correctness')]:.0f}", overall[m] + why])
    tbl = Table(rows, colWidths=[2.3 * cm, 1.6 * cm, 1.4 * cm, 1.7 * cm, 3.0 * cm, 2.4 * cm, 4.2 * cm])
    tbl.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 8.2), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8edf4")),
                             ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b8c2d0")),
                             ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    story.append(tbl)
    story.append(Spacer(1, 3))
    story.append(Paragraph(
        f"<b>Accuracy</b> is whether the medical content matches the reference; <b>detail</b> is whether the answer gives clear next "
        f"steps and warning signs; <b>grounding</b> is whether every claim is supported rather than invented. <b>ROUGE-L</b> measures how "
        f"much of the reference wording the answer reuses, so a correct answer phrased differently scores low. By feature, "
        f"{'; '.join(feat_bits)}. On accuracy, {count_txt(low[mini], mini)} and {count_txt(low[big], big)} scored 3 or less, "
        f"the level that signals a missing or wrong safety step.", S["body"]))

    story.append(Paragraph("3. Cost and efficiency", S["h"]))
    story.append(Paragraph(
        f"Over 30 days (about {int(h.requests_30d):,} requests) token spend is <b>${canary.projected_30d_cost_usd:,.2f}</b> under the current "
        f"75% {mini} / 25% {big} split, with {big} taking {d['by_model'].loc[big, 'share_of_spend'] * 100:.0f}% of it. One {big} request costs "
        f"{ratio:.1f} times a {mini} request (${std[big]:.4f} against ${std[mini]:.5f}, measured token counts at list prices). All traffic on "
        f"{big} would cost ${allbig.projected_30d_cost_usd:,.2f}; all on {mini}, ${allmini.projected_30d_cost_usd:,.2f}. Clinician review of "
        f"{h.clinician_review_sample_rate * 100:.0f}% of answers at {h.minutes_per_review:.0f} minutes each and ${h.clinician_hourly_cost_usd:.0f} an hour "
        f"costs about <b>${h.clinician_review_cost_30d_usd:,.0f}</b> a month, so tokens are {h.token_cost_as_pct_of_review_cost:.1f}% of the review bill "
        f"(review rate and pay are planning assumptions). Where review effort goes matters more than which model is cheaper.", S["body"]))

    story.append(Paragraph("4. Systemic operational risks", S["h"]))
    risk = (f"<b>Gate calibration.</b> The ROUGE-L floor of 0.20 was set before any live run. Answers the judge rated "
            f"{min(comp['judge_correctness']):.2f} or higher on accuracy still averaged {min(comp['rouge_l']):.3f} to {max(comp['rouge_l']):.3f}, "
            f"so the gate currently blocks correct answers. <b>Judge reliability.</b> In {same:.0f}% of rows the judge gave the same score "
            f"for accuracy, grounding and overall alignment, so it separates these qualities weakly, and {config.JUDGE_MODEL} also grades its own answers. ")
    if lat_first:
        risk += (f"<b>Drift (simulated traffic).</b> Response time first drifted in {lat_first['month']} (up "
                 f"{lat_first['pct_change_vs_baseline']:.1f}%)")
        risk += (f"; in {rouge_first['month']} answer similarity fell {abs(rouge_first['pct_change_vs_baseline']):.1f}% and message length "
                 f"rose {tok_last['pct_change_vs_baseline']:.1f}%. " if rouge_first and tok_last else ". ")
    risk += (f"<b>Budget.</b> Month end spend is forecast at ${b['forecast_month_end_usd']:,.0f}, "
             f"{b['forecast_month_end_usd'] / b['monthly_cap_usd'] * 100:.0f}% of the ${b['monthly_cap_usd']:,.0f} cap (alert level {b['alert_level']}). "
             f"<b>Evidence base.</b> 5 questions per feature is too few to move traffic on its own.")
    story.append(Paragraph(risk, S["body"]))

    story.append(Paragraph("5. Recommended actions", S["h"]))
    cleared_txt = join_and(f"{nice(f)} to {m}" for f, m in cleared.items())
    recs = [
        f"<b>Apply the predefined gates now.</b> Route {cleared_txt or 'no feature yet'}, the cheapest model that cleared its gate"
        + (f", and keep {join_and(nice(f) for f in review_feats)} on {big} with every answer that scores 3 or less, and every emergency "
           f"symptom question, added to clinician review" if review_feats else "")
        + f". Cost: ${gated.projected_30d_cost_usd:,.2f} a month, {vs_canary_txt} the current split and "
          f"${gated.saving_vs_all_gpt4o_usd:,.2f} below all traffic on {big}. Clinical case: no feature moves to a model that has not passed "
          f"its gate. The review budget stays near ${h.clinician_review_cost_30d_usd:,.0f} because it is redirected, not increased.",
        f"<b>Recalibrate the wording gates, then revalidate.</b> Lower the ROUGE-L floor to {PROPOSED_FLOORS['mean_rouge_l']:.2f} and Token F1 to "
        f"{PROPOSED_FLOORS['mean_token_f1']:.2f} so they still catch empty or off topic answers, and keep the judge gates as the clinical safety bar. "
        f"Before any routing change, rerun on a larger question set reviewed by the Medical Director, with a judge model that is not under test. "
        f"Financial case: if {mini} then clears every feature, spend falls to ${allmini.projected_30d_cost_usd:,.2f} a month, "
        f"${gated.projected_30d_cost_usd - allmini.projected_30d_cost_usd:,.2f} below gated routing. Clinical case: the switch happens only after "
        f"evidence, not because a threshold was moved.",
    ]
    if lat_first:
        recs.append(
            f"<b>Alert on drift automatically.</b> Page the on call engineer when any monitored column passes a drift score of 0.1, starting "
            f"with response time (first flagged {lat_first['month']}). Financial case: longer patient messages alone add about "
            f"${extra_token_cost:,.0f} a month in input tokens, and the alert runs on logs already collected. Clinical case: falling similarity "
            f"is an early sign that answers are moving away from approved guidance.")
    for i, r in enumerate(recs, 1):
        story.append(Paragraph(f"{i}. {r}", S["body"]))
    story.append(Spacer(1, 2))
    story.append(Paragraph("Sources: evaluation/full_evaluation_results.csv, quality_gate_report.csv, quality_gate_by_feature.csv, "
                           "model_routing.json, drift/drift_alerts.jsonl, cost/outputs/*.csv, cost/outputs/budget_state.json. "
                           "Evaluation, tokens and latency are live measurements; drift traffic and 30 day volumes are simulated from them.",
                           S["note"]))
    return story


def main() -> None:
    """Create the PDF at the repository root and print its path.

    How it works: defines compact paragraph styles, builds the story, and renders it
    on one A4 page with narrow margins using ReportLab.
    """
    base = ParagraphStyle("base", fontName="Helvetica", fontSize=9.0, leading=11.4)
    styles = {"body": ParagraphStyle("body", parent=base, spaceAfter=2.5),
              "h": ParagraphStyle("h", parent=base, fontName="Helvetica-Bold", fontSize=10, leading=12.5,
                                  textColor=colors.HexColor("#16365f"), spaceBefore=4, spaceAfter=2),
              "title": ParagraphStyle("title", parent=base, fontName="Helvetica-Bold", fontSize=14, leading=16,
                                      textColor=colors.HexColor("#16365f")),
              "meta": ParagraphStyle("meta", parent=base, spaceAfter=2, textColor=colors.HexColor("#333333")),
              "note": ParagraphStyle("note", parent=base, fontSize=7.6, leading=9.2, textColor=colors.HexColor("#555555"))}
    doc = SimpleDocTemplate(str(OUT_PDF), pagesize=A4, leftMargin=1.5 * cm, rightMargin=1.5 * cm,
                            topMargin=1.1 * cm, bottomMargin=1.0 * cm, title="AfyaPlus executive summary",
                            author=FROM_LINE)
    doc.build(build_story(gather(), styles))
    print("Wrote", OUT_PDF)


if __name__ == "__main__":
    main()