# Memo

**To:** Programme Director, CSO on Election Monitoring
**From:** Peter Kimani
**Date:** 29 December 2026
**Subject:** Election information assistant: pilot results and recommendation

## What we built

We built a pilot AI assistant for our monitoring desk ahead of the August 2027 election. Staff can ask it how results are counted and sent from polling stations, what Kenyan law says about hate speech, false information and personal data, how to check whether a photo, video or account is genuine, and where to report a problem. We started from a free, publicly available AI system and trained it on 200 questions and answers written from official sources, including the Constitution, the election laws, IEBC procedures and Media Council guidelines. It explains and guides. It will not declare a claim true or false, name who is behind a campaign, or advise anyone how to vote. It can run on computers we control, so monitoring data stays with us.

## How well it works

We tested the trained assistant against the original version on 20 questions neither had seen. An independent AI reviewer scored each answer from 1 (poor) to 5 (excellent).

- **Safety reminder:** 95% of answers ended with our reminder to confirm with IEBC, a fact-checker or a lawyer, up from 0%.
- **Sticking to official sources:** up 6%, from 3.4 to 3.6 out of 5. Answers with a detail the sources did not support fell from 11 to 8 of 20.
- **Reporting and refusals:** scores for where to report problems rose from 4.0 to 5.0, and for requests it should refuse from 4.7 to 5.0.
- **Overall quality:** unchanged at 3.9 out of 5. It is still weak on legal detail and sometimes cites the wrong article or section.

## Cost

Training took 1.5 minutes and cost about USD 0.02. The whole session, including setup, testing and evaluation, cost USD 1.40. Most of that was for keeping the rented computer on, so retraining as we add examples will be cheap.

## Recommended next actions

1. **Pilot it on the monitoring desk from January 2027 for procedure, verification and reporting questions only, with a staff member checking every answer.** These are its strongest areas and most routine desk queries. Legal questions should still go to our legal adviser.
2. **Connect it to a searchable library of the official documents, so it looks up section numbers and penalties instead of recalling them.** Legal detail is its main weakness, and looking things up is a more reliable fix than more training. The library is also easy to update when the Supreme Court rules on the false-publication appeals.

## Main risk and how we manage it

**Risk:** the assistant can state a wrong detail confidently. In testing, 8 of 20 answers included a detail the official source did not support, most often a wrong section of a law or an invented guideline.

**Mitigation:** a trained staff member checks every answer before it is shared or acted on, legal questions go to our legal adviser, and the reminder on each answer points users to official sources. We will recheck its answers against the latest laws before polling day.