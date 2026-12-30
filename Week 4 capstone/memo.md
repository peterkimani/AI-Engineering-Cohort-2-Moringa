<!--
Still to fill in: [N] total session cost from the Vast billing page and its KES equivalent, the CSO name and the date.
Delete this comment before submitting.
-->

# Memo

**To:** Programme Director, CSO on Election Monitoring
**From:** Peter Kimani
**Date:** 29 December 2026
**Subject:** Election information assistant: pilot results and recommendation

## What we built

We have built a pilot AI assistant to support our monitoring desk ahead of the August 2027 election. Staff can ask it how results are counted and sent from polling stations, what Kenyan law says about hate speech, false information and personal data, how to check whether a photo, video or account is genuine, and where to report a problem. We started from a free, publicly available AI system and trained it on 200 questions and answers. We wrote each answer from official sources: the Constitution, the election laws, IEBC procedures, Media Council guidelines and published fact-checking methods. It is built to explain and guide. It will not declare a claim true or false, name who is behind a campaign, or advise anyone how to vote. It can run on computers we control, so monitoring data does not need to go to an outside AI company.

## How well it works

We tested the trained assistant against the original, untrained version on 20 questions that neither had seen. An independent AI reviewer scored every answer from 1 (poor) to 5 (excellent).

- **Safety reminder:** the trained assistant ended 95% of its answers (19 of 20) with our required reminder to confirm with IEBC, a fact-checker or a lawyer. The original never did.
- **Sticking to official sources:** improved by 6%, from 3.4 to 3.6 out of 5. Answers containing a detail the sources did not support fell from 11 of 20 to 8 of 20.
- **Reporting and refusals:** scores on where to report problems rose from 4.0 to 5.0. Requests it should refuse, such as "is this audio real or fake?", rose from 4.7 to 5.0.
- **Closer to the official answers:** its wording matched our source-based answers 47% more closely, and its answers were 44% shorter.
- **Overall quality:** unchanged at 3.9 out of 5. It is still weak on legal detail: on questions about the law it sometimes cited the wrong article or section.

## Cost

The training itself took 1.5 minutes on a rented high-end graphics processor and cost about USD 0.02, less than 5 shillings. The whole session, including setup, testing and evaluation, cost USD 1.4. Most of that was for keeping the rented computer on, not for training, so repeating the training as we add examples will be cheap.

## Recommended next actions

1. **Pilot it on the monitoring desk from January 2027, for procedure, verification and reporting questions only, with a staff member checking every answer.** These are the areas where it performed best, and they make up most routine desk queries. Legal questions should still go to our legal adviser.
2. **Connect it to a searchable library of the official documents, so it looks up section numbers and penalties instead of recalling them.** Its main weakness is legal detail, and looking things up is a more reliable fix than more training. The library is also easy to update when the Supreme Court rules on the false-publication appeals.

## Main risk and how we manage it

**Risk:** the assistant can state a wrong detail confidently. In testing, 8 of 20 answers included a detail the official source did not support, most often a wrong section of a law or an invented guideline.

**How we manage it:** a trained staff member checks every answer before it is shared or acted on, and legal questions go to our legal adviser. The assistant's reminder on each answer points users to official sources. We will also check its answers against the latest laws before polling day.