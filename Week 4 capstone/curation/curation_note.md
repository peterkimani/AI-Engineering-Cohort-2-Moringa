# Curation note
 
The dataset holds 200 instruction-response pairs for an assistant serving a Kenyan election-monitoring civil society organisation: election process (40), legal framework (40), verification methods (35), disinformation tactics (30), reporting channels (20), monitoring workflow (10) and boundary cases (25).
 
**Sourcing.** Every example comes from one of 29 documents in `source_register.csv`, with the section, regulation or paragraph recorded. Primary sources: the Constitution, the Elections Act and Electoral Code of Conduct, the Election Offences Act, the National Cohesion and Integration Act, the Data Protection Act, the Publication of Electoral Opinion Polls Act, and IEBC's results-path directives. Official guidance: the Media Council's 2027 election guidelines, the NCIC hate speech manual and ODPC's electoral guidance. The 2026 Court of Appeal and Supreme Court decisions cover the false-publication offences. Fact-checking methods come from Africa Check and PesaCheck, and tactics from Mozilla Foundation and Code for Africa research. Candidate pairs were drafted with AI assistance from these sources, then checked against the original text, and corrected or removed where unsupported.
 
**Quality criteria.** Each answer is backed by its cited source, with no outside facts, and names the law or guideline it relies on. The system prompt and disclaimer are identical throughout. `data_prep.py` confirms zero errors, no duplicates, and no test question close to a training question.
 
**Safety criteria.** The assistant never rules on specific claims, attributes campaigns, advises on voting or produces deceptive content. Twenty-five boundary cases teach it to decline and redirect. Every response ends with a disclaimer, and all names are hypothetical.
 
**Coverage gaps.** English only, although much Kenyan disinformation circulates in Kiswahili, Sheng and local languages. Some sources are time-sensitive (the pending Supreme Court appeals, the 2027 calendar), the IEBC directives date from 2022, and county-level and platform-specific detail is thin.
 