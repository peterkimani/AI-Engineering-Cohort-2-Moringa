# Curation note (draft, about 300 words)

Edit this before submitting. The verification sentence in the second paragraph is only true once you have checked every example.

The dataset holds 200 instruction-response pairs for an assistant serving a Kenyan election-monitoring civil society organisation. The examples are spread across seven categories: election process (40), legal framework (40), verification methods (35), disinformation tactics (30), reporting channels (20), monitoring workflow (10) and boundary cases (25).

Every example comes from one of 29 documents listed in source_register.csv, with the section, regulation or paragraph recorded for each. The primary sources are the Constitution, the Elections Act and its Electoral Code of Conduct, the Election Offences Act, the National Cohesion and Integration Act, the Data Protection Act, the Publication of Electoral Opinion Polls Act, and IEBC's results-path directives. Official guidance comes from the Media Council's 2027 election guidelines, the NCIC hate speech manual and ODPC's electoral guidance. Court of Appeal and Supreme Court decisions from 2026 cover the false-publication offences. Fact-checking methods come from Africa Check and PesaCheck, and disinformation tactics from Mozilla Foundation and Code for Africa research on Kenya. Candidate pairs were drafted with AI assistance from these sources. I then checked each one against the original text and corrected or removed any that the source did not support.

Quality criteria: one source-backed answer per question, with no facts from outside the cited material. Each answer cites the law or guideline it relies on. The system prompt and disclaimer are the same in every example, and data_prep.py confirms there are no duplicate questions.

Safety criteria: the assistant never rules on whether a specific claim is true, never attributes campaigns to named actors, never advises on voting, and never produces deceptive content. The 25 boundary cases teach it to decline and redirect. Every response ends with a disclaimer, and all names in the examples are hypothetical.

Coverage gaps: the dataset is English only, although much Kenyan disinformation circulates in Kiswahili, Sheng and local languages. Some sources are time-sensitive, such as the Supreme Court appeal on sections 22 and 23 and the 2027 calendar. IEBC's results directives date from 2022. There is little platform-specific reporting guidance and no county-level detail.
