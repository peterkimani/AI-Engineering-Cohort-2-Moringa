"""
Source register for the Kenyan election information-integrity dataset.

Each entry is one authoritative document an example was written from.
'kind' separates primary law and official guidance from fact-checker
methodology and published research, so the curation note can report
how much of the dataset rests on each.
"""

ACCESSED = "2026-12-29"

SOURCES = {
    "S01": {
        "title": "Constitution of Kenya, 2010",
        "publisher": "National Council for Law Reporting (copy hosted by FAO FAOLEX)",
        "url": "https://faolex.fao.org/docs/pdf/ken127322.pdf",
        "kind": "primary law",
    },
    "S02": {
        "title": "Elections Act, No. 24 of 2011 (Revised Edition 2016), incl. Second Schedule Electoral Code of Conduct",
        "publisher": "National Council for Law Reporting (copy hosted by International IDEA)",
        "url": "https://www.idea.int/sites/default/files/codesofconduct/Elections%20Act%2024%20of%202011%20Kenya.pdf",
        "kind": "primary law",
        "note": "2016 revision. Check sections 39 and 44A against the 2022 revised edition on Kenya Law (Election Laws (Amendment) Act No. 34 of 2017).",
    },
    "S03": {
        "title": "IEBC directives: Election Result Path and Complementary Mechanism, 9 August 2022 General Election",
        "publisher": "Independent Electoral and Boundaries Commission",
        "url": "https://www.iebc.or.ke/uploads/resources/eoCHxhumTD.pdf",
        "kind": "official guidance",
        "note": "Issued for 2022. Check for updated 2027 directives before submission.",
    },
    "S04": {
        "title": "Election Offences Act, No. 37 of 2016 (Revised Edition 2017)",
        "publisher": "National Council for Law Reporting (copy hosted by IEBC)",
        "url": "https://www.iebc.or.ke/uploads/resources/WGyprRea6E.pdf",
        "kind": "primary law",
    },
    "S05": {
        "title": "National Cohesion and Integration Act, No. 12 of 2008 (Revised Edition 2019)",
        "publisher": "National Council for Law Reporting (copy hosted by Policy Vault Africa)",
        "url": "https://policyvault.africa/wp-content/uploads/policy/KEN951.pdf",
        "kind": "primary law",
    },
    "S06": {
        "title": "Enforcing the Law on Hate Speech: Police Training Manual (2017)",
        "publisher": "National Cohesion and Integration Commission with IFES",
        "url": "https://ifes.org/sites/default/files/migrate/kenya_-_hate_speech_manual.pdf",
        "kind": "official guidance",
    },
    "S07": {
        "title": "Bloggers Association of Kenya (BAKE) v Attorney General & 6 others [2026] KECA 430 (KLR), judgment of 6 March 2026",
        "publisher": "Court of Appeal of Kenya (Kenya Law)",
        "url": "https://new.kenyalaw.org/akn/ke/judgment/keca/2026/430/eng@2026-03-06/source.pdf",
        "kind": "case law",
    },
    "S08": {
        "title": "Speaker, National Assembly v BAKE & 6 others, Application E011 of 2026 [2026] KESC 55 (KLR), ruling of 17 July 2026",
        "publisher": "Supreme Court of Kenya",
        "url": "https://supremecourt.judiciary.go.ke/wp-content/uploads/2026/07/The-Speaker-National-Assembly-v-The-Bloggers-Association-of-Kenya-BAKE-6-others-Application-E011-of-2026-Ruling-17th-July-2026.pdf",
        "kind": "case law",
    },
    "S09": {
        "title": "Computer Misuse and Cybercrimes Act in Kenya: what still stands",
        "publisher": "Takwimu (explainer)",
        "url": "https://takwimu.co.ke/library/computer-misuse-and-cybercrimes-act-kenya",
        "kind": "secondary explainer",
        "note": "Secondary source. Confirm the 2 July 2026 High Court ruling on Kenya Law before relying on it.",
    },
    "S10": {
        "title": "Data Protection Act, No. 24 of 2019",
        "publisher": "Kenya Gazette Supplement (copy hosted by ODPC)",
        "url": "https://www.odpc.go.ke/wp-content/uploads/2024/02/TheDataProtectionAct__No24of2019.pdf",
        "kind": "primary law",
    },
    "S11": {
        "title": "Guidance Notes for Electoral Purposes",
        "publisher": "Office of the Data Protection Commissioner",
        "url": "https://www.odpc.go.ke/wp-content/uploads/2024/02/ODPC-Guidance-Notes-for-Electoral-Purposes.pdf",
        "kind": "official guidance",
    },
    "S12": {
        "title": "Publication of Electoral Opinion Polls Act, No. 39 of 2012",
        "publisher": "National Council for Law Reporting (copy hosted by Policy Vault Africa)",
        "url": "https://www.policyvault.africa/wp-content/uploads/policy/KEN1024.pdf",
        "kind": "primary law",
    },
    "S13": {
        "title": "Guidelines for Election Coverage, Kenya 2027 (incl. appendix of IEBC key dates)",
        "publisher": "Media Council of Kenya",
        "url": "https://mediacouncil.or.ke/sites/default/files/downloads/Guidelines%20for%20Election%20Coverage%202027_0.pdf",
        "kind": "official guidance",
    },
    "S14": {
        "title": "IEBC 2027 election calendar (as reported)",
        "publisher": "Citizen Digital, The Standard, The Star (reporting IEBC announcements of June and August 2026)",
        "url": "https://citizen.digital/article/countdown-to-2027-iebc-unveils-full-election-timetable-from-primaries-to-polling-day-n385160",
        "kind": "news report of official notice",
        "note": "Replace with the IEBC Gazette notice if you can obtain it.",
    },
    "S15": {
        "title": "How we work (fact-checking process)",
        "publisher": "Africa Check",
        "url": "https://africacheck.org/about-us/how-we-work/",
        "kind": "fact-checker methodology",
    },
    "S16": {
        "title": "How we rate claims",
        "publisher": "Africa Check",
        "url": "https://www.africacheck.org/how-we-fact-check/how-we-rate-claims",
        "kind": "fact-checker methodology",
    },
    "S17": {
        "title": "How PesaCheck works (methodology)",
        "publisher": "PesaCheck / Code for Africa",
        "url": "https://pesacheck-ui.dev.codeforafrica.org/about/methodology",
        "kind": "fact-checker methodology",
        "note": "Fetched from a Code for Africa staging domain. Check the same page on pesacheck.org.",
    },
    "S18": {
        "title": "GUIDE: How to spot cheap, out-of-context and deepfake videos",
        "publisher": "Africa Check",
        "url": "https://africacheck.org/factsheets/guide-how-to-spot-cheap-out-of-context-and-deepfake-videos/",
        "kind": "fact-checker methodology",
    },
    "S19": {
        "title": "GUIDE: Africa Check's tips for spotting AI-generated images and videos",
        "publisher": "Africa Check (republished copy)",
        "url": "https://za.hive-mind.community/blog/733,africa-checks-tips-for-spotting-ai-generated-images-and-videos",
        "kind": "fact-checker methodology",
        "note": "Republished copy. Cite the original on africacheck.org (tag: artificial-intelligence).",
    },
    "S20": {
        "title": "GUIDE: How to verify a Twitter account",
        "publisher": "Africa Check",
        "url": "https://www.africacheck.org/fact-checks/guides/guide-how-verify-twitter-account",
        "kind": "fact-checker methodology",
    },
    "S21": {
        "title": "GUIDE: How to verify images on your smartphone",
        "publisher": "Africa Check (Raymond Joseph)",
        "url": "https://africacheck.org/fact-checks/guides/guide-how-verify-images-your-smartphone",
        "kind": "fact-checker methodology",
    },
    "S22": {
        "title": "Malicious actors: five ways to detect coordinated electoral disinformation campaigns",
        "publisher": "Code for Africa (published in Daily Maverick, 5 March 2024)",
        "url": "https://www.dailymaverick.co.za/article/2024-03-05-malicious-actors-five-ways-to-detect-coordinated-electoral-disinformation-campaigns/",
        "kind": "published research",
    },
    "S23": {
        "title": "Inside the shadowy world of disinformation for hire in Kenya (2021)",
        "publisher": "Mozilla Foundation (O. Madung and B. Obilo)",
        "url": "https://www.mozillafoundation.org/en/blog/fellow-research-inside-the-shadowy-world-of-disinformation-for-hire-in-kenya/",
        "kind": "published research",
    },
    "S24": {
        "title": "How to Manipulate Twitter and Influence People: Propaganda and the Pandora Papers in Kenya (2021)",
        "publisher": "Mozilla Foundation (O. Madung and B. Obilo)",
        "url": "https://www.mozillafoundation.org/en/blog/new-research-in-kenya-disinformation-campaigns-seek-to-discredit-pandora-papers/",
        "kind": "published research",
    },
    "S25": {
        "title": "AI-powered disinformation: deepfakes, detection technology and the weaponisation of doubt",
        "publisher": "Africa Check",
        "url": "https://www.africacheck.org/fact-checks/blog/ai-powered-disinformation-deepfakes-detection-technology-and-weaponisation-doubt",
        "kind": "fact-checker methodology",
    },
    "S26": {
        "title": "New evidence of thriving disinformation industry on Twitter worrying as Kenya gears for elections",
        "publisher": "Africa Check (reporting a Mozilla Foundation investigation)",
        "url": "https://africacheck.org/fact-checks/blog/new-evidence-thriving-disinformation-industry-twitter-worrying-kenya-gears",
        "kind": "published research",
    },
    "S27": {
        "title": "Help us fight hate speech ahead of 2027 elections, IEBC boss tells media (24 November 2026)",
        "publisher": "The Star (reporting IEBC chairperson remarks)",
        "url": "https://www.the-star.co.ke/news/2026-11-24-iebc-to-media-help-us-fight-hate-speech-ahead-of-2027",
        "kind": "news report of official statement",
    },
    "S28": {
        "title": "Media Council warns against unauthorised opinion polls ahead of by-elections",
        "publisher": "People Daily (reporting MCK advisory)",
        "url": "https://peopledaily.digital/news/media-council-warns-against-unauthorised-opinion-polls-ahead-of-by-elections/amp",
        "kind": "news report of official statement",
    },
    "S29": {
        "title": "Debunking photo-fakes: advice for image verification (Africa Check remarks at Global Fact-Checking Summit)",
        "publisher": "journalism.co.uk",
        "url": "https://www.journalism.co.uk/debunking-photo-fakes-advice-for-image-verification/",
        "kind": "published research",
    },
}
