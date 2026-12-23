# JOSS submission checklist

Based on all author- and reviewer-facing pages of the JOSS documentation
(https://joss.readthedocs.io, checked 5 November 2026, rechecked
21 December 2026): Submitting, Paper
format, Example paper, Policies, Reviewing for JOSS, Review criteria,
Review checklist, Editorial guide, and EditorialBot. `[x]` = done,
`[ ]` = open. Delete this file before the branch is submitted.

## 1. Pre-review gates (failing one means desk rejection; falling short on several can too)

- [x] Repository public for more than six months, with development spread
      over that period, releases, issues, and pull requests (on PyPI since
      March 2025, tags v0.1.1 to v1.0.0).
- [ ] **Research impact evidence**: papers or preprints that use the
      package, other groups that use it, or integration into research
      workflows. "Potential future use is not sufficient." See 3.6.
- [x] Open-source practice signals: issues, pull requests, public
      discussion, **a CONTRIBUTING file, and stated support expectations**.
- [x] Iterative development, not a one-time code dump. JOSS runs automated
      checks on the commit distribution: "A recent repo dump or commits
      concentrated into a short window fails this gate" (Editorial guide).
      The October 2026 work is concentrated, so the history before it
      matters.

## 2. Repository

### 2.1 Basics

- [x] OSI-approved license as a plain-text file (LICENSE, MIT).
- [x] Public, cloneable without registration, open issue tracker, anyone
      can open issues and pull requests.
- [x] Packaged to community standards, `pip install`able (PyPI,
      `pyproject.toml`).
- [x] Installation instructions and dependencies (README,
      `pyproject.toml`).
- [x] Example usage, ideally solving a real analysis problem (README).
- [x] Automated tests with CI (GitHub Actions, Linux/macOS/Windows,
      Python 3.11 to 3.14).

### 2.2 Documentation

- [x] Link the API documentation site from the README (no link yet).
- [x] API documentation: "Good" means all functions documented with
      example inputs and outputs. Check that every public function has an
      Examples section.
- [x] README states the statement of need (problem, audience, relation to
      other work), not only the paper.
- [x] Reviewers must install the package and verify its core
      functionality, but most have no WRDS access. Document in the README
      how to run the full workflow with `"Pseudo Data"` and open data.

### 2.3 Community guidelines (three separate review items)

- [x] `CONTRIBUTING.md`: how to contribute.
- [x] How to report issues or problems (e.g., in `CONTRIBUTING.md` or
      issue templates).
- [x] How to get support (e.g., GitHub Discussions or issues).
- [x] Link all three from the README.
- [x] `CODE_OF_CONDUCT.md` (optional; not a JOSS requirement. The review
      checklist only asks reviewers to confirm the JOSS code of conduct).
- [x] `CITATION.cff` (optional; add the JOSS DOI after acceptance).

### 2.4 Collaboration evidence (reviewers check the commit history)

- [x] Submitting author made substantial contributions, as shown by the
      commit history: Christoph Frey (accounts `chf77` and `dsforecast`,
      about 220 commits) submits from `chf77`.
- [ ] Add the name "Christoph Frey" to the `chf77` GitHub profile, and
      state in the pre-review issue that both accounts are his.
- [ ] Reviewers ask whether the author list "seem[s] appropriate and
      complete"; be ready to explain non-code contributions ("active
      project direction" counts; purely financial or organizational
      contributions do not).
- [x] Code review through pull requests and responses to issues are
      visible (merge via PRs, not only direct pushes to `main`).

### 2.5 Paper branch

- [x] JOSS requires a paper branch to be created from the default branch,
      so that it contains the source. Merge `main` into `joss-paper` before
      submitting.
- [x] Add the Open Journals draft-PDF GitHub Action
      (`.github/workflows/draft-pdf.yml`).
- [x] Check that the first run compiles and read the PDF (Actions tab,
      artifact "paper").
- [x] Move the cross-language check (`alignment_checks/`) into the
      repository, or describe it in the paper so that reviewers can verify
      the claim.

## 3. Paper (`joss/paper.md`, `joss/paper.bib`)

### 3.1 Metadata

- [x] Title as plain text, no backticks.
- [x] Authors with ORCIDs and affiliations (optional: `ror` IDs for the
      universities).
- [x] All co-authors agree to be listed and to be accountable for all
      aspects of the work (confirmed by Chris, 21 December 2026).
- [x] Corresponding author: Christoph Frey (decided 22 December 2026).
- [ ] Set `date` to the submission date (format: `5 November 2026`).

### 3.2 Length and required sections

- [x] 750 to 1,750 words (currently about 1,743; little room left for
      the co-authors' additions, so shorten elsewhere if needed).
- [x] Summary for a diverse, non-specialist audience, without jargon.
- [x] "Statement of need" with exactly this heading (EditorialBot checks
      for it): problem, target audience, relation to other work.
- [x] State of the field with a "build vs. contribute" justification.
- [x] Software design: trade-offs, architecture, why it matters.
- [ ] Research impact statement with evidence (see 3.6).
- [x] AI usage disclosure complete (see 3.7).
- [x] Acknowledgements section.
- [x] Ends with a "References" heading.

### 3.3 Claims to verify (reviewers confirm functional and performance claims)

- [x] "333 datasets from 16 providers" (count with
      `list_supported_datasets()` on 1.1.0, both without "Pseudo Data": 338
      rows and 17 domains including it; recount if the version changes before submission).
- [x] Open Asset Pricing: "212 cross-sectional signals" and "written in
      Python since version 2.0" (openassetpricing.com: 212 predictors;
      signals translated to Python in the October 2025 release, v2.0.0).
- [x] Performance claim on polars: rephrased as a design rationale
      without a performance claim.
- [x] Default screen timing (`timing='formation'`, warning for
      `'every_period'`) matches the code.
- [x] Code example runs on `"Pseudo Data"` with the submitted version
      (checked with 1.1.0 on 22 December 2026; rerun if the version changes).
- [ ] The paper reports no numerical results. If any are added, reviewers
      must be able to reproduce them, including access to the data, so
      WRDS-only results do not work (data sharing policy).

### 3.4 Content risks

- [x] The review criteria state that the paper "should not include
      software documentation such as API functionality". The API bullet
      list in Software design is rewritten as three design decisions.
- [ ] The code example is still API-like; keep it (reviewers value a
      real-world example) unless the editor asks to cut it.

### 3.5 References

- [x] Add numpy (`harris.2020`, Nature) and cite it where the paper
      names numpy.
- [x] DOIs added: `fama.2023` (SSRN 4629613), `walter.2024`
      (SSRN 4164117), polars (Zenodo concept DOI).
- [x] `walter.2024`: SSRN 4164117 circulated as "Non-Standard Errors in
      Portfolio Sorts" (2022); confirm with Patrick Weiss that "Methodological
      Uncertainty in Portfolio Sorts" (2024) is the current title of the
      same paper (confirmed by Chris, 23 December 2026).
- [x] All in-text citations exist in `paper.bib`; no unused or duplicate
      entries.
- [x] Full venue names, no abbreviations.
- [x] polars cited with version 2.1.0; OSAP code updated to v2.1.0.
- [ ] Versions for wrds, yfinance, linearmodels, and pandas-datareader
      (optional; URLs are given). Set them to the versions current at
      submission.
- [x] `frey.2026` updated to the R Journal article (RJ-2026-077, 18(4)).
- [ ] Check that the DOI 10.32614/RJ-2026-077 resolves before submission (404 on
      22 December 2026, article still at proof stage).
- [ ] The editor runs `@editorialbot check references` (checks the DOIs);
      fix any DOI it reports as invalid.
- [ ] Cite all prior similar work; reviewers point out missing tools.

### 3.6 Research impact statement

- [x] Book claim fixed: usage is attributed to tidy-finance.org, not the
      book.
- [x] PyPI downloads with source and date (21,536 by 22 December 2026,
      pepy.tech, including automated installs; pypistats.org shows about
      540 per month without mirrors).
- [x] Copenhagen course Advanced Empirical Finance (setup page has
      students install and test the package).
- [x] Courses at CBS, University of Vienna, and Cambridge added
      (Stefan, 5 November 2026).
- [x] Which of these courses use the Python package: not specified in the
      paper; the courses use the book (Chris, 22 December 2026).
      Names, cut from the paper for length: Advanced Empirical Finance
      (Copenhagen), Computational Finance (LUISS), Investment and Portfolio
      Management (Aalborg University Business School), Financial Modeling
      (University at Buffalo), Applied Bayesian Econometrics (Freiburg),
      Statistik für Finanzmärkte mit Python (TU Chemnitz), Financial
      Econometrics (CBS, Vienna, Cambridge).
- [x] 30 to 45 master's theses at the University of Copenhagen (Stefan).
- [x] Published research citing or using the packages: added Handler,
      Jankowitsch, and Weiss (2026, The Review of Asset Pricing Studies)
      and Schwarz, Walter, and Weiss (2026, Journal of Financial and
      Quantitative Analysis) to `paper.bib` and the paper (confirmed by
      Chris). JOSS sets no number; "Multiple citations, documented
      external users, ..." is rated "Good" (Review criteria).
- [x] Published research by authors outside the team: Luger (2025, Journal
      of Econometrics) and Byun, Kim, and Oh (2025, Journal of Futures
      Markets) refer to Tidy Finance with R for CRSP data.
- [x] Confirm that the Handler and Schwarz papers cite the textbooks, as
      the paper now says (confirmed by Chris, 23 December 2026).
- [x] tidy-finance.org: about 50,000 unique visitors in 30 days
      (Christoph Scheuch); external blog authors (5 of 14 posts).
- [x] Factor library: 22,333 Hugging Face downloads since March 2026 (field
      `downloadsAllTime` of the Hugging Face API, 23 December 2026).
- [x] BSE summer school and VGSF reproducible research workshop
      (2024, 2025) added with links (confirmed by Chris, 6 November 2026).
- [x] Non-author issues and pull requests mentioned (Goyal-Welch fix by
      burksooner, PRs #75/#76; issue #80 by EcoFin; contributors
      BrightBlu and MA-Austin-Burks).
- [x] R package as context: 25,073 CRAN downloads since January 2024
      (cranlogs, to 21 December 2026); factor library available in both.
- [x] Public numbers linked in the paper: PyPI (pepy.tech), CRAN
      (cranlogs), factor library (Hugging Face dataset page, 30-day
      count), Copenhagen course, blog.
- [ ] Update all numbers and dates on the submission date.

### 3.7 AI usage disclosure

- [x] Tools and models with versions, and where they were used (code,
      tests, docs, paper text).
- [x] Nature and scope of the assistance.
- [x] How the quality and correctness of AI-assisted output was verified.
- [x] Statement that the authors reviewed, edited, and validated all
      AI-assisted output and made the core design decisions.
- [x] Every author confirms and adds other tools (e.g., GitHub Copilot).
      An incomplete disclosure counts as an ethical breach. (Confirmed by
      Chris, 22 December 2026.)

### 3.8 Acknowledgements

- [x] Danish Finance Institute (Stefan Voigt), with no role of the sponsor.
- [x] Funding of the other authors, or a statement that there was none
      (all sources are named; confirmed by Chris, 22 December 2026).
- [x] DFF grant 10.46540/6243-00017B covers the JOSS paper, and the 2024 Data
      Lab grant is acknowledged (confirmed by Chris, 22 December 2026).

## 4. Submission form (https://joss.theoj.org/papers/new)

- [ ] Repository URL and branch `joss-paper`. The version is set later by
      the editor (`@editorialbot set v... as version`). The form fields
      themselves were not checked.
- [ ] Disclose related publications: the R Journal submission on the R
      package (`frey.2026`), and explain how the JOSS paper differs.
- [x] Conflicts of interest of all authors (financial, personal,
      professional), or a statement that there are none: none (confirmed by
      Chris, 22 December 2026). State this in the form.
- [ ] Optional: preferred editor; suggested reviewers (do not @-tag them).

## 5. During review (public GitHub issue in openjournals/joss-reviews)

- [ ] Answer reviewer comments within 2 weeks; complete changes within
      4 to 6 weeks, or tell the editor.
- [ ] Reviewers file issues in this repository; fix them there and link
      back to the review issue. Acknowledge reviewer contributions.
- [ ] Regenerate the proof after changes with `@editorialbot generate pdf`
      (listed as an editor step in the Editorial guide).
- [ ] No AI for conversations with editors or reviewers (translation
      only).

## 6. End of review and after acceptance

- [ ] New tagged release if the software changed during review.
- [ ] Archive the release on Zenodo (or figshare) and get a DOI; JOSS
      requires this "before we accept the submission" (Policies). The
      archive author list "should match" the paper; the editor checks the
      title and author list.
- [ ] Post the version number and the archive DOI in the review issue.
- [ ] Proof-read the final proof (author list changes after publication
      are hard).
- [ ] Add the JOSS DOI to `CITATION.cff` and the README.

## Option to consider

pyOpenSci reviews Python packages; a package accepted by pyOpenSci gets a
streamlined JOSS review (the JOSS editor reuses the pyOpenSci review).
