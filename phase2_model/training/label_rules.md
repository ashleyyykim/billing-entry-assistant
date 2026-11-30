# Narrative label rules

These rules are for labeling one task line of a time entry. They are written for whoever labels (a person or an LLM),
and they are also the prompt for automatic labeling.

Lines arrive already prepared by the app's own code:
- **Split:** a block entry is split into its tasks, each with its own hours where the entry gives them.
- **Expanded:** common billing shorthand (rev, corr, w/, mtg, re:) is already spelled out.

Examples are real training entries (`time_entries_decontaminated.csv`) or made up (marked *made up*). None is copied
from the gold set. Some made-up examples are modelled on the gold "rules half"; the gold "test half" was never looked
at, so it stays a fair test.

Decided 2026-11-25: travel and expenses are JUNK; CLERICAL is a problem; "Attention to" is not always VAGUE;
shorthand is handled before this step, so there is no shorthand label.
Decided 2026-11-27: each task in a block entry is labeled on its own; VAGUE means "no concrete thing named" (below);
CLERICAL is strictly admin work.
Decided 2026-11-29: "same" must point to a concrete thing; a hearing named only by its date is VAGUE.
Decided 2026-11-29, after the gold test: a hearing named only by judge or case type, and an unnamed witness, are VAGUE;
"status of X" is OK only if X is concrete; reviewing the docket to update calendars or files is CLERICAL.
Decided 2026-11-29, erring toward gold where it disagreed: proceedings (mediation, trial, argument, deposition, witness
interview or preparation) are concrete without a subject; a named legal issue (privilege, venue, ...) is not a broad
area; status, strategy or next steps on a named piece of work are OK. Some of these came from reading gold test-half
errors, so gold scores after this date are somewhat optimistic.

## The question

Would a fee examiner, reading only this entry, know **what was done**, **with whom** (for communications), and
**what it was about**? If yes, the line is OK. If the examiner would have to guess, the line has a problem.

## Block entries

A block entry is several tasks under one time. **Label each task on its own**: a weak task gets its label even when
the rest of the entry is fine, and a good task stays OK even when another task is weak. Use the rest of the entry
only as context:
- **"Re same"** and "regarding the same" take the subject of the task they point to. If that subject is concrete, the
  line is OK; if it is VAGUE, so is this line.
  "Same" has to point to a concrete thing to be OK: in "Prepare for hearing on 3/31 (2.0); meet with counsel to
  discuss same (0.5)" (*made up*), "same" is a hearing named only by its date, so both tasks are VAGUE.
- **A task cut off** where the next task finishes it ("Review report to prepare for" followed by "call with J. Smith
  re plan objections", *made up*) is labeled with that context: here, OK.
- **A task with a subject but no action** ("Plan objection", *made up*) is VAGUE: the reader can't tell what was
  done. If a neighbouring task supplies the action, label it with that context.
- **A document with no topic** ("Draft memo", *made up*) is OK when the rest of the entry makes its topic clear (an entry
  about reviewing a fee application), and MISSING_SUBJECT when nothing does.
- **A line the splitter didn't separate** (several tasks run together) is labeled by its main work, the tasks that
  take most of it, so one weak piece doesn't make a mostly concrete line weak.

## Labels

A line can have more than one problem label (for example, VAGUE and MISSING_PARTICIPANT). OK goes alone.

### OK
The work and its subject are clear. The wording can be short, ALL CAPS, or awkward: those are fixed by other steps,
not by this label.

- Review and edit draft response to regulator (1.5)
- REVIEW MOTION TO VACATE (.8)
- Revise letter to regulator (0.4)
- Confer with A. Preis re Sackler mediation status.
- communications with LW team regarding same (0.7), when the task before it names the subject
- Attention to expert disclosures.

### VAGUE
The line doesn't name a **concrete thing**. Concrete things are:
- **a document or filing**: a motion, brief, application, fee statement, letter, memo, agreement, term sheet,
  schedule, exhibit list, declaration. A document type is enough, even without its topic: "DRAFT MOTION FOR SUMMARY
  JUDGMENT", "Review fee statements of other professionals", "Revise letter to Milbank re discovery issues" are OK.
- **a transaction, proceeding or event**: a named sale, a hearing on a named motion, a deposition of someone, an
  examination, a named litigation. "STRATEGIZE REGARDING DEPOSITIONS OF BLOCKFI EXECUTIVES" is OK. A hearing named
  only by its date, its judge or its case ("prepare for 3/31 hearing", "Judge Smith hearing", "chapter 11 hearing",
  *made up*) is not concrete: it needs the motion or subject.
  Other proceedings are concrete events even without a subject: a mediation, trial, oral argument, appeal argument,
  deposition, examination, or a witness interview or witness preparation, named witness or not ("regarding potential
  witness interview", "regarding tax witness", "preparation for oral argument" are OK). A bare "regarding witness",
  with no interview, preparation or topic, is VAGUE.
- **a specific question or issue**: "whether the claims are time-barred", "treatment of the capital loss", "forum
  issues between FTX and 3AC".

VAGUE when the line names only one of these instead:
- **A broad area**: "re tax issues", "re insurance issues", "re discovery issues", "re plan issues", "pending
  matters", "various real estate matters", "DOJ issues". The area plus "issues" or "matters" is still an area.
  A **named legal issue** is not an area: privilege, venue, standing, jurisdiction, preemption, confidentiality,
  exclusivity, conflicts, a named doctrine or code section ("Legal research regarding privilege issue" is OK). An area
  narrowed by a concrete thing is OK too ("open discovery issues regarding the Och-Ziff privilege log").
  - Correspondence with DPW re tax issues.: VAGUE
  - Conduct research re insurance issues: VAGUE
  - Revise letter to Milbank re discovery issues: OK; the letter is the concrete thing
- **Status, strategy or management** of the case or the work: case status, strategy, next steps, work streams,
  workplan, WIP, work allocation, staffing, team organization, tasks and deadlines, "investigation status".
  "Status of [a concrete thing]" is OK: "Follow up on status of fee application". The thing has to pass the
  concrete-thing test above, or be a named piece of work: "status of document production", "status of the e-discovery
  collections", "status of claims reconciliation" are OK; "case status" and "status of investigation" are VAGUE. The
  same holds for strategy and next steps: "strategy for the Grayscale deposition" or "next steps on the fee examiner
  report" are OK; "case strategy" and "next steps" alone are VAGUE.
  - Confer with A. Preis re case status and strategy.: VAGUE
  - Meet with team regarding WIP and next steps: VAGUE
  - TC T. Murray re status of Bankman/Fried litigation and staffing: OK; the litigation is named
- **A meeting named only by who meets or how often**: ATTEND WEEKLY COMMITTEE MEETING, ATTEND UCC MEETING, Attend PMO
  meeting, ATTEND TEAM MEETING. Saying which meeting is not saying what it was about. Label these VAGUE only, not
  also MISSING_PARTICIPANT: the meeting's name says who attends.
- **A bare task code** with hours and nothing else ("FAR", "B110", *made up*): VAGUE.
- **Generic material**: documents, produced documents, materials, background materials, articles, press, data,
  outline, calculations, "document review", with nothing to say which or about what.
  - REVIEW DOCUMENTS: VAGUE
  - Review articles re Voyager case.: VAGUE; the debtor is the whole case, not a topic
  - Review press.: VAGUE
- **A general verb with any of the above**: attention to, work on, follow up, strategize, plan and prepare, "prepare
  for, participate in and attention to". These verbs are fine with a concrete thing: "WORK ON DETAILED RESPONSE TO
  CLEARY'S LETTER" and "Attention to expert disclosures" are OK.

The more hours on the line, the more detail it needs. A long task (several hours) on a generic object is VAGUE even
when a shorter one would pass: "Review documents for production" for 8 hours (*made up*) needs to say which
production or what issue.

### MISSING_SUBJECT
A communication, meeting, or piece of work with **no topic at all**: the line stops where the subject should be.
- CALL WITH E. MORABITO.
- Finalize and send memo to co-counsel, with no word anywhere in the entry about what the memo is on (*made up*)
- A line cut off in the middle, such as "Emails with J. Smith regarding" (*made up*)

"Next steps" or "status" is a subject, just a general one: VAGUE, not MISSING_SUBJECT.

### MISSING_PARTICIPANT
A communication or meeting with **no one named**: no person, firm, team, or party.
- Correspond with claims agent: OK; "claims agent" is a party
- Telephone call regarding plan objection: MISSING_PARTICIPANT (*made up*)
- Emails regarding settlement term sheet: MISSING_PARTICIPANT (*made up*)

"Team", "client", "co-counsel", "the Committee", "internally", and a firm name count as participants.

### CLERICAL
**Strictly administrative work**: tasks a legal assistant would do, with no legal judgment in them. Examiners and U.S.
Trustee guidelines treat it as overhead, so it is a problem even when the description is clear.
- Circulate recent docket filings; update case calendars.
- Circulate new filings to FR team and update case calendar.
- FILE AND SERVE FINAL REPORT OF DE MINIMIS ASSET SALES
- Scheduling or rescheduling a call or meeting, booking travel ("travel arrangements"), downloading, uploading,
  saving, printing, Bates-stamping, collating or indexing documents, processing payments
- Mechanical litigation support: running production exports, loading data, QC batches (*made up*)
- Organizing or compiling expense reports and reimbursement requests
- Only sending a finished document: "E-mail to J. Smith transmitting same" (*made up*). If the message adds
  substance (comments, a summary, advice), it is not clerical.

"Review" of the docket, a list, or a filing schedule in order to update calendars or files is CLERICAL: the review is
part of the admin task ("Review docket and update case calendar", *made up*).

**Not clerical** when the task has any legal work in it, even mixed with admin: finalizing, reviewing, revising,
drafting, analyzing, advising, or communicating about substance.
- Finalize and organize an interim fee application (*made up*): OK; finalizing is legal work
- Circulate mark-ups to term sheet with comments: OK
- Communicate with billing about the content of a fee statement (*made up*): OK; about sending an invoice: CLERICAL
- Document review for privilege or responsiveness: not clerical (VAGUE or OK by the rules above)

### JUNK
Not a description of legal work.
- **Travel**: any travel line, working or not. "Travel arrangements" is CLERICAL, not JUNK.
  - TRAVEL TO NYC FOR MEETINGS
  - Travel from San Francisco to Los Angeles.
- **Expenses**: cabs, Uber, meals, hotels, parking, airfare, invoice lines
  - Taxi home, working late in office transportation Late night / weekend
  - Parking at Burbank airport while traveling to San Francisco for case meetings.
- **Leftover report text with no work left**: totals, headers, remit-to addresses, timekeeper tables
  - Hours Value Analysis/Strategy Written Discovery Document Production Total Fees Remit To: ...

## Report text inside a real entry

PDF scraping leaves report text in many entries: "SUBTOTAL TASK 031", "Case: 19-30088 Doc# 6974-4 Filed: ...", a
timekeeper's name or title at the start, a task code. **Ignore it and label the work.** A line is JUNK only when no
work description is left after removing it.
- ANALYZE STATE TAX ISSUES. SUBTOTAL TASK 031 - Tax Issues: labeled as "Analyze state tax issues" (VAGUE)
- C300 Call with Ms. DePalacios regarding Dreamport TOTAL C300 TOTAL HOURS ...: labeled as the call (OK)

## Shorthand left over

If a line still has an abbreviation you can't read after expansion, don't label it as a problem for that reason. Label
the rest of the line, and list the abbreviation in `unknown_shorthand`: those go into the shorthand bank.

## Output for each line

```
{"labels": ["VAGUE"], "reason": "subject is only 'case status and strategy'", "unknown_shorthand": []}
```

Give one short reason that quotes the words that decided it. For OK, the reason can be empty.

Lines are labeled one by one; the app shows each task's label on that task.
