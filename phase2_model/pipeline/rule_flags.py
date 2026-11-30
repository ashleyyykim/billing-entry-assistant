"""Exact rules for the clear-cut flags, used alongside the line classifier (see label_rules.md).

  JUNK      travel, and expense lines (cabs, meals, hotels, airfare, phone and internet charges) with no legal work in them
  CLERICAL  scheduling, filing / serving, calendaring, uploading / downloading, with no legal work in them
  VAGUE     generic material and nothing else ("Review documents", "Review produced documents"), as the rule book lists it

A rule only adds a flag; the classifier still decides VAGUE and MISSING_*. Checked against the labeled training lines,
not against gold.
"""
import re

WORK = re.compile(r"\b(?:draft\w*|revis\w*|review\w*|analy\w*|research\w*|negotiat\w*|advis\w*|prepar\w*|attend\w*|"
                  r"call|calls|conference\w*|confer\w*|meet\w*|discuss\w*|correspond\w*|e-?mails?|memo\w*|motion|brief|"
                  r"letter|agreement|hearing|deposition|interview\w*|strategy|issues?)\b", re.I)
TRAVEL = re.compile(r"^(?:non-?working\s+|local\s+)?travel(?:led|ed|ing)?\b(?!\s+(?:arrangements?|bookings?))", re.I)
EXPENSE = re.compile(r"\b(?:uber|lyft|taxi|cab fare|cab|car service|hotel|lodging|airfare|airplane|flight|train fare|amtrak|"
                     r"mileage|meals?|dinner|lunch|breakfast|ground transportation|transportation|booking fee|"
                     r"long distance telephone|internet|wi-?fi|parking|postage|photocopy\w*|courier)\b", re.I)
# Words that mean an expense even next to a meeting ("Uber to Evercore meeting"), unless the line is about a document
# ("review hotel management agreement").
STRONG_EXPENSE = re.compile(r"\b(?:uber|lyft|taxi|cab fare|car service|airfare|airplane|train fare|amtrak|mileage|"
                            r"booking fee|ground transportation|long distance telephone)\b", re.I)
LEGAL_DOC = re.compile(r"\b(?:agreement|lease|contract|motion|brief|claims?|objection|order|plan|filing|complaint)\b", re.I)
SCHEDULE = re.compile(r"^(?:schedul\w*|reschedul\w*|e-?fil\w*|(?:redact|format)\s+and\s+file|file\s+and\s+serve|"
                      r"fil(?:e|ed|ing)\s+(?:same|the|joinder|notice|certificate|cno|monthly|amended)|serv(?:e|ed|ing)\s+"
                      r"(?:same|the\s+notice|notice|certificate)|calendar\w*|adjust\w*\s+(?:\w+\s+)?calendars?|upload\w*|"
                      r"download\w*|export\w*|bates|post\s+\S+.*\bfor\s+(?:committee\s+)?review|assemble\s+service\s+list|"
                      r"validate\s+production|stage\s+.*productions?)\b"
                      r"|\bupdat\w*\s+(?:the\s+)?(?:case\s+|attorney\s+)?calendars?\b|\bto\s+(?:re)?schedule\b"
                      r"|\b(?:re)?scheduling\s+(?:a\s+|the\s+)?(?:call|meeting|conference)\b", re.I)

GENERIC = re.compile(r"^(?:review(?:ed|ing)?|analy[sz]e[ds]?|analy[sz]ing|read|attention to|work on)\s+"
                     r"(?:the\s+|various\s+|additional\s+|produced\s+|background\s+|related\s+|relevant\s+)*"
                     r"(?:documents|materials|articles|press)\s*\.?$|^document review\s*\.?$", re.I)


def rule_flags(text):
    """-> list of flags these rules add for one (expanded) task line."""
    t = str(text).strip()
    out = []
    if TRAVEL.match(t) or (EXPENSE.search(t) and not WORK.search(t)) or (STRONG_EXPENSE.search(t) and not LEGAL_DOC.search(t)):
        out.append("JUNK")
    if SCHEDULE.search(t) and not re.search(r"\b(?:draft\w*|revis\w*|analy\w*|research\w*|negotiat\w*|advis\w*|finaliz\w*)\b", t, re.I):
        out.append("CLERICAL")
    if GENERIC.match(t):
        out.append("VAGUE")
    return out
