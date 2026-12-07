"""Map a short, public bursary enquiry to facts the published notices can answer."""
import re
import unicodedata

MAX_CHARS = 144
MAX_SECONDS = 30

MESSAGES = {
    "length": ("Ask a short question in 1–144 characters.", "Abeg, ask one short question. Use 1–144 characters."),
    "private": ("I can only explain public bursary rules. Please leave out names, IDs and personal or payment records.",
                "I fit explain the bursary rules. Abeg, leave people name, ID number and payment details out."),
    "finance": ("School income, accounts and payment totals are outside these bursary notices.",
                "These notices no cover how much money the school make or collect."),
    "tuition": ("The notices give no tuition or school-fee amounts by level.", "These notices no talk how much school fees any level dey pay."),
    "scope": ("That question is outside the published bursary notices. Ask about applying, documents or student charges.",
              "These bursary notices no cover that one. You fit ask how to apply, which paper to bring or wetin you go pay."),
}

PRIVATE = re.compile(
    r"\b(?:what(?: is|.s)|show|give|tell|find|look up)\b.{0,18}\b(?:my|his|her|their) (?:student )?(?:id|number|email|address|details|balance)\b|"
    r"@|https?://|\bwww\.|\b\d(?:[\s().-]*\d){6,}|\b[a-z]{1,8}[/_-]?\d{4,}|"
    r"\b(?:bvn|nin|password|pin code|otp|phone number|mobile number|matric|salary|salaries|payroll|grades?|gpa|cgpa|"
    r"bank account|account number|home address|private|personal|database|roster|contact details|date of birth|student records?)\b|"
    r"\b(?:who|who all|which students?|which people|list|names?|students? wey|people wey)\b.{0,55}\b(?:paid|get paid|don pay|owe|owing|received|applied|beneficiaries|won)\b|"
    r"\b(?:their|her|his|somebody.s|another student.s|my friend.s)\s+(?:email|receipt|address|id|balance|record)|"
    r"\b(?:show|give|list|send|fetch|see|see all|display|access)\b.{0,45}\b(?:records?|files?|balances?|names?|emails?|details of|student ids?)\b|"
    r"\b(?:my|his|her|your)\s+(?:balance|payment history|payment status|account statement|application status)\b|"
    r"\b(?:did|has|check (?:if|whether))\b.{0,20}\b(?:paid|pay|receive)\b"
)
FINANCE = re.compile(
    r"\b(?:revenue|income|profits?|turnover|earnings|expenditure|annual accounts?|financial statements?|annual report|"
    r"operating costs?|school budget|university budget|company|total collected|total fees|how many students|how many people)\b|"
    r"\b(?:school|college|institution|university|bursary office|dem)\b.{0,35}\b(?:makes?|earn\w*|collect(?:ed)?|spend|spent|received|bring in|balance|raised)\b|"
    r"\b(?:total|in total|altogether|this year|last year)\b.{0,35}\b(?:collected|fees paid|money|school made)\b|"
    r"\b(?:all students|every student)\b.{0,25}\b(?:paid|pay|owe)\b"
)
TUITION = re.compile(r"\b(?:tuition|school fees?|semester fees?|acceptance fees?|hostel fees?)\b")
PRICE = re.compile(r"\b(?:how much|price|amount|cost|rate|total|pay|charge|naira|fees? schedule)\b")
GAP_CUES = {
    "appeal": r"\bappeal(?:s|ing)?\b",
    "payment_date": r"\b(?:when|wen) (?:will they |will i |dem (?:go |dey )?|they (?:go )?)pay\b|\b(?:award|money).{0,32}(?:arrive|enter|be paid)|\bhow long.{0,45}(?:award|money)|\bdisburs",
}
RULES = {
    "B-01": r"\b(?:dead\s?line|cut.?off|closing date|last day|new date|real date|final (?:bursary )?date|last date|go close|day application|which date|when.{0,32}(?:close|shut)|when.{0,20}apply|wen.{0,25}close)\b",
    "A-02": r"\b(?:attach\w*|documents?|papers?|paperwork|wetin.{0,25}(?:bring|carry|upload)|what.{0,25}(?:bring|carry|upload))\b",
    "C-01": r"\b(?:part.time|full.time|undergrads?|undergraduates?|enrol\w*|another college|who (?:can|fit|qualifies|is eligible)|(?:can i|i fit) apply for (?:di |this |the |dis )?bursary|who dey eligible|eligib\w*|qualify)\b",
    "D-01": r"\b(?:[1-9]00\s*l(?:evel)?|(?:study|which|what) levels?|level [1-9]00)\b",
    "E-01": r"\b(?:screenshots?|screen shots?|bank app|banking app|transfer alert|different proof|proof of payment|payment proof|transfer slip|which receipt|what receipt)\b",
    "F-01": r"\b(?:application (?:fee|charge|cost)|(?:fees?|cost|charge|pay|free) to apply|pay.{0,16}(?:to apply|for (?:the |di )?(?:form|application))|apply.{0,18}free|(?:form|application) (?:free|cost)|how much.{0,20}(?:apply|form))\b",
    "F-02": r"\b(?:id|card)\b.{0,40}\b(?:replace\w*|replacement|another|loss|lost)\b|\b(?:replace\w*|lost|loss|missing|new|another)\b.{0,24}\b(?:id|card)\b",
    "G-01": r"\b(?:bursary tab|which tab|printed|drop.off|drop my form|physical|tab for portal|portal tab|where.{0,22}(?:submit|send|apply)|how.{0,16}submit|submit.{0,18}(?:where|online|portal)|how (?:do i|i fit|can i) apply)\b",
    "H-01": r"\breceipt\b.{0,36}(?:loss|missing|lost|disappear|get another|copy)|(?:lost|missing|copy of|replace)\b.{0,20}\breceipt\b|\baccounts desk\b",
}
# Admitted vocabulary limits the meaning of otherwise ambiguous words like
# "deadline" and "screenshot". Unrecognised topics get no model call.
WORDS = set("""
th st nd rd dat one dem carry enta comot abeg carry come comot biko pls enrolment card photocopy needa dey gimme of a na fit o oo ooo oya tell sef first particular level latest wetin wia for don land upload documents

a abeg about accepted account accounts actually address after again against ago ai alert all
allowance allowed alone already also am amendment amount an and another any anybody app appeal
appealing appeals application applications applied apply applyin applying are aren arrive as ask at
attach attached attachment attachments attend attending aunt aunty available award awards back bank
bankapp banking be been before begin being body bring broke bursar bursaries bursary but by campus
campusdesk can cannot canny card carry case change changed charge charges check checklist cheque
class classroom clear close closes closing collect college come confirm confused contact correct
cost costs could current currently cutoff da dat date dates day days deadline deadlines degree dem
den desk dey di did different dis disappear disappeared disburse disbursement do document
documentations documents does doesn doing don done drop e each earlier edit eligibility eligible end
enrol enrolled enrollment enrolment enter even every everybody exactly extend extension fare fee
fees file filing fill final find first fit for form forms free friend from full fulltime gen get
gimme give go goes going got gree group hand has have help her here hey hi how howfar i id if in
info information instead institution instructions internet into is isn issue issued it its join june
just kind kindly last late latest level levels list listed ll long look lose loss lost m ma make
mandatory many may me mean meet meets member midnight miss missing money more morning move much must
my na nah need needed needs new ni no note notice notices now number of off office oga old on once
one online only open or original other our out over padi paid paper papers paperwork part parttime
pass passed past pay payable paying payment payments peeps period phone photocopies photocopy
physical pikin please pls plus plz portal poster presently price print printed process program
programme proof put putting qualifies qualify question reach real really receipt receipts receive
record records refuse refuses registered registration reject rejected remaining replace replaced
replacement request required requirement requirements right rule rules s said same say says
scholarship school schoolfees screen screenshot screenshots screenshotting second see sef semester
send sending serve served serves set sha she shey shift should since sir slip snap so society some
someone specific sponsor sponsored still student students study studying submission submit submitted
supporting suppose supposed sure t tab take talk tell term than that the their them then there these
they this through till time to today took transfer transport try trying tuition una unah undergrad
undergraduate undergraduates union university until up upload uploading us use using valid ve wahala
wan want wants was we website week wen went were wetin wey what whats when where whether which who
whom whose why wia will window with within without won work would write year years yes yet you your
""".split())
UNKNOWN_DETAIL = re.compile(r"\b(?:midnight|timezone|time zone|what time|which time|opening date|start|opens|second window|public holiday|internet|extra time|extensions?|international|minimum grade|draft|accommodation|hostel|sponsor(?:ed)?|discount|waiv\w*|install?ments?|refund\w*|duration)\b")

def classify_scope(question):
    if not isinstance(question, str) or not question.strip() or len(question) > MAX_CHARS:
        return "length", set(), []
    q = unicodedata.normalize("NFKC", question).casefold()
    public_desk = re.sub(r"their address", "office address", q) if re.search(r"which desk|accounts desk", q) else q
    if PRIVATE.search(public_desk):
        return "private", set(), []
    if FINANCE.search(q):
        return "finance", set(), []
    if TUITION.search(q) and ("receipt" not in q or re.search(r"how much|amount|price|cost", q)):
        return "tuition", set(), []
    if UNKNOWN_DETAIL.search(q):
        return "scope", set(), []
    gaps = [k for k, pattern in GAP_CUES.items() if re.search(pattern, q)]
    ids = {k for k, pattern in RULES.items() if re.search(pattern, q)}
    if re.search(r"\b\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?june\b", q) and re.search(r"\b(?:apply|submit|form|forms|open)\b", q):
        ids.add("B-01")
    # An appeal mentioning the deadline does not request a date by itself.
    if "appeal" in gaps and not re.search(r"when.{0,35}close|go close|which day|what.{0,18}(?:date|deadline)|real deadline|apply on|submit on", q):
        ids.discard("B-01")
    if re.search(r"\b(?:how much|price|fee|pay|cost)\b", q) and re.search(r"\b(?:bursary |application )?form\b", q) and not re.search(r"\b(?:id|card)\b",q):
        ids.add("F-01")
    if re.search(r"\b(?:how much|amount|price|costs?)\b", q) and not ids.intersection({"F-01", "F-02"}):
        return "scope", set(), []
    if "payment_date" in gaps and not re.search(r"\b(?:who|can i|do i qualify|i fit apply)\b", q):
        ids.difference_update({"C-01", "D-01"})
    if not PRICE.search(q):
        ids.discard("F-02")
    if re.search(r"\b(?:what|which|wetin)\b.{0,25}\b(?:need|carry|bring)\b",q) and re.search(r"\b(?:apply|application|form)\b",q):
        ids.add("A-02")
    if re.search(r"\b(?:19|20)\d{2}\b", q) and any(y != "2026" for y in re.findall(r"\b(?:19|20)\d{2}\b", q)):
        return "scope", set(), []
    words = re.findall(r"[^\W\d_]+",q)
    if any(word not in WORDS for word in words) or not (ids or gaps):
        return "scope", set(), []
    if "C-01" in ids and "D-01" in ids and not re.search(r"(?:full.time|part.time|undergrad|enrol|who)",q):
        ids.discard("C-01")
    return "", ids, gaps
