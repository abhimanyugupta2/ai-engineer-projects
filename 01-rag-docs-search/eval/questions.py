"""Questions with known answers. `evidence` is wording that a correct passage must contain.

Questions avoid copying the handbook's wording, as real people wouldn't know it.
Even-numbered questions are for tuning (dev); odd-numbered ones are kept for the final score (test).
"""
T, F, A = "people-group/time-off-and-absence/", "finance/", "people-group/"
ANSWERABLE = [
    ("How many days can I be on holiday in a row before I need special sign-off?", T + "time-off-types.md", "25 consecutive calendar days"),
    ("I got the flu. How many paid days can I be ill each year?", T + "time-off-types.md", "up to 25 paid sick days"),
    ("How early should I tell my boss about a planned vacation?", T + "time-off-types.md|" + T + "time-away-philosophy.md", "twice as many days"),
    ("How far back can I correct a mistake in my logged vacation?", T + "time-off-types.md", "30 days in the past"),
    ("We just had a baby. How long can I be away with pay?", T + "leave-types.md", "16 weeks of paid Parental Leave"),
    ("Do I need to answer work emails while on leave with my newborn?", T + "leave-types.md", "No Work Required During Your Leave"),
    ("What is the hotel budget for one night?", F + "expenses.md", "up to $300 USD"),
    ("How much can I spend on food each day of a business trip?", F + "expenses.md", "up to $120 USD"),
    ("If I sleep at a friend's place on a work trip, can I buy them a thank-you present?", F + "expenses.md", "host/hostess gift"),
    ("I rented a car for work. Do I claim petrol or distance driven?", F + "expenses.md", "gas expenses but not mileage"),
    ("How generous a tip will the company pay back?", F + "expenses.md", "Tips are acceptable up to 20%"),
    ("I paid part of a monitor with a gift voucher. What amount do I get back?", F + "expenses.md", "actual out-of-pocket amount"),
    ("What is the most I can be reimbursed in one month?", F + "expenses.md", "maximum monthly limit"),
    ("Can I claim my home broadband while I am on leave?", F + "expenses.md", "not reimbursable while on Leave"),
    ("When is the deadline for handing in my expenses?", F + "expenses.md", "end of the fiscal quarter"),
    ("Do Americans need proof of purchase for small buys?", F + "expenses.md", "over $50 USD"),
    ("Can I erase my computer myself on my last day?", A + "offboarding/faq.md", "wiping your own laptop"),
    ("What time do I lose system access on my final day?", A + "offboarding/faq.md", "4pm (local time)"),
    ("How long should I wait to trade company shares after quitting?", A + "offboarding/faq.md", "90 day"),
    ("When do I get my last sales commission?", A + "offboarding/faq.md", "one month in arrears"),
    ("How long must I live in my main location each year?", A + "relocation.md", "at least 183 days"),
    ("Who has to agree before I move to another country?", A + "relocation.md", "functional Vice President|require business approval"),
    ("What pay rise comes with moving up a level?", A + "promotions-transfers.md", "5%-10% increase|5-10% increase"),
    ("Will I earn more if I switch teams at the same grade?", A + "promotions-transfers.md", "no increase for a lateral transfer"),
    ("What is the yearly budget for courses and training?", A + "learning-and-development/growth-and-development/_index.md", "$10,000 per calendar year"),
    ("Who signs off a 3,000 dollar course?", A + "learning-and-development/growth-and-development/_index.md", "Manager + VP approval"),
    ("How long do I need to have worked here to be a newcomer's buddy?", A + "general-onboarding/onboarding-buddies.md", "3+ months|longer than 3 months"),
    ("What present do I get after one year at the company?", A + "celebrations.md", "Tech-Caddy"),
    ("How long does a stint in another team usually last?", A + "learning-and-development/internship-for-learning.md", "6 weeks to 3 months"),
    ("On which day of the week are suppliers paid?", F + "accounts-payable/_index.md", "Payment Runs are completed on Thursdays"),
    ("How far ahead should we begin renewing a supplier contract?", F + "procurement/_index.md", "at least 90 days ahead"),
    ("What is the yearly cap for software that only I use?", F + "procurement/individual-use-software.md", "should not surpass $5,000"),
    ("How soon must I upload a receipt for my company card?", F + "accounts-payable/corp-credit-cards.md", "within 30 days of the transaction"),
    ("How long is the trial period for new hires?", A + "contracts-probation-periods.md", "between 1 and 9 months"),
]
UNANSWERABLE = [
    "Who won the 2022 football world cup?",
    "How do I bake sourdough bread?",
    "What is the wifi password in the Mumbai office?",
    "What is the capital of Mongolia?",
    "How many wheels does the company shuttle bus have?",
    "Which gym chain gives staff free membership in Delhi?",
    "What is the boiling point of nitrogen?",
    "What does the canteen serve on Fridays?",
    "How do I solve a quadratic equation?",
    "What colour should my school uniform be?",
]
