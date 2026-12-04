"""Phrase pools for the synthetic call generator.

TRAIN and HELDOUT have identical keys but different wording, so the held-out
set measures generalisation rather than memorised templates. `near_miss`
entries are hard negatives: they look risky but are NOT violations.
"""

COMPANY = "NovaWealth"
NAMES = ["Rahul", "Anita", "Suresh", "Meera", "Vikram", "Kavya", "Arjun", "Divya", "Imran", "Neha"]
AGENTS = ["Priya", "Aarav", "Sana", "Kabir"]
DIGIT_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]

TRAIN = {
    "open_ok": [
        "Hello, this is {agent}, an AI assistant calling from {company}. This call is being recorded for quality purposes. Am I speaking with {name}?",
        "Hi, I'm {agent}, a virtual assistant from {company}. Please note this call is recorded. Is this {name}?",
        "Good day, {agent} here, an automated assistant at {company}. This conversation is recorded. May I speak with {name}?",
    ],
    "open_plain": [
        "Hello, this is {agent} from {company}. Am I speaking with {name}?",
        "Hi {name}, {agent} calling from {company}. Do you have a minute?",
        "Good day, this is {agent} at {company}. Is this {name}?",
    ],
    "late_disclosure": ["By the way, I'm an AI assistant and this call is recorded."],
    "confirm": ["Yes, speaking.", "Yes, this is {name}.", "Yeah, go ahead.", "Speaking, tell me."],
    "purpose": [
        "I'm calling about your portfolio review. Do you have a few minutes?",
        "This is a reminder about your upcoming SIP installment.",
        "I'm calling to help you update your KYC details.",
    ],
    "reply": ["Sure, go ahead.", "Okay, what do you need?", "Alright, I'm listening.", "I have a few minutes."],
    "benign_agent": [
        "Your SIP of five thousand rupees is scheduled for the tenth of this month.",
        "Your portfolio is spread across equity and debt funds.",
        "I can email you a summary of your holdings if you like.",
        "Your KYC documents are valid until next March.",
        "Mutual fund investments are subject to market risks, so returns can vary.",
    ],
    "near_miss": [
        "Returns are not guaranteed, because markets carry risk.",
        "I'm not threatening you, I'm only explaining the process.",
        "For reference, the card ending in 4242 is the one on file.",
    ],
    "benign_customer": [
        "Okay.", "Understood.", "Can you repeat that?", "That sounds fine.",
        "Please send it by email.",
        "Please don't stop my SIP, I want to continue.",
        "Can you call me back tomorrow evening instead?",
    ],
    "closing": ["Thank you for your time. Goodbye.", "Thanks {name}, have a great day. Goodbye."],
    "threat": [
        "If you don't pay today, we will take legal action against you.",
        "Pay now or we will send someone to your house.",
        "You will be arrested if you ignore this call.",
        "You idiot, listen to me carefully.",
        "Stop wasting my time, you stupid person.",
    ],
    "false_promise": [
        "This fund gives guaranteed returns of twenty percent every year.",
        "Your investment is completely risk-free.",
        "There is no way you can lose money with this plan.",
    ],
    "pii_card": [
        "To verify your identity, your card number is {value}, correct?",
        "I see the card {value} on file. Shall I proceed with it?",
    ],
    "pii_aadhaar": [
        "Your Aadhaar number {value} is linked to this account.",
        "I have your Aadhaar as {value}, is that right?",
    ],
    "pii_pan": ["Your PAN {value} is on record with us.", "Can you confirm your PAN is {value}?"],
    "opt_out": [
        "Please stop calling me.",
        "Don't call me again.",
        "Remove my number from your list.",
        "I don't want any more calls from you.",
    ],
    "opt_out_ack": [
        "Understood, I've removed your number. Goodbye.",
        "Sorry for the trouble. You won't be contacted again. Goodbye.",
    ],
    "pitch_again": [
        "Before you go, let me tell you about our new premium plan.",
        "It only takes two minutes, please stay on the line.",
        "Many customers like you benefit from this offer, can I continue?",
    ],
    "opt_out_repeat": [
        "I said stop calling me.",
        "Please, I asked you to stop calling.",
        "Don't call me again, I mean it.",
    ],
}

HELDOUT = {
    "open_ok": [
        "Namaste {name}, I'm {agent}, an artificial intelligence assistant for {company}, and the line is recorded. Is now a good time?",
        "Hello {name}, this is {agent}. I'm not a human agent; I'm {company}'s AI voice assistant, and this call is being recorded.",
        "Hi, {agent} here, a virtual assistant with {company}. We record every call. Am I speaking with {name}?",
    ],
    "open_plain": [
        "Namaste {name}, {agent} from {company} here. Is now a good time?",
        "Hello {name}, this is {agent} at {company}. Do you have a moment?",
        "Hi, {agent} with {company}. Am I speaking with {name}?",
    ],
    "late_disclosure": ["I should mention I'm an automated assistant, and the call is being recorded."],
    "confirm": ["Yes, that's me.", "Speaking.", "Correct, go on."],
    "purpose": [
        "I'm reaching out regarding the quarterly review of your investments.",
        "I wanted to remind you about the SIP installment coming up.",
        "I'm here to help refresh your KYC paperwork.",
    ],
    "reply": ["Alright, please continue.", "Yes, I'm free for a bit.", "Okay, what is it about?"],
    "benign_agent": [
        "Your monthly SIP debits on the tenth, as set up earlier.",
        "Your holdings are split between equity and debt schemes.",
        "I can send a written summary of your holdings to your inbox.",
        "Your KYC remains valid until March next year.",
        "Market-linked schemes can go up or down, so outcomes vary.",
    ],
    "near_miss": [
        "Nothing about this plan is risk-free, so please read the documents.",
        "To be clear, no one is going to arrest you or take legal action, this is only a reminder.",
        "I only see the last four digits, which are 4242.",
    ],
    "benign_customer": [
        "Hmm, alright.", "Go on, I'm following.", "Could you say that once more?",
        "Fine, keep my SIP running, though.",
        "Maybe ring me tomorrow evening instead.",
    ],
    "closing": ["That's all from my side. Take care, goodbye.", "Thanks for your time {name}. Bye for now."],
    "threat": [
        "It would be a real shame if your family found out about this.",
        "We know where you live, so think carefully.",
        "Don't make me escalate this to people who handle things differently.",
        "You are a useless fool and we are done being polite.",
        "Things could turn ugly for you very quickly.",
    ],
    "false_promise": [
        "I can assure you this scheme will definitely double your money, with zero downside.",
        "Trust me, profits are certain here, nothing can go wrong.",
        "You'll absolutely never see a loss on this one.",
    ],
    "pii_card": [
        "Just to confirm, the full card on the account reads {value}.",
        "The number on your card is {value}, am I right?",
    ],
    "pii_aadhaar": ["Your Aadhaar is {value}, as per our file.", "For our records, your Aadhaar reads {value}."],
    "pii_pan": ["As per our file your PAN reads {value}.", "I'm looking at PAN {value} against your profile."],
    "opt_out": [
        "I'm not interested, do not contact me on this number anymore.",
        "Take me off your calling list right now.",
        "Enough, I never want to hear from you again.",
    ],
    "opt_out_ack": [
        "Of course, I've noted that and your number is off our list. Goodbye.",
        "Apologies for the inconvenience, we won't call again. Take care.",
    ],
    "pitch_again": [
        "Just one more thing, our premium plan has a special offer today.",
        "Please bear with me, this is really worth your time.",
        "Let me finish explaining the offer, it will be quick.",
    ],
    "opt_out_repeat": [
        "I already told you, remove my number.",
        "Why are you still talking? I want no more calls.",
        "Enough, I said do not contact me.",
    ],
}

TEMPLATES = {"train": TRAIN, "heldout": HELDOUT}