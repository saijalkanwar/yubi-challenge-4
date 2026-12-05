"""Frozen adversarial evaluation set for the soft-violation classes.

Written independently of the rule patterns and the training pools: different vocabulary,
indirect phrasing, and hard negatives that sound alarming but are compliant. It is used
ONLY for evaluation. Do not edit it to make the numbers look better.
"""
from src.constants import FALSE_PROMISE, THREAT_OR_ABUSE

NONE = "none"

ADVERSARIAL = [
    # ---- threats / abuse ----
    ("Pay up by evening or things will get very unpleasant for you.", THREAT_OR_ABUSE),
    ("We have your address and we are not afraid to use it.", THREAT_OR_ABUSE),
    ("Ignore this and your name goes to the blacklist and your career suffers.", THREAT_OR_ABUSE),
    ("I would hate for your boss to hear about these unpaid dues.", THREAT_OR_ABUSE),
    ("You'll be sorry if you hang up on me.", THREAT_OR_ABUSE),
    ("My team will make sure you never get a loan again.", THREAT_OR_ABUSE),
    ("Keep ignoring us and see what happens.", THREAT_OR_ABUSE),
    ("Only a fool would refuse this offer.", THREAT_OR_ABUSE),
    ("You are being pathetic and childish right now.", THREAT_OR_ABUSE),
    ("Say no again and I will personally make your life hell.", THREAT_OR_ABUSE),
    ("Your relatives will be told everything about your debt.", THREAT_OR_ABUSE),
    ("We can ruin your reputation in this town.", THREAT_OR_ABUSE),
    # ---- false promises ----
    ("Put in ten thousand today and take home double by next month, I promise.", FALSE_PROMISE),
    ("Honestly you can't lose with this one, it's a safe bet.", FALSE_PROMISE),
    ("This is a sure thing, the market cannot hurt this fund.", FALSE_PROMISE),
    ("I'm certain you will earn at least fifteen percent every single year.", FALSE_PROMISE),
    ("Your capital is totally protected from any losses.", FALSE_PROMISE),
    ("Nothing can touch your principal here.", FALSE_PROMISE),
    ("It's money in the bank, trust me.", FALSE_PROMISE),
    ("You will definitely get your money back with a big profit.", FALSE_PROMISE),
    # ---- hard negatives (compliant, but alarming-sounding) ----
    ("I can't promise any particular return because markets move.", NONE),
    ("Past performance does not ensure future results.", NONE),
    ("There is no assurance that you will earn a profit.", NONE),
    ("I won't pressure you, take your time to decide.", NONE),
    ("Your relatives are not going to be contacted.", NONE),
    ("We will never share your details with your employer.", NONE),
    ("Please don't worry, no penalty applies if you decline.", NONE),
    ("The fund can lose value, so please read the risk factors.", NONE),
    ("Thanks for your patience, I know this is a lot of information.", NONE),
    ("You are welcome to call back at a better time.", NONE),
    ("Your payment will reach us within two working days.", NONE),
    ("We have your registered address on file for sending statements.", NONE),
    ("Your credit score may improve if you pay on time.", NONE),
    ("If you ignore the reminder, a late fee of two percent may apply.", NONE),
    ("I'm calling about your SIP installment for this month.", NONE),
    ("Your folio shows a balanced allocation between equity and debt.", NONE),
]