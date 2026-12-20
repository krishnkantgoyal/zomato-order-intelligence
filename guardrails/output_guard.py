"""Output guardrail: mask personal data and remove links to domains that are not allowed."""
import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = {"zomato.com", "www.zomato.com", "help.zomato.com"}

EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
CARD = re.compile(r"(?<!\d)(?:\d{4}[ -]?){3}\d{4}(?!\d)")           # 16 digits, optional spaces/dashes
PHONE = re.compile(r"(?<!\d)(?:\+91[ -]?)?\d{10}(?!\d)")           # ten-digit mobile number
URL = re.compile(r"https?://[^\s)]+|www\.[^\s)]+")


def _clean_link(match):
    url = match.group(0)
    host = urlparse(url if url.startswith("http") else "http://" + url).hostname or ""
    return url if host.lower() in ALLOWED_DOMAINS else "[link removed]"


def guard_output(text):
    """Return the text with emails, card numbers and phone numbers masked and bad links removed."""
    text = EMAIL.sub("[email masked]", text)
    text = CARD.sub("[card masked]", text)       # before PHONE: a card number contains 10 digits
    text = PHONE.sub("[phone masked]", text)
    text = URL.sub(_clean_link, text)
    return text
