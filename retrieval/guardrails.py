import re


# --------------------------------------------------
# UNSAFE QUERY DETECTION
# --------------------------------------------------

UNSAFE_KEYWORDS = [
    "hack",
    "hacking",
    "malware",
    "ransomware",
    "phishing",
    "steal password",
    "bypass password",
    "weapon",
    "bomb",
    "explosive",
]


def is_unsafe(query: str) -> bool:

    query_lower = query.lower()

    return any(
        keyword in query_lower
        for keyword in UNSAFE_KEYWORDS
    )


# --------------------------------------------------
# BASIC QUERY VALIDATION
# --------------------------------------------------

def is_valid_query(query: str) -> bool:

    if not query or not query.strip():
        return False

    # Prevent extremely large inputs
    if len(query) > 1000:
        return False

    return True


# --------------------------------------------------
# GUARDRAIL CHECK
# --------------------------------------------------

def check_query(query: str):

    if not is_valid_query(query):

        return {
            "allowed": False,
            "reason": "invalid_query"
        }

    if is_unsafe(query):

        return {
            "allowed": False,
            "reason": "unsafe_query"
        }

    return {
        "allowed": True,
        "reason": "safe"
    }