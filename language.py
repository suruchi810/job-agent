"""Finds the language of the user's message, so the agent answers in the same one.

The LLM sometimes forgets a language rule in a long prompt. So our code decides the language, reminds the LLM
with every message, and checks the script of the answer.
"""
import re

DEVANAGARI = re.compile(r"[\u0900-\u097F]")
# Common Hindi words in English letters. Words that are also English ("me", "to", "hi", "main") are left out.
HINGLISH_WORDS = set("""
    hai hain hoon hun tha thi mera meri mere mujhe mujhko hum humko aap aapke aapka tum tumhara kya kyu kyun kaun kaunsa
    kaunsi konsa konsi kaise kahan kab kitna kitni ka ki ke ko mein aur ya nahi nhi nahin karo kro karna krna kar kr do
    dhoondo dhundo dikhao btao batao bataye chahiye liye sabse wala wali wale abhi bhi naukri sahi achha acha accha
""".split()) - {"do"}


def find_language(text):
    """Returns "Hindi", "Hinglish" or "English"."""
    if DEVANAGARI.search(text):
        return "Hindi"
    return "Hinglish" if HINGLISH_WORDS & set(re.findall(r"[a-z]+", text.lower())) else "English"


INSTRUCTIONS = {
    "Hindi": "Write in Hindi, in Devanagari letters.",
    "Hinglish": "Write in simple Hinglish: Hindi words in English letters. Do not use Devanagari letters.",
    "English": "Write in English only.",
}


def is_wrong_script(answer, language):
    """True if much of the answer is in Devanagari although the user did not write in it."""
    return language != "Hindi" and len(DEVANAGARI.findall(answer)) * 5 > len(answer)
