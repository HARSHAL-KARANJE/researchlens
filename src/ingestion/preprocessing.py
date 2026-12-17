# For regex find-and-replace
import re

# For fixing special characters
import unicodedata


# Returns a cleaned version of the text
def clean_text(text: str) -> str:
    # Fix special characters (ﬁ -> fi)
    text = unicodedata.normalize("NFKC", text)

    # Turn newlines, tabs and extra spaces into one space
    text = re.sub(r"\s+", " ", text)

    # Trim spaces at both ends
    return text.strip()


# Quick test, runs only when executed directly
if __name__ == "__main__":
    messy = "   You give it\nPDF ﬁles,    you ask a question  "
    print(clean_text(messy))
