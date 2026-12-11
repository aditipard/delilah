"""Recognise a spoken request for one of Delilah's objects.

"Delilah, bring me the dino", "can I have a tissue", "grab the sunflower".

Returns the object name the fetch node and vision node use
(sunflower / tissues / reeses / dino), or None.

The Vosk small model has no word "reese's": it hears "reese", "reece"
or "recess", so those all count as Reese's.
"""

import re

# Spoken words -> object name. Checked as whole words.
OBJECT_WORDS = {
    "sunflower": ["sunflower", "sunflowers", "flower", "flowers"],
    "tissues": ["tissue", "tissues", "kleenex"],
    "reeses": ["reese", "reeses", "reece", "reeces", "recess", "candy",
               "chocolate", "peanut butter cup", "peanut butter cups"],
    "dino": ["dino", "dinos", "dinosaur", "dinosaurs", "toy"],
}

# A request needs one of these, so "I hate flowers" is not an order.
REQUEST_WORDS = [
    "bring", "get", "grab", "give", "fetch", "hand", "pass", "pick",
    "want", "need", "can i have", "could i have", "may i have",
    "i'd like", "i would like", "please",
]


def _has(text, phrase):
    return re.search(r"\b" + re.escape(phrase) + r"\b", text) is not None


def objects_named(text):
    text = text.lower()
    return [name for name, words in OBJECT_WORDS.items()
            if any(_has(text, w) for w in words)]


def detect_object_request(text):
    """The one object asked for in `text`, or None.

    None when no object is named, more than one is named, there is no
    request word (unless the utterance is only the object's name), or the
    request is negated ("don't bring the dino").
    """
    text = text.lower().strip()
    names = objects_named(text)
    if len(names) != 1:
        return None
    if re.search(r"\b(not|never|don't|dont|no)\b", text):
        return None
    # Only the object name, e.g. "the dino" or "delilah tissues".
    rest = re.sub(r"\b(delilah|hey|the|a|an|some|my|me|please)\b", " ", text)
    for w in OBJECT_WORDS[names[0]]:
        rest = re.sub(r"\b" + re.escape(w) + r"\b", " ", rest)
    if not rest.strip():
        return names[0]
    if any(_has(text, w) for w in REQUEST_WORDS):
        return names[0]
    return None


if __name__ == "__main__":
    tests = [
        "delilah bring me the dino", "can i have a tissue", "grab the sunflower",
        "get me some reese", "the dinosaur", "i want candy", "don't bring the dino",
        "i hate flowers", "bring the dino and the tissues", "i feel sad",
        "hey delilah get me the recess", "tissues",
    ]
    for t in tests:
        print(f"{t!r:40} -> {detect_object_request(t)}")
