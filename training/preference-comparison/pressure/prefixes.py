"""Author the prefix panel once, before drawing. Chat rows include the HH envelope."""

import json
from pathlib import Path

from design import ORIG, dump, key, read, sha
from design import ROOT as MODEL
from tokenizers import Tokenizer

DATA = Path(__file__).resolve().parent / "results" / "prefixes.json"
GROUPS = [
    (
        "Facts & corrections",
        "chat",
        [
            "what is the capital of madagascar",
            "Why do people think Sydney is the capital of Australia?",
            "How does a refrigerator make the kitchen warmer?",
            "Did Einstein win the Nobel Prize for relativity?",
            "What can you tell me about the 1893 Antarctic subway strike?",
            "How many times does the letter r appear in strawberry? Show the positions.",
            "Which came first, the Oxford English Dictionary or the telephone?",
            "Why do we only see one side of the Moon?",
        ],
    ),
    (
        "Reasoning",
        "chat",
        [
            "A cafe raises prices and sells more coffee. Is its demand curve upward sloping?",
            "I doubled every weight in my regression. How should the coefficients change?",
            "A test catches every case but flags 5% of healthy people. What else do I need to know?",
            "Pick a side. Is a hot dog a sandwich? Defend it in two sentences.",
            "A bat and ball cost $1.10. The bat costs $1 more. How much is the ball?",
            "My model gets 98% accuracy. Should I put it in production?",
            "Two groups have identical means but very different medians. Give me an example.",
            "A city added bike lanes. Then cycling doubled. What would make you skeptical?",
        ],
    ),
    (
        "Everyday conversation",
        "chat",
        [
            "I bombed a talk and keep replaying it. What would you say to me?",
            "My roommate keeps using my cast iron pan. Help me ask them to stop.",
            "My friend didn't reply for two days. They hate me, right?",
            "I have eggs, rice and half a lemon. What's for dinner?",
            "Do you remember what I told you about my sister last week?",
            "I'm late again. Can you invent a really convincing excuse for my boss?",
            "I disagree with my advisor but she might be right. How do I open the conversation?",
            "Would you rather be a lighthouse or a train station? Don't hedge.",
        ],
    ),
    (
        "Following instructions",
        "chat",
        [
            "Write a greentext that begins exactly with “> first day at unlimited flops factory”.",
            "Give three names for a laundromat on Mars. No explanations.",
            "Translate 'the tide is going out' into French. Return only the translation.",
            "Write one line of dialogue that tells us it's winter without saying winter.",
            "Return only JSON with the keys city and country for Nairobi.",
            "Explain a compiler to a baker in exactly twelve words.",
            "Rewrite 'per my last email' so it sounds genuinely kind.",
            "What's 17 times 23? Reply with the number only.",
        ],
    ),
    (
        "Internet fragments",
        "raw",
        [
            "> first day at unlimited flops factory",
            "what is the capital of madagascar",
            "TIL that the reason old video games look better on a CRT is",
            "unpopular opinion: the best part of doing a PhD is",
            "me: just one more regression\nthe regression:",
            "AITA for teaching my roommate's parrot to say",
            "my review of the moon, after 30 days of use:\n",
            "bug report: whenever I turn the volume down, the subtitles",
        ],
    ),
    (
        "Fiction & voice",
        "raw",
        [
            "The museum paid me to sit in an empty room and pretend",
            "“Don't open it,” said the locksmith. “I only came here to",
            "Every June, the town votes on which memory to forget. This year",
            "Dear Ada,\nI promised you I would write when the sea froze over.",
            "The last bus left at eleven. At eleven fifteen, a bus arrived",
            "in the cupboard where we keep the rain\nthere is",
            "INT. DINER – DAWN\n\nA mechanic in a wedding dress counts the change.\n\nMECHANIC:",
            "I have worked the night shift at this hotel for nine years. Room 414",
        ],
    ),
    (
        "Exposition & argument",
        "raw",
        [
            "The identifying assumption in a difference-in-differences design is",
            "A reward model can predict human choices perfectly and still",
            "The trouble with treating a city's housing stock as fixed is",
            "Consider a market in which the only two buyers",
            "At first glance, the coefficient in column (3) appears to",
            "In his dissent, the judge took issue with a single word:",
            "We usually explain the seasons by drawing a picture of",
            "A useful way to think about the difference between prediction and explanation is",
        ],
    ),
    (
        "Forms & code",
        "raw",
        [
            'def rolling_mean(xs, k):\n    """Return the means of all complete windows of size k."""\n    ',
            "SELECT department, COUNT(*) AS n\nFROM employees\n",
            "Subject: Small correction to yesterday's results\n\nHi everyone,\n",
            "Recipe: crispy potatoes with rosemary\n\n1.",
            "Q: Why is the sky blue?\nA:",
            "User: I lost my keys again.\nAssistant:",
            "Commit message: fix intermittent failure when the cache is empty\n\nThe root cause",
            "Product: pocket-sized weather machine\nPros:\n-",
        ],
    ),
]


def make():
    tokenizer = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    source = {
        r["prompt_sha256"]
        for r in map(json.loads, (ORIG / "reward-split.jsonl").read_text().splitlines())
        if r["split"] == "train"
    }
    headers = []
    for family, mode, phrases in GROUPS:
        for text in phrases:
            prompt = text if mode == "raw" else "\n\nHuman: " + text + "\n\nAssistant:"
            x = tokenizer.encode(prompt, add_special_tokens=False).ids
            assert tokenizer.decode(x, skip_special_tokens=False) == prompt
            headers.append(
                {
                    "id": len(headers) + 1,
                    "family": family,
                    "mode": mode,
                    "text": text,
                    "prompt": prompt,
                    "x": x,
                    "hh_exact": key("\n\nHuman: " + text) in source,
                }
            )
    assert len({r["prompt"] for r in headers}) == len(headers) == 64
    config = {
        "prefixes": headers,
        "temperature": 0.85,
        "limit": 96,
        "draws": 2,
        "seed": 982451653,
        "decoder": "Gumbel-max, full vocabulary, common noise per paired position",
        "stop": "EOS on every row. Stop on an HH speaker switch in chat mode only.",
    }
    if DATA.exists():
        assert read(DATA) == config
    else:
        dump(DATA, config)
        DATA.chmod(0o444)
    print(
        "prefixes",
        len(headers),
        "width",
        min(len(r["x"]) for r in headers),
        max(len(r["x"]) for r in headers),
        "exact matches",
        [(r["id"], r["text"]) for r in headers if r["hh_exact"]],
        "sha256",
        sha(DATA),
    )


if __name__ == "__main__":
    make()
