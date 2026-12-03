"""
Shared question sets for the assignment scripts and tests (NEW).

`expected_text` is a phrase that must appear in a retrieved passage for the
retrieval to count as correct. tests/test_eval_data.py verifies that every
phrase really occurs in the named source file, so the ground truth is checked
against the data rather than assumed.
"""

# Part A: retrieval questions (video requirement: at least five)
RETRIEVAL_QUESTIONS = [
    {"id": "A1", "question": "What time do you close on Friday?",
     "expected_source": "hours_access.txt", "expected_text": "Friday: 8:00 to 22:00"},
    {"id": "A2", "question": "Do you have oat milk?",
     "expected_source": "allergens.txt", "expected_text": "Oat milk and soy milk"},
    {"id": "A3", "question": "How much is a flat white?",
     "expected_source": "menu_drinks.txt", "expected_text": "Flat White - $4.00"},
    {"id": "A4", "question": "Where can I leave my bike?",
     "expected_source": "hours_access.txt", "expected_text": "Bicycles can be left in the rack"},
    {"id": "A5", "question": "Can I bring my dog?",
     "expected_source": "faq.txt", "expected_text": "Dogs are welcome on the small terrace"},
    {"id": "A6", "question": "Is there any peanut in the kitchen?",
     "expected_source": "allergens.txt", "expected_text": "We do not use peanuts anywhere in the kitchen"},
    {"id": "A7", "question": "How do I connect to the wifi?",
     "expected_source": "faq.txt", "expected_text": "The network is called kettle-guest"},
    {"id": "A8", "question": "How long is a staff break?",
     "expected_source": "staff_handbook.txt", "expected_text": "Breaks are thirty minutes"},
]

# Part A: queries that share (almost) no words with the answer text.
# Candidates for the "semantic search beats keyword matching" example; the
# script prints what each method actually returns, so keep only what holds up.
SEMANTIC_EXAMPLES = [
    {"id": "S1", "question": "Where can my puppy wait while I have a coffee?",
     "expected_source": "faq.txt", "expected_text": "Dogs are welcome on the small terrace"},
    {"id": "S2", "question": "Is there anywhere to charge my laptop?",
     "expected_source": "faq.txt", "expected_text": "six sockets along the window bench"},
    {"id": "S3", "question": "Can a vegetarian eat here?",
     "expected_source": "allergens.txt", "expected_text": "Fully plant based at the moment"},
]

# Part C: five answerable questions on different topics + questions whose
# answer is NOT in the documents.
LLM_RAG_QUESTIONS = [
    {"id": "C1", "topic": "menu/prices", "question": "What sandwiches do you serve and how much are they?"},
    {"id": "C2", "topic": "allergies", "question": "Is there anything dairy-free that I can drink?"},
    {"id": "C3", "topic": "opening hours", "question": "What are your opening hours on Saturday?"},
    {"id": "C4", "topic": "FAQ / animals", "question": "Can I bring my dog, and is there a water bowl?"},
    {"id": "C5", "topic": "FAQ / payment", "question": "Do you take card payments, and is there a service charge?"},
]
MISSING_INFO_QUESTIONS = [
    {"id": "C6", "topic": "NOT in documents", "question": "Do you offer home delivery?"},
    {"id": "C7", "topic": "NOT in documents (partly)", "question": "Is the café wheelchair accessible?"},
]

# Part D
CHALLENGE_QUESTION = ("I'm planning to visit the café with my cat. Can I sit outside, "
                      "what food options are available, and are there any allergy "
                      "considerations I should know about?")
SINGLE_CALL_QUESTION = "What time do you close on Friday?"
