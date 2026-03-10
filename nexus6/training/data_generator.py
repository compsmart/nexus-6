"""Synthetic data generator for Mamba pre-processor training.

Generates (fact_list, query, answer_chain) tuples where:
- fact_list: list of natural-language facts (some relevant, some distractors)
- query: a multi-hop question
- answer_chain: list of intermediate entities for supervision
"""

import random
import string
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class TrainingSample:
    """A single training example."""
    facts: List[str]           # all facts (relevant + distractors)
    query: str                 # the multi-hop question
    answer_chain: List[str]    # intermediate entities (for supervision)
    final_answer: str          # the answer to the query
    relevant_indices: List[int]  # indices of relevant facts in `facts`


# Relation types for chain generation
_RELATIONS = [
    ("KNOWS", "Who does {entity} know?"),
    ("LIKES", "What does {entity} like?"),
    ("LIVES_IN", "Where does {entity} live?"),
    ("WORKS_AT", "Where does {entity} work?"),
    ("TRUSTS", "Who does {entity} trust?"),
    ("LINKS", "Who is {entity} linked to?"),
]


def _random_name() -> str:
    """Generate a random entity name."""
    first = random.choice([
        "Alpha", "Bravo", "Charlie", "Delta", "Echo", "Foxtrot", "Golf",
        "Hotel", "India", "Juliet", "Kilo", "Lima", "Mike", "November",
        "Oscar", "Papa", "Quebec", "Romeo", "Sierra", "Tango", "Uniform",
        "Victor", "Whiskey", "Xray", "Yankee", "Zulu",
    ])
    suffix = "".join(random.choices(string.digits, k=random.randint(0, 2)))
    return f"{first}{suffix}"


def _random_object() -> str:
    """Generate a random object/value for non-entity relations."""
    return random.choice([
        "red", "blue", "green", "jazz", "tennis", "cooking", "painting",
        "Berlin", "Tokyo", "London", "Paris", "Cairo", "Mumbai", "Sydney",
        "Google", "NASA", "MIT", "CERN", "SpaceX", "WHO",
    ])


def generate_chain(n_hops: int) -> Tuple[List[str], List[str], str, str]:
    """Generate a chain of n_hops relations.

    Returns:
        (chain_facts, intermediate_entities, query, final_answer)
    """
    entities = [_random_name() for _ in range(n_hops + 1)]
    # Ensure unique
    seen = set()
    unique = []
    for e in entities:
        while e in seen:
            e = _random_name()
        seen.add(e)
        unique.append(e)
    entities = unique

    relation, q_template = random.choice(_RELATIONS)

    facts = []
    for i in range(n_hops):
        fact = f"{entities[i]} {relation} {entities[i+1]}"
        facts.append(fact)

    query = f"Starting from {entities[0]}, following {relation} links {n_hops} times, who do you reach?"
    final_answer = entities[-1]
    intermediates = entities[1:]  # all intermediate + final entities

    return facts, intermediates, query, final_answer


def generate_distractors(n: int, exclude_entities: set) -> List[str]:
    """Generate n distractor facts that don't involve excluded entities."""
    distractors = []
    for _ in range(n):
        e1 = _random_name()
        while e1 in exclude_entities:
            e1 = _random_name()
        rel, _ = random.choice(_RELATIONS)
        if rel in ("LIVES_IN", "WORKS_AT", "LIKES"):
            obj = _random_object()
        else:
            obj = _random_name()
            while obj in exclude_entities or obj == e1:
                obj = _random_name()
        distractors.append(f"{e1} {rel} {obj}")
    return distractors


def generate_sample(k: int, n_hops: int) -> TrainingSample:
    """Generate a single training sample.

    Args:
        k: total number of facts (relevant + distractors)
        n_hops: number of hops in the chain

    Returns:
        TrainingSample with k facts total, n_hops relevant.
    """
    chain_facts, intermediates, query, answer = generate_chain(n_hops)
    n_distractors = max(0, k - len(chain_facts))

    # Entities to exclude from distractors
    exclude = set()
    for fact in chain_facts:
        for word in fact.split():
            if word[0].isupper():
                exclude.add(word)

    distractors = generate_distractors(n_distractors, exclude)

    # Combine and shuffle
    all_facts = chain_facts + distractors
    relevant_indices = list(range(len(chain_facts)))

    # Shuffle while tracking relevant indices
    combined = [(f, i < len(chain_facts)) for i, f in enumerate(all_facts)]
    random.shuffle(combined)

    facts = [f for f, _ in combined]
    relevant = [i for i, (_, is_rel) in enumerate(combined) if is_rel]

    return TrainingSample(
        facts=facts,
        query=query,
        answer_chain=intermediates,
        final_answer=answer,
        relevant_indices=relevant,
    )


def generate_batch(
    batch_size: int,
    k: int,
    n_hops: int,
) -> List[TrainingSample]:
    """Generate a batch of training samples."""
    return [generate_sample(k, n_hops) for _ in range(batch_size)]
