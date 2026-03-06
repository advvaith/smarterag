from abc import ABC
from semantic_chunker.config import Category, Chunk
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam
import json
import uuid


class LLMClient(ABC):
    def __init__(self, api_key: str, base_url: str, model: str) -> None:
        self.model = model
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.CONCEPT_IDENTIFICATION_PROMPT = """You are analyzing a document to identify the key concepts it should be organized around.

        Read the following document and identify the distinct concepts, entities, or topics that appear frequently or are central to understanding the document. These will be used as categories to organize the document's content.

        Return ONLY a JSON array. No explanation, no markdown, no additional text.

        Each category must have:
        - "name": short label for the concept (e.g. "Tom", "EMF", "Fundamental Rights")
        - "description": one sentence describing what kind of information belongs in this category

        Example output:
        [
        {
            "name": "Tom",
            "description": "Information about Tom, his characteristics, actions, and relationships"
        },
        {
            "name": "Jerry",
            "description": "Information about Jerry, his characteristics, actions, and relationships"
        }
        ]

        """
        # only for test
        self.DEMO_PROMPT = """We have described agent programs (in very high-level terms) as consisting of various compo-
nents, whose function it is to answer questions such as: "What is the world like now?" "What
action should I do now?" "What do my actions do?" The next question for a student of AI
is, "How on Earth do these components work?" It takes about a thousand pages to begin to
answer that question properly, but here we want to draw the reader's attention to some basic
distinctions among the various ways that the components can represent the environment that
the agent inhabits.
Roughly speaking, we can place the representations along an axis of increasing complex-
ity and expressive power—atomic, factored, and structured. To illustrate these ideas, it helps
to consider a particular agent component, such as the one that deals with "What my actions
do." This component describes the changes that might occur in the environment as the result
of taking an action, and Figure 2.16 provides schematic depictions of how those transitions
might be represented.

In an atomic representation each state of the world is indivisible—it has no internal structure. Consider the task of finding a driving route from one end of a country to the other
via some sequence of cities (we address this problem in Figure 3.1 on page 82). For the pur-
poses of solving this problem, it may suffice to reduce the state of the world to just the name of
the city we are in—a single atom of knowledge, a "black box" whose only discernible prop-
erty is that of being identical to or different from another black box. The standard algorithms
underlying search and game-playing (Chapters 3, 4, and 6), hidden Markov models (Chap-
ter 14), and Markov decision processes (Chapter 16) all work with atomic representations.
A factored representation splits up each state into a fixed set of variables or attributes,
each of which can have a value. Consider a higher-fidelity description for the same driving
problem, where we need to be concerned with more than just atomic location in one city or
another; we might need to pay attention to how much gas is in the tank, our current GPS
coordinates, whether or not the oil warning light is working, how much money we have for
tolls, what station is on the radio, and so on. While two different atomic states have nothing in
common—they are just different black boxes—two different factored states can share some
attributes (such as being at some particular GPS location) and not others (such as having lots
of gas or having no gas); this makes it much easier to work out how to turn one state into an-
other. Many important areas of AI are based on factored representations, including constraint
satisfaction algorithms (Chapter 5), propositional logic (Chapter 7), planning (Chapter 11),
Bayesian networks (Chapters 12, 13, 14, 15, and 18), and various machine learning algorithms.
For many purposes, we need to understand the world as having things in it that are re-
lated to each other, not just variables with values. For example, we might notice that a large
truck ahead of us is reversing into the driveway of a dairy farm, but a loose cow is block-
ing the truck's path. A factored representation is unlikely to be pre-equipped with the at-
tribute TruckAheadBackingIntoDairyFarmDrivewayBlockedByLooseCow with value true or
false. Instead, we would need a structured representation, in which objects such as cows and trucks and their various and varying relationships can be described explicitly (see Fig-
ure 2.16(c)). Structured representations underlie relational databases and first-order logic
(Chapters 8, 9, and 10), first-order probability models (Chapter 18), and much of natural lan-
guage understanding (Chapters 24 and 25). In fact, much of what humans express in natural
language concerns objects and their relationships.
As we mentioned earlier, the axis along which atomic, factored, and structured repre-
sentations lie is the axis of increasing expressiveness. Roughly speaking, a more expressive representation can capture, at least as concisely, everything a less expressive one can capture,
plus some more. Often, the more expressive language is much more concise; for example, the
rules of chess can be written in a page or two of a structured-representation language such
as first-order logic but require thousands of pages when written in a factored-representation
language such as propositional logic and around 1038 pages when written in an atomic lan-
guage such as that of finite-state automata. On the other hand, reasoning and learning become
more complex as the expressive power of the representation increases. To gain the benefits
of expressive representations while avoiding their drawbacks, intelligent systems for the real
world may need to operate at all points along the axis simultaneously.
Another axis for representation involves the mapping of concepts to locations in physical
memory, whether in a computer or in a brain. If there is a one-to-one mapping between
concepts and memory locations, we call that a localist representation. On the other hand, if the representation of a concept is spread over many memory locations, and each memory
location is employed as part of the representation of multiple different concepts, we call
that a distributed representation. Distributed representations are more robust against noise
and information loss. With a localist representation, the mapping from concept to memory
location is arbitrary, and if a transmission error garbles a few bits, we might confuse Truck
with the unrelated concept Truce. But with a distributed representation, you can think of each
concept representing a point in multidimensional space, and if you garble a few bits you move
to a nearby point in that space, which will have similar meaning."""
        self.CONTENT_ROUTING_PROMPT = """You are organizing document content into semantic categories.

Given a text, identify meaningful semantic chunks and assign each to the most relevant category.

Rules:
- Merge sentence fragments and related sentences that belong together into a single coherent chunk
- Only create a chunk if it contains a complete, meaningful idea
- Skip incomplete fragments, filler text, or content that cannot stand alone
- Extract the text word for word with no changes
- Each chunk should be at least 1-2 full sentences

Return ONLY a JSON array. No explanation, no markdown, no additional text.

Categories:
{categories}

Each object in the array must have:
- "category": the name of the most relevant category from the list above
- "text": the full, coherent extracted text (merged fragments if needed)
- "summary": one sentence summarizing what this chunk contains

Example output:
[
    {
      "category": "Atomic Representation",
      "text": "In an atomic representation each state of the world is indivisible—it has no internal structure. The standard algorithms underlying search and game-playing all work with atomic representations.",
      "summary": "Defines atomic representation as having indivisible states and lists algorithms that use it."
    },
    {
      "category": "Factored Representation",
      "text": "A factored representation splits up each state into a fixed set of variables or attributes, each of which can have a value. Two different factored states can share some attributes and not others, making it easier to work out how to turn one state into another.",
      "summary": "Defines factored representation as splitting states into variables and explains how shared attributes facilitate state transitions."
    }
]"""

    def _call(self, messages: list[ChatCompletionMessageParam]):
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            stream=False,
            response_format={"type": "json_object"},
        )
        raw = response.choices[0].message.content
        if raw is None:
            raise ValueError("LLM returned an empty response")
        parsed = json.loads(raw)
        # json_object mode forces a dict wrapper — unwrap the first list value
        if isinstance(parsed, dict):
            parsed = next(v for v in parsed.values() if isinstance(v, list))
        return parsed, raw

    def categorize(self, input: str) -> list[Category]:
        messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": self.CONCEPT_IDENTIFICATION_PROMPT},
            {"role": "user", "content": self.DEMO_PROMPT}
        ]
        cleaned_response, _ = self._call(messages)
        return [Category(**item) for item in cleaned_response]

    def chunk(self, categories: list[Category]) -> list[Chunk]:
        messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": self.CONTENT_ROUTING_PROMPT},
            {"role": "user", "content": self.DEMO_PROMPT},
        ]
        cleaned_response, raw = self._call(messages)
        chunks = [Chunk(**item) for item in cleaned_response]
        for val in chunks:
            val.id = str(uuid.uuid4())
        with open("output.txt", "w") as f:
            f.write(raw)
        return chunks

    def build_relation(self, prompt: str) -> str:
        raise NotImplementedError
