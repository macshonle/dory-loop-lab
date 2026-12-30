"""Aim 1 A2 'example' condition, pinned to ccfd0e0 (aim_graph.DEMO)."""

from .ptc import logic_v2

OWNER = """Example: Willow→Marsh→Dune. Marsh belongs to Blue and Dune belongs to Red. Starting at Willow, which set owns all reached packages? A. {Blue, Green}  B. {Red, Blue}
Response:
const owners = await logic.run_rules({start:"Willow",relation:"owner"});
for (const key of Object.keys(choices)) {
  const option = choices[key];
  if (option.length === owners.length && option.every(t => owners.includes(t))) return key;
}"""
END = "<|im_end|>"


def with_example(text):
    if not text.startswith("<|im_start|>system\n") or END not in text or OWNER in text:
        raise ValueError("Expected original system prompt")
    return text.replace(END, "\n" + OWNER + END, 1)


def prefix(tok):
    # No evaluation item is used to construct the prefix.
    empty = logic_v2.prompt({"question": ""}, "logic_ptc_192")
    system, _ = with_example(empty).split("<|im_start|>user\n", 1)
    return tok.encode(system, add_special_tokens=False).ids


def teacher_ids(tok, ids):
    """Preserve BOS and the entire tokenized suffix, including the gold history."""
    if ids[0] != 1:
        raise ValueError("Expected Stage A BOS")
    end = ids.index(tok.token_to_id(END))
    system = tok.decode(ids[1:end + 1], skip_special_tokens=False)
    if tok.encode(system, add_special_tokens=False).ids != ids[1:end + 1]:
        raise ValueError("System tokens did not round-trip")
    new = tok.encode(with_example(system), add_special_tokens=False).ids
    return [1, *new, *ids[end + 1:]]
