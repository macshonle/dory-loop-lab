"""English Wikidata prefix and immutable snapshot readers (no remote queries)."""

import json

SOURCE = "wikidata-en-00.part"
PREFIX = 16 * 1024**2
PINS = {
    SOURCE: (
        "https://huggingface.co/datasets/RJZ/wikidata_triple_en/resolve/26c2e2d9e4597f81ad0d83c4a48284ab124a418e/wikidata_en_00.jsonl",
        "553edf75e9e3bc04dda2e25ccf7b34234ec5079e19fce2e0cc17ece2e173f29f",
        "CC0-1.0",
    )
}


def facts(root):
    with (root / SOURCE).open("rb") as f:
        for line in f:
            if not line.endswith(b"\n"):
                break  # do not decode a truncated UTF-8 character or JSON record
            item = json.loads(line)
            if item["e_id"].startswith("P"):
                continue  # item-to-item facts only, exclude property-valued edges
            yield (
                *(
                    item[k]
                    for k in ("s_id", "s_label", "r_id", "r_label", "e_id", "e_label")
                ),
                {},
            )
