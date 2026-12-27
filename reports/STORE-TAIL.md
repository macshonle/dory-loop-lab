# PopQA long-tail Wikidata slice

**1,043 distinct subject–property lookups** survive the source filters. They cover 1,035 subjects, 569 objects and 14 relations. The store uses these facts to evaluate recovery of a specific snapshot. The filtered task has different prompts and scoring from the published PopQA benchmark.

## Inputs and licensing

[Mallen et al. (ACL 2023), §§3.2–3.3](https://aclanthology.org/2023.acl-long.546/) describe drawing Wikidata triples and using monthly Wikipedia page views as a proxy for subject popularity. The [authors' repository](https://github.com/AlexTMallen/adaptive-retrieval#popqa) links the [Hugging Face release](https://huggingface.co/datasets/akariasai/PopQA).

The [pinned TSV](https://huggingface.co/datasets/akariasai/PopQA/resolve/098765c79ea10a2cb19c828324e33281b8336ec0/test.tsv) matches the [repository copy](https://github.com/AlexTMallen/adaptive-retrieval/blob/8172ab04794a1651488207c230286b0b3786d736/data/popQA.tsv) byte for byte. Both have Git blob ID `0ad1a9bbe0c198f511131c011d71dacefee41001`. The repository carries an [MIT license](https://github.com/AlexTMallen/adaptive-retrieval/blob/8172ab04794a1651488207c230286b0b3786d736/LICENSE), reproduced below. [Wikidata releases its structured data under CC0](https://www.wikidata.org/wiki/Wikidata:Licensing). The builder pins the SHA-256 of each input in [tail.py](../looplab/store/tail.py). The TSV stays in the input cache. The parser returns only identifiers, labels, an evaluation split tag, numeric PopQA row ID and subject popularity. It omits question text, aliases, answer lists and article titles.

## Selection and limitations

1. Read all 14,267 rows. Extract item IDs from `s_uri` and `o_uri`. The numeric database keys have a different namespace. Map the 16 relation labels to Wikidata properties, distinguishing [capital](https://www.wikidata.org/wiki/Property:P36) from [capital of](https://www.wikidata.org/wiki/Property:P1376) and mapping the release's “religion” label to [P140](https://www.wikidata.org/wiki/Property:P140).
2. Apply the study's long-tail threshold `0 < s_pop < 100`. This yields 1,399 candidates. Popularity measures historical traffic. It cannot establish that a model never saw a fact.
3. Require nonempty labels. After case folding and whitespace normalization, the acceptable answers must equal the listed object's label and aliases. Across the **whole release**, require one item ID per subject or object display label and one object per subject–property pair. Keep the first surviving row per pair. These checks establish uniqueness within the source. Wikidata may contain additional values, rank changes or qualifiers absent here.
4. Treat the resulting 1,043 facts as a candidate pool. For five-way choices, 13 relations have at least five distinct object labels. P140 has just two across 40 facts. Also, in 34 facts the case-folded answer appears as a substring of the subject. Check for these shortcuts, collisions with other store sources and repeat subjects before sampling. Use subject-level grouping when splitting or computing uncertainty.

Run `python -m unittest discover -s tests -p 'test_store_tail.py'` from the repository root. Synthetic tests exercise ambiguous names, extra answers, duplicate rows and invalid IDs. With the inputs present, the release test also checks both hashes and the counts above.

## Upstream notice

```text
MIT License

Copyright (c) 2023 Alex Mallen

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
