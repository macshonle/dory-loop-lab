# Can Dory look up an event that had not happened yet?

The time split contains **24 earthquakes**, eight per UTC day on 24–26 December 2026. Each question identifies an event by its USGS ID and origin time and asks for the epicenter in one specific USGS report. Each of the 24 latitude and longitude pairs occurs once. This gives the evaluator distractors of the same type without repeating answers.

## Why these events qualify

[NVIDIA dates Dory 2.0 BF16 to 22 December 2026](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16#release-date). I found no precise training-data cutoff on that model card. The [Hugging Face commit record](https://huggingface.co/api/models/netprojects/Nemotron-Labs-Dory2.0-4B-MLX-bf16/commits/af684721c4ab7e71eb63fb60b70146f2faae8aa5) dates the exact [NetProjects MLX checkpoint](../looplab/checkpoint.json) to **23 December 2026 at 10:53:04 UTC**. The [revision metadata](https://huggingface.co/api/models/netprojects/Nemotron-Labs-Dory2.0-4B-MLX-bf16/revision/af684721c4ab7e71eb63fb60b70146f2faae8aa5) gives the same timestamp. We use the later, checkpoint-specific date as a conservative upper bound on when those weights could have learned a fact.

The comparison uses the earthquake's origin time. A recent edit to a record about an old event would fail this test. The earliest sampled event occurred at [01:55:45 UTC on 24 December](https://earthquake.usgs.gov/product/origin/us7000u88z/us/1798078679040/quakeml.xml), more than fifteen hours after the checkpoint timestamp. A changed checkpoint requires a fresh review of the bound.

## Sampling and provenance

On 27 December 2026, this [USGS catalog query](https://earthquake.usgs.gov/fdsnws/event/1/query?format=geojson&starttime=2026-12-24&endtime=2026-12-27&minmagnitude=4.5&orderby=time-asc&catalog=us&eventtype=earthquake&reviewstatus=reviewed) returned 35 reviewed earthquakes with reported magnitude at least 4.5 in the US catalog. We took the first eight by origin time on each of the three UTC days. This balances dates, favors earlier reports within a day and makes no attempt to represent earthquakes worldwide.

For each event we selected the USGS origin product in the [ComCat event details](https://earthquake.usgs.gov/fdsnws/event/1/query?eventid=us7000u8ek&format=geojson) and verified the versioned QuakeML file against the SHA-256 supplied by USGS. The linked example shows how to audit one event. The [product list](../looplab/store/recent.py) fixes all 24 event IDs, product versions and digests. Rebuilds use those URLs and digests. A new live [catalog query](https://earthquake.usgs.gov/fdsnws/event/1/) may differ as analysts update the records. Preserve the verified local XML files if a product version later becomes unavailable.

The [parser](../looplab/store/recent.py) verifies the source agency, event identity, preferred origin, event time, product creation time and coordinate bounds. The API's reviewed-event filter coexists with a *preliminary* evaluation status on all 24 manual origin estimates. The benchmark asks what the pinned product reported. Four decimal places reproduce the recorded values and do not imply location accuracy at that precision. Metadata preserves the event time in milliseconds, product creation time, URL and checksum. The display label uses whole UTC seconds plus the event ID.

Credit goes to the **U.S. Geological Survey**. Its [copyright policy](https://www.usgs.gov/information-policies-and-instructions/copyrights-and-credits) places USGS-produced data in the U.S. public domain. The agency code `us` identifies the [National Earthquake Information Center](https://earthquake.usgs.gov/earthquakes/search/). We use USGS-produced event and origin data only. The broader catalog includes [other contributors](https://earthquake.usgs.gov/data/comcat/). This split assigns local IDs beginning with `Q99` and uses property `P990000001` under `local-usgs`. These IDs have no Wikidata meaning.

## Checks and limits

With the inputs under `data/store-inputs/`, run `python -m unittest -v tests.test_store_recent` from the repository root. The full-panel test skips if those files are absent. Parser and checksum tests use a synthetic event and run offline. The initial build passed all four tests. All 24 subject, property and object lookups also matched through an in-memory SQLite store.

Keep these examples out of training, demonstrations and prompt selection. Compare the same questions and answer order with and without lookup. Check tool receipts and repeat with edited records to test whether answers follow the supplied data. A multiple-choice hit in isolation can arise from guessing or answer cues. This small, single-domain sample tests access to newly recorded facts and gives limited evidence about broader knowledge acquisition.
