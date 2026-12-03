# Conformance fixtures

Cases that every implementation of BreadBowl Embed must reproduce exactly: the open-source
library (`src/breadbowl_embed`), the SDKs (`sdks/`) and the hosted service. A change here is a
change to the representation contract; bump `version` and regenerate, never edit a case by hand.

| File | What it pins |
| --- | --- |
| `representation_ids.json` | `Representation.id` (`sha256:…`) from its fields, as specified by the `Representation` schema of `sdks/openapi/bb-embed.v2.yaml`. |
