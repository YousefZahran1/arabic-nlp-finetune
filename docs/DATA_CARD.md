# Dataset Card — Saudi Dialect Sentiment (placeholder)

> Will be promoted to a Hugging Face dataset card when the corpus is finalized.

## Description
Arabic-language texts (news + social) annotated for sentiment (negative / neutral / positive). Initial corpus pulled from RSS sources; expanded via weak supervision and human review.

## Sources
See `configs/sources.yml`. All sources are public RSS feeds with redistribution-permissive licenses.

## Labels
- 0: negative
- 1: neutral
- 2: positive

## Splits
- train: 80%
- val: 10%
- test: 10%

## Known limitations
- Tilted toward Modern Standard Arabic (MSA); Saudi-dialect coverage is improved by the social subset.
- Annotation drift: early labels were Youssef-only; later batches use majority-of-3 from a small panel.
