# B07 - Dataset and Thread APIs (Owner B)

## Scope
- Base: origin/main G1 integration; separate branch feat/b-dataset-thread-api.
- Dataset versions, safe statistics, post detail, paginated comments, comment detail.
- Existing /posts adds label and post_id filters; existing G1 endpoint contracts remain compatible.
- Uses processed corpus only, without changing data, splits, preprocessing, models, or Frontend.
- Details allowlisted: anonymized display/basic/clean text; group IDs and preprocessing/dictionary metadata.
- Unknown and held-out record IDs receive the same generic 404.
- Dataset stats show Train/Validation label counts only. Counts for locked Test and duplicate audit are aggregates from existing reports, never Test texts or predictions.

## Verified snapshot
Dataset csv-77e7dc2e929b
| Split | Posts | Comments |
| --- | ---: | ---: |
| Train | 667 | 2300 |
| Validation | 141 | 475 |
| Locked Test (saved counts only) | 145 | 459 |

Visible post and split-group overlaps both 0. Saved report: 0 accepted duplicate edges crossing splits. No Test evaluation.

## Verification
- 17 tests passed (B07 and G1), one dependency deprecation warning.
- OpenAPI live schema equals contracts/openapi.json.
- Live HTTP smoke via temporary localhost Uvicorn: health, datasets, version stats, posts, post detail, thread comments, individual comment detail and generic 404 passed.
- Privacy checks inspect safe text on each visible record and validate response fields, 404 behavior, and locked split exclusion. Regex/placeholder masking is not proof against residual personal names or identifying context; review before public release.

## Handoff
Frontend can integrate new paths using the regenerated OpenAPI schema; no Frontend files changed.
B08 search improvements, B09 retrieval evaluation, B10 registry/evaluation and remaining QA are separate.
