# Phase 1: Data

**Status: done** (24 December 2026)

## What this phase includes

Project setup, a simulator for customers, orders and reviews, planted events, and DuckDB storage.

**Done when:** charts show festival peaks, and the same seed gives the same data. Both are met.

## Completed

- [x] Folder structure, settings and dependencies
- [x] `configs/festivals.yaml` with dates that were looked up, each with a source
- [x] Six overlapping customer archetypes. A quarter of customers behave partly like another archetype.
- [x] Orders with festival effects, customer life stages and unexpected events
- [x] Reviews in English and Hinglish
- [x] Planted events: a fixed list for the demo, and random ones for evaluation
- [x] DuckDB and Parquet storage
- [x] Chart of weekly orders and COD share (`notebooks/01_exploration.ipynb`)
- [x] Tests: same seed gives the same data, no orders before signup, Diwali peak in both years

The demo dataset has 10,000 customers, 220,990 orders and 58,999 reviews over 104 weeks.

## Decisions

- **Period: 1 July 2024 to 28 June 2026.** Starting in July means the main festivals all happen twice after the pipeline has warmed up. Starting in January would have lost the first Holi and part of the first IPL.
- **Diwali 2024** is set to 31 October. Some almanacs give 1 November.
- **Wedding season** uses the trade-body dates (12 November to 16 December 2024, 1 November to 14 December 2025). Almanacs that list single auspicious days give a shorter 2025 season.
- **`return_date` was added** to the orders table. Without it, the pipeline would know about returns before they happened.

## Next steps

Nothing is needed here. Possible later work: longer and more varied reviews, since the current ones are built from short phrases.
