# Real-data contract and provenance (v0.2)

Primary references:
- https://github.com/routific/route-quality-benchmark/blob/main/datasets/public-benchmark/README.md
- https://github.com/routific/route-quality-benchmark/blob/main/docs/standard-io-contract.md
- https://github.com/routific/route-quality-benchmark/blob/main/schema/instance.schema.json
- https://github.com/routific/route-quality-benchmark/blob/main/docs/methodology.md

Attribution: public-benchmark dataset © Routific, licensed CC BY-NC 4.0. Produced using street network data © OpenStreetMap contributors, under the ODbL.

Source: customer-derived anonymized planning inputs. Not actual driver GPS tracks, exact addresses, realized delivery durations, or ground-truth optimal routes. OSRM estimates, not traffic-aware actual durations. Data export itself removes certain soft constraints/priority/speed factors; see publisher documentation.

Adapter: preserve published integer seconds between visit indices. Virtual depot matrix row represents shared start and column shared end; absent endpoints mean free legs. A single typed capacity dimension can be mapped to scalar; finite decimals scaled exactly to integers. Uncapacitated cases use neutral dummy capacity/demand, not measured load. No shift end gets a finite nonbinding upper bound. Time windows relative to shift start. Unsupported heterogeneous/multidimensional/multiple-window/precedence cases skipped. No truncation of visit lists, no fabricated real-world demand. Original fleet-size objective flag retained; experiment compares total travel seconds, not original benchmark rankings. Region derived from all visit coordinates within rough NA/Europe bounds, not corporate customer nationality or EU membership.

Data split: NA train, NA validation, Europe holdout. Source IDs and compressed file hashes must be unique across splits. Deterministic small-case selection. Original customer-level linkage is unavailable, so independence is at instance level, not verified business/customer level. No synthetic inputs in any UI experiment; missing data fails closed. Synthetic fixtures for smoke tests are explicitly separate. Real data not bundled; downloader must be executed with appropriate license permission. No claims about compatibility/availability until real import completes.

Agent external processing requires explicit permission flags; data license and usage context must independently permit this. Raw inputs and evidence ZIP contain derived dataset contents; review redistribution terms before sharing. No external map service sends coordinates. Geographic visualizations are schematic lines and not road-following paths.
