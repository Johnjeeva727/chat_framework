# P12.5 RAG Hardening And Observability Closeout

## Objectives
- Improve PDF table extraction for deterministic policy analytics.
- Add clearer structured analytics diagnostics and stronger numeric parsing.
- Close observability gaps around feature flags, request IDs, metrics, and metrics endpoint protection.

## Architecture Updates
- PDF parsing remains in the existing parser factory flow and now enriches parsed blocks with table metadata.
- Structured analytics remains in the same service and now emits additive diagnostics in result metadata.
- Observability remains middleware-driven and uses a single request ID source through request state plus context variables.

## PDF Parsing Improvements
- Added `pdfplumber` table extraction alongside existing page text extraction.
- Normalized tables into `Row N: Column: Value; ...` text for compatibility with policy structured analytics.
- Added table metadata fields:
  - `content_block_type`
  - `table_name`
  - `source_document`
  - `page_number`
  - `row_count`
  - `columns`

## Structured Analytics Enhancements
- Added diagnostic payloads for:
  - `no_table_rows_found`
  - `ambiguous_metric_column`
  - `ambiguous_dimension_column`
  - `insufficient_rows`
  - `schema_mismatch`
  - `numeric_parsing_failure`
- Added numeric parsing support for:
  - currency symbols
  - comma-separated numbers
  - en-dash and hyphen ranges

## Observability Upgrades
- `ENABLE_OBSERVABILITY` controls logging setup and observability middleware registration.
- `ENABLE_METRICS` controls the Prometheus-style `/metrics` route.
- `ENABLE_TRACING` now scaffolds tracing initialization for later OpenTelemetry work.
- `LOG_FORMAT=json` keeps strict structured JSON logs.

## Metrics And Logging
- Added structured analytics success/failure/fallback counters.
- Added active request and last-success gauges.
- Consolidated request ID handling through `RequestContextMiddleware`.

## Configuration Flags
- `ENABLE_OBSERVABILITY`
- `ENABLE_METRICS`
- `ENABLE_TRACING`
- `LOG_FORMAT`
- `METRICS_AUTH_TOKEN`

## Testing Instructions
- Run `python -m pytest -q`
- Focus validation on:
  - parser behavior
  - structured diagnostics
  - observability configuration
  - request ID propagation
  - metrics security

## Migration Notes
- Changes are additive and preserve existing API response contracts.
- Runtime import compatibility is maintained via thin wrappers under `app/ingestion/...`.

## Known Limitations
- Tracing is scaffolded only and is not yet full distributed tracing.
- PDF table extraction still depends on document quality and table layout consistency.
- Structured analytics still relies on normalized row text rather than a richer native table model.
