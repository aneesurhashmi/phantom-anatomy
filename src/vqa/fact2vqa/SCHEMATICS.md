# Fact2VQA pipeline

```mermaid
flowchart TD
    Report["CT report"] --> Extract["Extractor: propose candidate facts"]
    Extract --> Facts["Validate fact schema and report excerpts"]
    Facts --> Verify["Verifier: accept supported facts"]
    Verify --> Accepted["Accepted facts"]
    Accepted --> Generate["Generator: produce candidate VQA pairs"]
    Generate --> Validate["Validate VQA schema and fact links"]
    Validate --> Audit["Judge: answer support, task validity, and question quality"]
    Audit --> Export["Deduplicate and export accepted VQA pairs and facts"]
    Report --> Export
    Facts -.-> Trace["Audit files"]
    Verify -.-> Trace
    Validate -.-> Trace
    Audit -.-> Trace
```

Empty fact or VQA batches skip calls that need those inputs. The export keeps one record per report, including reports with no accepted VQA pairs.
