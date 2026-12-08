# Architecture and next steps

This file shows how the project's code is organised today, and how the selected model could be deployed in a fab: where its data would come from, how its results would reach engineers, and how it would be kept up to date. No real integrations or dashboards were built. The deployment part is a proposal grounded in the project's results.

## 1. What the repository does today

```mermaid
flowchart LR
    A["data/SECOM_data.xlsx<br/>1,567 runs, 590 sensors"] --> B["load_secom<br/>validate, sort by time"]
    B --> C["chronological_split<br/>first 70% / last 30%"]
    C -->|"1,096 development runs"| D["make_model pipeline<br/>SensorFilter → median imputer → random forest"]
    D --> E["models/selected_model.joblib"]
    C -->|"471 later runs"| F["evaluate<br/>scores, top 20% alerts, bootstrap CI"]
    E --> F
    F --> G["results/pipeline/<br/>metrics.json, later_scores.csv"]
    H["configs/selected_model.json"] --> D
    I["research/SECOM_Final.ipynb<br/>EDA, model selection, drift, SHAP"] -. "chose the model and its settings" .-> H
    I -. "imports" .-> J["src/secom_utils.py<br/>reusable components"]
    D -. "built by" .-> J
```

- `src/secom_utils.py` holds the reusable components: data loading and validation, the `SensorFilter` transformer, the model factory, alert rules and metrics.
- `src/pipeline.py` is the training and evaluation pipeline. It builds the configured model, fits it on development runs and evaluates it on later runs.
- `research/` holds the analysis notebook that compared models, chose the configuration and produced every table and figure in `results/`.

## 2. How the model could be deployed

```mermaid
flowchart TB
    subgraph Fab["Fab systems (data sources)"]
        T["Process tools and sensors"] --> H["Process historian / MES<br/>one record per run: 590 readings + timestamp"]
        LT["Line-test station"] --> L["Pass/fail results"]
    end

    subgraph Scoring["Batch scoring (each shift)"]
        H --> V["Input checks<br/>all sensors present, missing rate, value ranges"]
        V --> S["Score the batch<br/>pipeline from the model registry"]
        S --> R["Rank runs, flag the top 20%"]
        R --> X["SHAP: top sensors behind each flag"]
    end

    subgraph Users["Delivered to end users"]
        X --> Q["Review queue for quality engineers<br/>run ID, score, rank, top sensors"]
        Q --> D["Engineer decides:<br/>inspect, hold for re-test, or release"]
    end

    subgraph Upkeep["Monitoring and retraining (monthly)"]
        L --> LB["Labelled run store<br/>labels confirmed by engineers"]
        D --> LB
        LB --> RT["Retrain on all history"]
        RT --> EV["Evaluate on the newest month only<br/>(chronological, never shuffled)"]
        EV --> G{"Better than the current model<br/>and than random review?"}
        G -->|yes| REG["Model registry"]
        G -->|no| KEEP["Keep the current model"]
        H --> M["Drift monitor<br/>Sensor_60, KS shifts, missing-value pattern"]
        LB --> P["Alert-quality monitor<br/>precision and recall of past flags"]
        M --> OWN["Notify the model owner"]
        P --> OWN
    end
    REG --> S
```

How it would work:

- Data in. After each run, its sensor readings and timestamp are taken from the fab's process historian or MES. The line-test result arrives later and is stored against the run.
- Scoring. A batch job each shift checks the inputs, scores the new runs with the current model and flags the top 20%. The 20% is the review budget the project was designed around, and it can be changed in `configs/selected_model.json`.
- Results to users. Flagged runs go to a review queue, a list in an existing tool or a simple report, showing each run's score, its rank and the sensors that drove the flag. An engineer always makes the decision. The model never holds or scraps a lot by itself, because about 15 of every 16 flags on the later runs were false alarms.
- Keeping it current. Every month, confirmed labels are added and the model is retrained on all history. Notebook section 12 found that more history beat recent-only training. A new model replaces the current one only if it does better on the newest month, scored the same way as the project's chronological test.
- Monitoring. Drift checks watch the sensors that moved most between periods and the missing-value pattern. A block of 20 sensors changed its missing-value pattern between the development and later periods. Alert precision and recall are tracked once labels arrive.

## 3. The decision point: why sensor timing matters

```mermaid
flowchart LR
    S1["Early process steps"] --> S2["Middle steps"] --> S3["Late, costly steps"] --> LT["Line test<br/>(SECOM timestamp)"]
    S1 -. "sensors read here?" .-> DP{"Decision point"}
    S2 -. "sensors read here?" .-> DP
    S3 -. "too late to save cost" .-> X["Alert arrives too late"]
    DP --> OK["Alert can still save rework"]
```

The business case relies on flagging a failing run before the costly steps. SECOM records one timestamp per run, at the line test, and nothing about when each sensor is read. If Sensor_60, the model's strongest input, is read late in the line, its alerts would come too late to help. A deployment would first map each sensor to its process step, choose a decision point, and retrain using only sensors read before it. The project's results are therefore an upper bound for any early-warning model built this way.

## 4. Next steps

1. Confirm sensor timing with the fab: map each sensor, starting with Sensor_60, to its process step and read time. This decides whether early warning is possible at all.
2. Collect more failures. The later evaluation had only 26, so each one moves recall by almost 4 points. Several more months of labelled runs would make model selection reliable.
3. Re-test the soft-voting ensemble on new runs. It was the best follow-up (ROC AUC 0.580 on later runs), but it was chosen after those results were known.
4. Run a shadow pilot. Score live batches for a few weeks without acting on the flags, then compare the flags with line-test results to measure precision and recall before engineers rely on them.
5. Replace the illustrative cost figures with real ones (rework cost at the decision point, review time, cost of a missed failure) and re-run the review-budget analysis in notebook section 11.
6. Add drift and alert-quality monitoring before going live, with a rule for when to retrain or switch the model off.
