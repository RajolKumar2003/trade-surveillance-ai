# Trade Surveillance: rules + ML + LLM investigator

A fraud and abuse detection system for an online trading platform. It combines three kinds of AI, each doing the job it is best at:

| Layer | What it is | Why |
|---|---|---|
| 1. Rules | 8 deterministic checks written from analyst knowledge | Precise and explainable for patterns we already know |
| 2. Anomaly model | Isolation Forest on 17 behaviour features | Catches unusual accounts no rule describes; needs no fraud labels |
| 3. LLM investigator | Writes the case report from the evidence | Saves analyst time; **never decides**; output is validated against the evidence |

An analyst confirms or dismisses each alert, and the system **learns from those decisions**: rules that keep producing false positives are down-weighted.

![Dashboard](docs/dashboard.png)

## Results

Measured on simulated 14-day periods of ~670 accounts with 53 abusers. Rule weights are learned from analyst feedback on one period and measured on a **different, unseen period** (3 train/test splits, averaged). Alert threshold 0.55.

| Layer | Precision | Recall | F1 |
|---|---|---|---|
| Rules only | 45.8% | 81.8% | 0.587 |
| Isolation Forest only | 70.7% | 93.7% | 0.806 |
| Rules + ML | 73.5% | 87.4% | 0.798 |
| **Rules + ML + analyst feedback** | **98.6%** | **85.6%** | **0.915** |

Top-50 alert precision: 86.7% before feedback, 92.0% after. Full per-split tables are in [`results/evaluation.md`](results/evaluation.md).

**How to read this honestly:**
- Rules alone raise many false positives: legitimate users who change their password and withdraw, families sharing a laptop, people who deposit, try a few trades and quit. The simulator includes these on purpose.
- Without feedback, combining rules and ML does **not** beat the ML model on F1; it only gains precision. The gain comes from feedback that tells the system which rules are noisy.
- The data is synthetic and the abuse patterns were designed alongside the detectors, so real-world numbers would be lower. What the project shows is the method: layered detection, honest train/test evaluation and a feedback loop.

## Abuse patterns simulated

| Typology | What the abuser does | Main signals |
|---|---|---|
| Account takeover | Logs in from a new country and device, changes password, withdraws to a new method | R1, R2, R5 |
| Multi-accounting / bonus abuse | 5 accounts on one device each claim a sign-up bonus, barely trade, withdraw | R3, R8, R4 |
| Collusive trading | Two linked accounts take opposite sides of the same trade so money moves from one to the other | R7 |
| Latency arbitrage | Wins 62–85% of very short (1–5 tick) contracts | R6, anomaly model |
| Money laundering | Large deposit, little trading, withdraws to a different payment method | R4, R5 |

Abusers vary on purpose (some wait hours before withdrawing, skip the password change or trade a little to look normal), so not every one is catchable by rules.

## Architecture

```mermaid
flowchart LR
    S[Simulator<br/>accounts + 50k events] --> F[Feature builder<br/>17 features per account]
    F --> R[Rules layer<br/>8 rules, evidence text]
    F --> M[Isolation Forest<br/>anomaly score + top z-scores]
    R --> C[Risk score<br/>0.5 x rules + 0.5 x ML]
    M --> C
    C --> Q[Alert queue]
    Q --> D[Analyst dashboard]
    D -- generate report --> L[LLM investigator]
    L --> V{Validator<br/>JSON schema, fixed labels,<br/>no invented numbers}
    V -- ok --> D
    V -- fails --> T[Template report] --> D
    D -- confirm / dismiss --> FB[(Feedback)]
    FB --> W[Learn rule weights] --> R
    LIVE[Deriv public WebSocket<br/>live R_100 ticks] --> D
```

### Key design decisions

- **Rule scores combine like independent signals:** `1 - Π(1 - severity)`. Two medium signals together score higher than one, but never exceed 1.
- **Isolation Forest, not a classifier:** fraud labels are scarce and new patterns don't look like old labels. Features are log-scaled so the model doesn't just learn "big accounts are unusual". Each alert shows the 3 most extreme features (z-scores) so the model's reason is visible.
- **The LLM writes, a human decides.** The report has a fixed schema; `typology` and `recommended_action` must come from fixed lists; **every number in the report must exist in the evidence pack**, otherwise the report is rejected and a template report is used. This blocks the most damaging kind of hallucination in an investigation: made-up figures.
- **Feedback learns rule weights only.** Weight = the rule's precision on reviewed alerts (minimum 0.3, so no rule is silently switched off).
- **Evaluation never uses the data it learned from:** feedback comes from one simulated period, metrics from another.

## Development log: what broke and what I changed

1. **The first evaluation was too good to be true.** The first simulator produced 100% precision and recall: abusers were extreme and every innocent account was boring. I added realistic noise (travellers, families sharing a device, quitters, password resetters, lucky traders) and made abusers vary their behaviour. Rule precision dropped to ~46%, which matches how noisy rules are in practice.
2. **Busy traders were flagged as colluders.** The mirrored-trade rule counted opposite trades with *any* account. Heavy traders with the common 1.00 stake randomly matched strangers, producing 7 false positives per run. Counting only matches with the **same partner** account fixed it.
3. **Learning the alert threshold from feedback backfired.** I first also learned the threshold from reviewed alerts. But reviewed alerts are mostly the top-ranked ones (mostly real abuse), so it chose a threshold far too low and false positives on new data doubled. The threshold now stays a setting (it's really a question of how many alerts analysts can handle), and the reviewer sample includes random borderline alerts, not just the top ones.
4. **The template report picked the wrong label.** The template used the single strongest rule, so a bonus-abuse ring was labelled "money laundering" because the in-and-out rule had the highest severity. It now sums rule severities per typology.
5. **The LLM makes the same kind of labelling mistake.** With `openai/gpt-oss-120b` on Groq, reports for the top 3 alerts all passed the validator (no invented numbers, valid labels), but for 2 bonus-abuse ring accounts the model chose "money laundering" instead of "multi-accounting", and once described "a device used by 5 accounts" as "shared with five other accounts". The validator checks numbers and labels, not meaning, which is why the report only suggests and the analyst decides. A next step is to pass the rule-based typology vote to the model as a hint and log how often the analyst overrides it.
6. **The configured model had been retired.** Groq retired `llama-3.3-70b-versatile`; calls returned `model_not_found` and the system fell back to template reports, as designed. The default is now `openai/gpt-oss-120b`.

## Run it (Windows)

Requires Python 3.11 or newer (tested on Python 3.12, Windows 11).

```bat
git clone https://github.com/RajolKumar2003/trade-surveillance-ai.git
cd trade-surveillance-ai
run.bat
```

Open http://127.0.0.1:8000. The first start simulates 14 days of activity (about 10 seconds).

Add a free Groq key to `.env` (`LLM_API_KEY=...`) to get LLM-written reports (default model `openai/gpt-oss-120b`; change `LLM_MODEL` if your provider retires it). Without a key, template reports are used.

Other commands:

```bash
python -m pytest -q                 # 12 tests
python -m surveillance.evaluate     # regenerates results/evaluation.md
docker build -t surveillance . && docker run -p 8000:8000 --env-file .env surveillance
```

## Project layout

```
surveillance/
  simulator.py     accounts + events with 5 injected abuse typologies and innocent look-alikes
  features.py      17 per-account behaviour features (incl. mirrored-trade detection)
  rules.py         8 rules with severity and human-readable evidence
  model.py         Isolation Forest anomaly score + top z-score explanation
  pipeline.py      combined risk score, evaluation, analyst simulation, feedback learning
  investigator.py  LLM case report + validator + template fallback
  evaluate.py      train/test evaluation across 3 splits -> results/
  store.py         SQLite storage for the dashboard
  api.py           FastAPI endpoints
static/index.html  analyst dashboard (alert queue, evidence, report, confirm/dismiss, live ticker)
tests/             12 tests: features, rules, feedback, validator, API
```

## Limitations and next steps

- Synthetic data; on a real platform, features would be computed from the event stream (e.g. Redis/Kafka) rather than in one batch.
- The anomaly score is scaled per batch, so scores are not comparable between periods; a production version would fix the scaling on a reference period.
- Next: a supervised model trained on accumulated analyst decisions, graph features for rings of linked accounts, and LangFuse tracing of LLM reports.

## License

MIT
