# AI Dependency & Human Creativity — Research Project

**Team:** Om Parekh (E031) · Madhav Mehta (E057) · Aarav Shah (E056)
**Course:** NMIMS 2026 | Survey collected: 8–11 April 2026

---

## Project Structure

```
project/
├── index.html          ← Main web application (open this to view)
├── analysis.py         ← Python statistical analysis script
├── analysis_data.json  ← Pre-computed results (auto-generated)
├── data/
│   └── survey_data.csv ← Raw survey dataset (60 responses)
└── README.md
```

---

## How to Run

### Option A — Just open the frontend
Open `index.html` in any modern browser. All real analysis results are
already embedded from the Python run. No server needed.

### Option B — Re-run the analysis
```bash
# Requirements: Python 3.x with pandas, numpy, scipy, scikit-learn
pip install pandas numpy scipy scikit-learn

# Run analysis (generates analysis_data.json)
python analysis.py

# Open frontend
open index.html
```

---

## What the App Shows

| Tab | Content |
|-----|---------|
| **Overview** | Key findings, tool usage, dependency distribution |
| **Demographics** | Age, gender, occupation, field, AI exposure |
| **Creativity** | Before/after scatter, t-test, Wilcoxon, ANOVA by age |
| **Dependency** | Dependency breakdown, decline perceptions, regression scatter |
| **Statistics** | All hypothesis tests, regression coefficients, correlation heatmap |
| **Dataset** | Variable dictionary, response timeline, survey summary |

---

## Statistical Methods Used

| Method | Purpose |
|--------|---------|
| Paired t-Test | Creativity Before vs After AI |
| Wilcoxon Signed-Rank | Non-parametric creativity change test |
| Spearman ρ | Daily usage vs dependency (ordinal) |
| Pearson r | Various continuous correlations |
| Chi-Square | Occupation/Gender vs AI dependency (independence) |
| One-Way ANOVA | Age group differences in creativity change |
| Multiple Linear Regression | Predict current creativity from AI usage variables |
| Simple Linear Regression | Daily usage → dependency score |
| Correlation Matrix | Pairwise correlations across 9 key variables |

---

## Deployment

This is a **fully static site** — just `index.html`. 

Deploy to any host:
- **GitHub Pages:** push project folder, enable Pages
- **Netlify:** drag-and-drop project folder
- **Vercel:** `vercel --prod`
- **Any web server:** copy `index.html` to server root
