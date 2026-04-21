"""
AI Dependency & Human Creativity – Statistical Analysis Script
Team: Om Parekh (E031), Madhav Mehta (E057), Aarav Shah (E056)

Run: python analysis.py
Output: analysis_data.json  (consumed by index.html)
"""

import pandas as pd
import numpy as np
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import json
import warnings
import os

warnings.filterwarnings('ignore')

# ── Load data ──────────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(BASE, 'data', 'survey_data.csv'), encoding='utf-8-sig')

# ── Encode ordinal variables ───────────────────────────────────────────────────
usage_map = {'Less than 30 min': 1, '30 min – 1 hr': 2,
             '1 – 2 hrs': 3, '2 – 4 hrs': 4, 'More than 4 hrs': 5}
dep_map   = {'No change': 0, 'Yes, slightly': 1, 'Yes, significantly': 2}
df['usage_num'] = df['Dail_AVG'].map(usage_map)
df['dep_score'] = df['AI_CreativeDependency'].map(dep_map)
df['num_tools'] = df['AI_Tools'].apply(
    lambda x: len([t for t in str(x).split(';') if t.strip() and t.strip() != 'Other (text box)'])
)
creative_change = df['Creative_Now'] - df['Creative_Before']

# ── Helper: tool popularity ────────────────────────────────────────────────────
tool_counts = {}
for tools in df['AI_Tools'].dropna():
    for t in tools.split(';'):
        t = t.strip()
        if t and t != 'Other (text box)':
            tool_counts[t] = tool_counts.get(t, 0) + 1
tool_counts = dict(sorted(tool_counts.items(), key=lambda x: -x[1]))

# ── Build results dict ─────────────────────────────────────────────────────────
results = {}

# Meta
results['meta'] = {
    'total_responses': int(len(df)),
    'collection_period': '8 Apr 2026 – 11 Apr 2026',
    'team': [
        {'name': 'Om Parekh',   'roll': 'E031'},
        {'name': 'Madhav Mehta','roll': 'E057'},
        {'name': 'Aarav Shah',  'roll': 'E056'},
    ]
}

# Demographics
daily_usage_order  = ['Less than 30 min','30 min – 1 hr','1 – 2 hrs','2 – 4 hrs','More than 4 hrs']
familiarity_order  = ['Less than 6 months','6–12 months','1–2 years','More than 2 years']
results['demographics'] = {
    'age':        df['Age_Group'].value_counts().to_dict(),
    'gender':     df['Gender'].value_counts().to_dict(),
    'occupation': df['Occupation'].value_counts().to_dict(),
    'field':      df['Fieal_Study'].value_counts().to_dict(),
    'ai_course':  df['AI_Course'].value_counts().to_dict(),
}

# AI Usage
results['ai_usage'] = {
    'daily_usage':    df['Dail_AVG'].value_counts().reindex(daily_usage_order, fill_value=0).to_dict(),
    'tool_popularity': tool_counts,
    'familiarity':    df['AI_Familiarity'].value_counts().reindex(familiarity_order, fill_value=0).to_dict(),
    'avg_documents':  round(float(df['AI_Documents'].mean()), 2),
    'avg_problem_solve': round(float(df['AI_ProbSolve'].mean()), 2),
    'avg_creative':   round(float(df['AI_Creative'].mean()), 2),
    'avg_tools_used': round(float(df['num_tools'].mean()), 2),
}

# Creativity
t_stat, p_val  = stats.ttest_rel(df['Creative_Before'], df['Creative_Now'])
w_stat, p_wilc = stats.wilcoxon(df['Creative_Before'], df['Creative_Now'])
results['creativity'] = {
    'avg_before':   round(float(df['Creative_Before'].mean()), 2),
    'avg_now':      round(float(df['Creative_Now'].mean()), 2),
    'avg_change':   round(float(creative_change.mean()), 2),
    'pct_increase': round(float((creative_change > 0).mean() * 100), 1),
    'pct_decrease': round(float((creative_change < 0).mean() * 100), 1),
    'pct_nochange': round(float((creative_change == 0).mean() * 100), 1),
    'scatter': [{'id': int(r['Id']), 'before': int(r['Creative_Before']), 'after': int(r['Creative_Now'])}
                for _, r in df.iterrows()],
    'paired_ttest': {'t': round(float(t_stat),4), 'p': round(float(p_val),4),  'significant': bool(p_val<0.05)},
    'wilcoxon':     {'stat': round(float(w_stat),2),'p': round(float(p_wilc),4),'significant': bool(p_wilc<0.05)},
}

# Dependency
results['dependency'] = {
    'distribution':    df['AI_CreativeDependency'].value_counts().to_dict(),
    'pct_some':        round(float((df['dep_score'] > 0).mean() * 100), 1),
    'avg_score':       round(float(df['dep_score'].mean()), 2),
    'creative_decline': df['AI_CreativeDecline'].value_counts().to_dict(),
    'thinking_decline': df['AI_ThinkingDecline'].value_counts().to_dict(),
    'occ_dep_crosstab': {occ: grp['AI_CreativeDependency'].value_counts().to_dict()
                         for occ, grp in df.groupby('Occupation')},
}

# Statistical Tests
merged = pd.concat([df['usage_num'], df['dep_score'], creative_change.rename('cc')], axis=1).dropna()
r_usage_cc, p_usage_cc   = stats.pearsonr(merged['usage_num'], merged['cc'])
r_dep_cc,   p_dep_cc     = stats.pearsonr(merged['dep_score'], merged['cc'])
r_trust_ps, p_trust_ps   = stats.pearsonr(df['AI_Trust'], df['ProbSolve_WithoutAI'])
r_tools_tr, p_tools_tr   = stats.pearsonr(df['num_tools'], df['AI_Trust'])
rho_usage_dep, p_spear   = stats.spearmanr(merged['usage_num'], merged['dep_score'])
ct  = pd.crosstab(df['Occupation'], df['AI_CreativeDependency'])
chi2,  p_chi,  dof,  _   = stats.chi2_contingency(ct)
ct2 = pd.crosstab(df['Gender'],     df['AI_CreativeDependency'])
chi2b, p_chib, dof2, _   = stats.chi2_contingency(ct2)
groups   = [g['Creative_Now'].values - g['Creative_Before'].values for _, g in df.groupby('Age_Group')]
f_stat, p_anova           = stats.f_oneway(*groups)
group_means = {n: round(float((g['Creative_Now'] - g['Creative_Before']).mean()),2)
               for n, g in df.groupby('Age_Group')}

results['statistical_tests'] = {
    'pearson_usage_creativity_change': {'r': round(float(r_usage_cc),3), 'p': round(float(p_usage_cc),4), 'significant': bool(p_usage_cc<0.05)},
    'pearson_dep_creativity_change':   {'r': round(float(r_dep_cc),3),   'p': round(float(p_dep_cc),4),   'significant': bool(p_dep_cc<0.05)},
    'pearson_trust_probsolve':         {'r': round(float(r_trust_ps),3), 'p': round(float(p_trust_ps),4), 'significant': bool(p_trust_ps<0.05)},
    'pearson_tools_trust':             {'r': round(float(r_tools_tr),3), 'p': round(float(p_tools_tr),4), 'significant': bool(p_tools_tr<0.05)},
    'spearman_usage_dep':              {'rho': round(float(rho_usage_dep),3),'p': round(float(p_spear),4), 'significant': bool(p_spear<0.05)},
    'chi2_occupation_dep':             {'chi2': round(float(chi2),4),  'p': round(float(p_chi),4),  'dof': int(dof),  'significant': bool(p_chi<0.05)},
    'chi2_gender_dep':                 {'chi2': round(float(chi2b),4), 'p': round(float(p_chib),4), 'dof': int(dof2), 'significant': bool(p_chib<0.05)},
    'anova_age_creativity':            {'f': round(float(f_stat),4), 'p': round(float(p_anova),4), 'significant': bool(p_anova<0.05), 'group_means': group_means},
}

# Regression
X = df[['usage_num','AI_Documents','AI_ProbSolve','AI_Creative','AI_Trust']].dropna()
y = df['Creative_Now'].loc[X.index]
reg  = LinearRegression().fit(X, y)
r2   = r2_score(y, reg.predict(X))
df_c = df[['usage_num','dep_score']].dropna()
reg2 = LinearRegression().fit(df_c[['usage_num']], df_c['dep_score'])
r2s  = r2_score(df_c['dep_score'], reg2.predict(df_c[['usage_num']]))

results['regression'] = {
    'multiple': {
        'r2': round(float(r2),4), 'r2_pct': round(float(r2)*100,1),
        'coefficients': {col: round(float(coef),4) for col,coef in zip(X.columns, reg.coef_)},
        'intercept': round(float(reg.intercept_),4),
    },
    'simple_usage_dep': {
        'slope': round(float(reg2.coef_[0]),4), 'intercept': round(float(reg2.intercept_),4),
        'r2': round(float(r2s),4),
        'scatter': [{'x': int(r['usage_num']), 'y': float(r['dep_score'])} for _, r in df_c.iterrows()],
    }
}

# Descriptive stats
desc_cols = ['AI_Documents','AI_ProbSolve','AI_Creative','Creative_Before','Creative_Now','ProbSolve_WithoutAI','AI_Trust']
results['descriptive_stats'] = {
    col: {'mean': round(float(df[col].mean()),2), 'std': round(float(df[col].std()),2),
          'min': int(df[col].min()), 'max': int(df[col].max()), 'median': float(df[col].median())}
    for col in desc_cols
}

# Correlation matrix
corr_vars = ['AI_Documents','AI_ProbSolve','AI_Creative','Creative_Before','Creative_Now',
             'ProbSolve_WithoutAI','AI_Trust','usage_num','dep_score']
cm = df[corr_vars].corr().round(3)
results['correlation_matrix'] = {v: {v2: round(float(cm.loc[v,v2]),3) for v2 in corr_vars} for v in corr_vars}
results['correlation_vars']   = corr_vars

# Save
out_path = os.path.join(BASE, 'analysis_data.json')
with open(out_path, 'w') as f:
    json.dump(results, f, indent=2)

print(f"✓ Analysis complete → {out_path}")
print(f"  Responses : {results['meta']['total_responses']}")
print(f"  Creativity change : {results['creativity']['avg_change']:+.2f}")
print(f"  Regression R²     : {results['regression']['multiple']['r2']}")
print(f"  Spearman ρ (usage→dep) : {results['statistical_tests']['spearman_usage_dep']['rho']}  p={results['statistical_tests']['spearman_usage_dep']['p']}")
