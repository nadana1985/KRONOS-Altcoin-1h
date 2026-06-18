import json

with open(r"F:\kronos_v1_alt\analysis_results_v6.json", "r") as f:
    results = json.load(f)

fully_sovereign = 0
high_risk = 0
medium_risk = 0
total = len(results)

missing_cfg = []
missing_contiguity = []
missing_signature = []
missing_engine = []
unnamed_returns = []
missing_logging = []
hardcoded_priors = []

for point_num in sorted(results.keys(), key=lambda x: int(x)):
    data = results[point_num]
    risk = data["Risk"]
    if risk == "Low": fully_sovereign += 1
    elif risk == "High": high_risk += 1
    elif risk == "Medium": medium_risk += 1
        
    issues = data["Issues"]
    if "Config Wiring Missing" in issues: missing_cfg.append(point_num)
    if "Missing Contiguity Wrapper" in issues: missing_contiguity.append(point_num)
    if "Signature Mismatch" in issues: missing_signature.append(point_num)
    if "No apply_override" in issues: missing_engine.append(point_num)
    if "Unnamed/Missing Return" in issues: unnamed_returns.append(point_num)
    if "No Logger in Except" in issues: missing_logging.append(point_num)
    if data["PriorsCount"] > 0: hardcoded_priors.append(point_num)

md = []
md.append("# KRONOS V6 — Strict Audit Dashboard (V6)")

md.append("## Overall Summary")
md.append("| Metric | Count | % |")
md.append("|--------|------:|---|")
md.append(f"| Fully Sovereign | {fully_sovereign} | {fully_sovereign/total*100:.1f}% |")
md.append(f"| High Risk | {high_risk} | {high_risk/total*100:.1f}% |")
md.append(f"| Medium Risk | {medium_risk} | {medium_risk/total*100:.1f}% |\n")

md.append("## Detailed Matrix (Top Issues First)\n")
md.append("| Point | Signature | Wiring | Priors | Contiguity | Named Return | Logging | Engine | Risk | Issues |")
md.append("|-------|-----------|--------|--------|------------|--------------|---------|--------|------|--------|")

sorted_keys = sorted(results.keys(), key=lambda x: (0 if results[x]["Risk"]=="High" else 1 if results[x]["Risk"]=="Medium" else 2, int(x)))
for k in sorted_keys:
    data = results[k]
    row = f"| {k:5} | {data['Signature']:<9} | {data['ConfigWiring']:<6} | {data['PriorsCount']:<6} | {data['Contiguity']:<10} | {data['NamedReturn']:<12} | {data['Logging']:<7} | {data['EngineIntegr']:<6} | {data['Risk']:<4} | {', '.join(data['Issues'])} |"
    md.append(row)

md.append("\n## Missing Items Summary")
md.append(f"- **Signature Mismatch**: {', '.join(missing_signature) if missing_signature else 'None'}")
md.append(f"- **Config Wiring Missing**: {', '.join(missing_cfg) if missing_cfg else 'None'}")
md.append(f"- **Missing Contiguity**: {', '.join(missing_contiguity) if missing_contiguity else 'None'}")
md.append(f"- **Unnamed/Missing Return**: {', '.join(unnamed_returns) if unnamed_returns else 'None'}")
md.append(f"- **No Logger in Except**: {', '.join(missing_logging) if missing_logging else 'None'}")
md.append(f"- **No apply_override**: {', '.join(missing_engine) if missing_engine else 'None'}")
md.append(f"- **Hardcoded Priors**: {', '.join(hardcoded_priors) if hardcoded_priors else 'None'}\n")

md.append("## Recommendations")
md.append("- **Immediate Action**: Address all **High Risk** points. Ensure all overrides implement the strict 4-param + kwargs signature, the engine kwarg and config wiring, contiguity wrapper for numba, and invoke `engine.apply_override`.")
md.append("- **Secondary Action**: Resolve **Medium Risk** items. Ensure `pd.Series`/`pd.DataFrame` named returns, and eradicate the hardcoded priors in favor of configuration caching.")
md.append("- **Observability Pass**: Insert robust `_logger.error` / `_logger.warning` blocks in all exception handlers.")

with open(r"F:\kronos_v1_alt\dashboard_v6.md", "w", encoding="utf-8") as f:
    f.write("\n".join(md))
