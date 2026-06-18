import json

with open(r"F:\kronos_v1_alt\analysis_results.json", "r") as f:
    results = json.load(f)

fully_sovereign = 0
high_risk = 0
medium_risk = 0
total = len(results)

missing_cfg = []
missing_contiguity = []
unnamed_returns = []
hardcoded_priors = []

table_rows = []

for point_num in sorted(results.keys(), key=lambda x: int(x)):
    data = results[point_num]
    
    risk = data["Risk"]
    if risk == "Low":
        fully_sovereign += 1
    elif risk == "High":
        high_risk += 1
    elif risk == "Medium":
        medium_risk += 1
        
    issues = data["Issues"]
    if "Missing config cache" in issues or "Missing engine kwarg" in issues:
        missing_cfg.append(point_num)
    if "Missing contiguity wrappers" in issues:
        missing_contiguity.append(point_num)
    if "Unnamed return" in issues:
        unnamed_returns.append(point_num)
    if data["Priors"] > 0:
        hardcoded_priors.append(point_num)
        
    row = f"| {point_num:5} | {data['Signature']:<9} | {data['Wiring']:<6} | {data['Priors']:<6} | {data['Contiguity']:<10} | {data['NamedReturn']:<12} | {data['Logging']:<7} | {risk:<4} | {', '.join(issues)} |"
    table_rows.append(row)

md = []
md.append("# KRONOS V5 — Full Health Dashboard\n")
md.append("## Overall Summary")
md.append("| Metric | Count | % |")
md.append("|--------|------:|---|")
md.append(f"| Fully Sovereign | {fully_sovereign} | {fully_sovereign/total*100:.1f}% |")
md.append(f"| High Risk | {high_risk} | {high_risk/total*100:.1f}% |")
md.append(f"| Medium Risk | {medium_risk} | {medium_risk/total*100:.1f}% |\n")

md.append("## Detailed Matrix (Top Issues First)\n")
md.append("| Point | Signature | Wiring | Priors | Contiguity | Named Return | Logging | Risk | Issues |")
md.append("|-------|-----------|--------|--------|------------|--------------|---------|------|--------|")
# Sort rows so High Risk is top, then Medium, then Low
sorted_keys = sorted(results.keys(), key=lambda x: (0 if results[x]["Risk"]=="High" else 1 if results[x]["Risk"]=="Medium" else 2, int(x)))
for k in sorted_keys:
    data = results[k]
    row = f"| {k:5} | {data['Signature']:<9} | {data['Wiring']:<6} | {data['Priors']:<6} | {data['Contiguity']:<10} | {data['NamedReturn']:<12} | {data['Logging']:<7} | {data['Risk']:<4} | {', '.join(data['Issues'])} |"
    md.append(row)

md.append("\n## Missing Items Summary")
md.append(f"- Files missing cfg wiring: {', '.join(missing_cfg) if missing_cfg else 'None'}")
md.append(f"- Files missing contiguity: {', '.join(missing_contiguity) if missing_contiguity else 'None'}")
md.append(f"- Files with unnamed returns: {', '.join(unnamed_returns) if unnamed_returns else 'None'}")
md.append(f"- Files with remaining hardcoded priors: {', '.join(hardcoded_priors) if hardcoded_priors else 'None'}\n")

md.append("## Recommendations")
if high_risk > 0:
    md.append("- **Immediate fixes**: Address the High Risk points, specifically looking for missing config cache setups and pandas usage inside njit.")
if medium_risk > 0:
    md.append("- **Next batch suggestions**: Address Medium Risk points, focusing on contiguity wrappers and fixing unnamed returns.")
if high_risk == 0 and medium_risk == 0:
    md.append("- All points are fully sovereign! No immediate fixes required.")
else:
    md.append("- **General Maintenance**: Ensure all points conform strictly to the V5 canonical signature, preventing config bleed.")

with open(r"F:\kronos_v1_alt\dashboard.md", "w") as f:
    f.write("\n".join(md))
