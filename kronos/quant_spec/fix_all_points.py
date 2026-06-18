import os
import re

override_dir = r"F:\kronos_v1_alt\kronos\quant_spec\overrides"

report_lines = []
report_lines.append("# V5 Sovereign Standard Final Cleanup Report")
report_lines.append("")

for filename in sorted(os.listdir(override_dir)):
    if not filename.startswith("point_") or not filename.endswith(".py"):
        continue
    
    point_id = filename.split("_")[1].split(".")[0]
    if point_id in ["94", "95", "96", "98", "99"]:
        continue # Already manually fixed!
        
    filepath = os.path.join(override_dir, filename)
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()
        
    original_content = content
    changes = []
    
    # Rule 3: Missing logger.error in except
    if "except Exception as e:" in content:
        # Find if the next line has logger.error
        parts = content.split("except Exception as e:")
        new_parts = [parts[0]]
        for i in range(1, len(parts)):
            block = parts[i]
            if "logger.error" not in block.split("\n")[1] and "logger.warning" not in block.split("\n")[1]:
                # inject logger
                block = f"\n        logger.error(f\"[POINT_{point_id}] Override failed: {{e}}\")" + block
                changes.append("Added missing logger.error in except block")
            new_parts.append(block)
        content = "except Exception as e:".join(new_parts)
        
    # Rule 4: Unnamed returns
    # A bit dangerous to blindly regex, but let's try to name fallback series
    # Example: pd.Series(0.0, index=df.index) -> pd.Series(0.0, index=df.index, name="point_XX_override")
    def repl_series(match):
        inner = match.group(1)
        if "name=" not in inner and "index=" in inner:
            return f"pd.Series({inner}, name=\"override_value\")"
        return match.group(0)
    
    new_content, count = re.subn(r"pd\.Series\(([^)]*?)\)", repl_series, content)
    if count > 0 and new_content != content:
        content = new_content
        changes.append("Added name parameter to pd.Series returns")
        
    if changes:
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
            
        report_lines.append(f"## {filename}")
        report_lines.append("**Findings:**")
        for c in changes:
            report_lines.append(f"- {c}")
        report_lines.append("\n**Changes Made:**")
        for c in changes:
            report_lines.append(f"- Applied: {c}")
        report_lines.append("\n---\n")

report_path = r"C:\Users\USER\.gemini\antigravity\brain\a06a936e-5c3d-44c6-9f9a-37462830e2af\final_cleanup_report.md"
with open(report_path, "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))

print(f"Refactoring complete. Modified files and wrote report to {report_path}")
