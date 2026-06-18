import pandas as pd
import os
from pathlib import Path

# ================== CONFIG ==================
file_name = "Summer Kit - AM ORS List.xlsx"   # ← Change if filename is different
sheet_name = 0                                # 0 = first sheet, or put sheet name like "Retail & WH"
split_column = "Sales team Name"
output_folder = "Sales_Teams_Python"
# ===========================================

print("Reading Excel file...")
df = pd.read_excel(file_name, sheet_name=sheet_name)

# Clean column names
df.columns = [str(col).strip() for col in df.columns]

# Remove empty rows
df = df.dropna(how='all').reset_index(drop=True)

print(f"Total rows: {len(df)}")
print(f"Unique Sales Teams: {df[split_column].nunique()}")

# Create output folder
output_path = Path(output_folder)
output_path.mkdir(exist_ok=True)

# Split and save
count = 0
for team_name, group in df.groupby(split_column):
    if pd.isna(team_name) or str(team_name).strip() == "":
        continue
    
    safe_name = str(team_name).strip().replace("/", "_").replace("\\", "_")[:100]
    output_file = output_path / f"{safe_name}.xlsx"
    
    group.to_excel(output_file, index=False)
    print(f"✅ Saved: {safe_name}.xlsx  ({len(group)} rows)")
    count += 1

print("\n🎉 Done! Created", count, "separate Excel files.")
print(f"Location: {output_path.resolve()}")