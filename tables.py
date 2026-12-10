"""Turns the catalogue into short lists for the router prompt."""
import yaml

catalogue = yaml.safe_load(open("catalogue/catalogue.yaml"))
tables = [table for domain in catalogue["domains"] for table in domain["tables"]]

# Example line:  - leads: lead_id, lead_status, contact_email
table_list = "\n".join(f"- {t['name']}: " + ", ".join(c["name"] for c in t["columns"]) for t in tables)

# Example line:  - lead_status in leads: AQL, MQL, SQL
label_list = "\n".join(f"- {c['name']} in {t['name']}: " + ", ".join(c["labels"])
                       for t in tables for c in t["columns"] if "labels" in c)
