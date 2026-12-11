# Data handling statement

This project uses no real company data. The metadata catalogue (`catalogue/catalogue.yaml`) is
synthetic. It copies the shape of our marketing data (leads, accounts, propensity tiers, install
base, campaigns and web activity) and the business rules that apply to it, but every team name,
date, percentage and cut-off is made up or rounded. The catalogue holds only descriptions of
columns, never rows of data, so it contains no customer names, email addresses, account IDs,
revenue or other figures. The company (HPE) is named, but no internal figures or customer details are given. Product family
names are HPE's public product lines, used only as labels. The golden set questions were written by hand from everyday questions that
analysts ask, with no customer details in them. Prompts sent to Groq through OpenRouter (gpt-oss-20b) contain only
this synthetic catalogue and the test questions, and OpenRouter is set not to let providers train
on them. The API keys are kept in a local `.env` file that git ignores.
