# Headline review guide

For a blind review, read the headline alone. Keep the dashboard closed until you save your answers. If you have seen a prediction before, record this limitation when reporting the comparison. Use the same definitions for positive and negative news.

## One primary sector

Choose the subject affected by the action. A regulator discussing bank loans usually belongs under Banking. Use the cross-sector option when a headline clearly concerns the financial system or several sectors.

| Key | Sector | Typical subject |
|---|---|---|
| 1 | Banking | Commercial banks, mortgages, deposits |
| 2 | Capital markets | Shares, exchanges, funds, securities issuance |
| 3 | Central banking & FX | Monetary policy, official reserves, currency |
| 4 | Public finance | Government budgets, taxes, sovereign investment |
| 5 | Digital finance | Payments, crypto, fintech platforms |
| 6 | Nonbank financing | Leasing, P2P loans, microfinance |
| 7 | Insurance & pensions | Insurance claims, policies, retirement funds |
| 8 | Industry & commerce | Nonfinancial companies, industry, trade |
| 9 | Cross-sector finance | Several financial sectors or the whole system |

## Zero or more risks

| Key | Exposure | What to look for |
|---|---|---|
| Q | Credit | Borrowing, repayment, loan growth, defaults |
| W | Liquidity | Cash availability, withdrawals, financing gaps, reserves |
| E | Market | Currency, rates or securities prices |
| R | Operational | System failure, scams, fraud or cyberattacks |
| T | Compliance | Rule changes, enforcement, sanctions or breaches |
| Y | Strategic | Mergers, major changes to business strategy or competition |
| U | No clear risk | No specific exposure supported by the wording |

Select multiple risks only if the title supports each. A withdrawal delay caused by an app outage supports Operational. Add Liquidity only if the wording also indicates a cash constraint. No clear risk excludes every positive label. Enter advances. Skip lets you return later. The CSV stores risks separated by a vertical bar.

An editorial topic describes the event, for example Fraud & enforcement or Monetary policy & rates. It is independent of sector and risk selection. The study does not train a topic classifier. The categories are project definitions, not a regulatory taxonomy.

## How the AI references were prepared

Codex assigned one primary sector, topic and risk (including no clear risk) in the original 643-title version. The expanded version added secondary exposures to selected original rows and annotated 357 more ANTARA headlines. Some judgments changed after inspecting earlier model errors. The frozen CSV preserves the resulting assignments. A human should judge all 100 test headlines independently before comparing with these results. Changing the archive fields does not alter the test labels.
