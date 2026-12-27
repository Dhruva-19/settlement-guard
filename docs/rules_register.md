# Rules Register (what is real, what is our choice)

**All trade data is SYNTHETIC.** Only the timings marked VERIFIED come from official sources. Checked 19-Dec-2026.

| # | Rule / number | Value | Source | Status |
|---|---|---|---|---|
| 1 | Law behind T+1 | SEBI allowed T+1 on an optional basis from 01-Jan-2022 | SEBI/HO/MRD2/DCAP/P/CIR/2021/628 (07-Sep-2021) | VERIFIED |
| 2 | T+1 made compulsory | All securities from trade date 27-Jan-2023 | NSE Clearing NCL/CMPT/54973 (23-Dec-2022) | VERIFIED |
| 3 | Custodian confirmation cut-off | T+1, 07:30 AM (was T day 07:30 PM) | NSE Clearing NCL/CMPT/53165 (01-Aug-2022) | VERIFIED 2022 (NSE). Same 07:30 in SEBI T+1 schedule (screenshot, doc title/date not visible). Still look for a 2025/26 circular |
| 4 | Securities pay-in (normal type M) | In pool account by 10:30 on T+1 | NSE Clearing website, "Clearing - Equities" | VERIFIED |
| 5a | Pay-in of securities and funds (SEBI limit) | 11:00 on T+1 | SEBI T+1 activity schedule (screenshot, Chapter-3 p.3 of 32) | VERIFIED (doc title/date to be noted) |
| 5b | Final pay-out of securities | **15:30** on T+1 (was 13:30) | NSE Clearing page (upd. 10-Mar-2026) citing SEBI/HO/MRD/MRD-PoD-2/P/CIR/2024/137 (10-Oct-2024) | VERIFIED (Day 6): circular exists on sebi.gov.in, dated 10-Oct-2024, title 'Change in timing for securities payout in the Activity schedule for T+1 Rolling Settlement'; NSE page says pay-out extended 13:30 -> 15:30 citing it. Full PDF text still not read line by line |
| 5c | Direct pay-out to client demat; internal-shortage auction | Mandatory | SEBI/HO/MIRSD/MIRSD-PoD1/P/CIR/2024/75 (05-Jun-2024); NCL/CMPT66689 (14-Feb-2025) | VERIFIED via NSE page. Not modelled yet |
| 6 | 08:00 / 10:00 pay-in seen in NCL/CMPT/72224 | Only for auction type A on a holiday-compressed day (16-Jan-2026) | NCL/CMPT/72224 | NOT the normal day. Day 4 code first used it by mistake. Fixed |
| 7 | Short deliveries | Buy-in auction on T+1, settled T+2 | NSE Clearing website | VERIFIED |
| 8 | Market hours | 09:15 to 15:30 | NSE pre-open page and brokers | VERIFIED |
| 9 | Holidays | Not modelled | | LIMITATION |
| 10 | Step order, delay sizes, problem rates, quiet ops time 21:00 to 05:30, SSI deadline | | Our design | ASSUMPTION |
| 11 | Base fail rate about 3% | | Our design, not a real market figure | ASSUMPTION |

## Notes
- NSE Clearing asks for securities and funds by 10:30 on T+1 (Securities Settlement page, updated 10-Mar-2026; Funds Settlement page, updated 26-Feb-2026). SEBI's schedule shows 11:00 as the outer limit. An older NSE FAQ still shows 11:00. We use 10:30 for both.
- Pay-out time is NOT used in the fail label. The label only uses pay-in, SSI and custodian deadlines.
- NSE says F&O-stock trading hours changed on 07-Dec-2026 (closing auction). Normal cash-market hours stay 09:15 to 15:30.
