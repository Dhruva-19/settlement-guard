"""
Settlement Guard - central settings.

ALL DATA IN THIS PROJECT IS SYNTHETIC (made up by code). No real bank or exchange data.

Every number below has a status tag:
  VERIFIED   = read in an official NSE / NSE Clearing (NCL) / SEBI circular (reference given)
  ASSUMPTION = our own simulation choice. NOT a market rule. Say so in interviews.
"""

# ---------- Run size ----------
SEED = 42                      # same seed -> same data every time
N_TRADES = 60_000              # ASSUMPTION
N_TRADE_DAYS = 250             # ASSUMPTION (about 1 year of working days)
START_DATE = "2025-01-06"      # ASSUMPTION (a Monday)
N_CLIENTS = 600                # ASSUMPTION
N_SECURITIES = 300             # ASSUMPTION

# ---------- Market rules (minutes after midnight of the stated day) ----------
# VERIFIED: compulsory T+1 for all securities from trade date 27-Jan-2023
#   NSE Clearing circular NCL/CMPT/54973 (23-Dec-2022); NSE circular NSE/CMTR/54992
SETTLEMENT_CYCLE_DAYS = 1      # T+1 = next WORKING day

# VERIFIED: custodian trade-confirmation cut-off moved from T day 7:30 PM to T+1 day 7:30 AM
#   NSE Clearing circular NCL/CMPT/53165 (01-Aug-2022). Same 07:30 on T+1 appears in the SEBI
#   T+1 activity schedule (sebi.gov.in, Chapter-3 p.3 of 32; screenshot seen 19-Dec-2026,
#   document title/date not visible in the screenshot - re-confirm the exact document name).
CUSTODIAN_CONFIRM_CUTOFF_MIN = 7 * 60 + 30     # 07:30 on T+1

# VERIFIED (normal T+1 settlement type M): securities must be in the pool account by 10:30 on T+1
#   (NSE Clearing Securities Settlement page, updated 10-Mar-2026). Pay-in of securities AND funds
#   by 11:00 on T+1 is in the SEBI T+1 activity schedule (same screenshot as above).
#   So: NSE asks for securities earlier (10:30) than the SEBI outer limit (11:00). NOTE: the 08:00 / 10:00 pay-in seen in
#   NCL/CMPT/72224 (Jan 2026) is for auction type A on a holiday-compressed day. NOT the normal day.
SECURITIES_PAYIN_CUTOFF_MIN = 10 * 60 + 30     # 10:30 on T+1 (SELL side must be ready)
FUNDS_PAYIN_CUTOFF_MIN = 10 * 60 + 30   # 10:30 on T+1 (BUY side must be ready)         # 10:30 on T+1 (NSE Clearing funds page)              # 11:00 on T+1 (BUY side must be ready)
# VERIFIED (corrected 19-Dec-2026): final securities pay-out deadline is 15:30, extended from 13:30
#   by SEBI/HO/MRD/MRD-PoD-2/P/CIR/2024/137 (10-Oct-2024), as stated on the NSE Clearing page.
#   (The older 13:30 still shows in the older SEBI schedule table.) Day 6: circular listing seen on sebi.gov.in (dated 10-Oct-2024); full text not read line by line.
PAYOUT_MIN = 15 * 60 + 30                      # 15:30 on T+1 (NOT used in labels)
# ASSUMPTION: SSI (saved delivery details) must be matched before the securities cut-off
SSI_CUTOFF_MIN = SECURITIES_PAYIN_CUTOFF_MIN

# VERIFIED: normal market 09:15 to 15:30 (NSE pre-open page; brokers agree)
MARKET_OPEN_MIN = 9 * 60 + 15
MARKET_CLOSE_MIN = 15 * 60 + 30

# ASSUMPTION: ops teams are quiet between 21:00 on T and 05:30 on T+1
OPS_QUIET_START_MIN = 21 * 60
OPS_RESTART_MIN = 5 * 60 + 30

# NOT MODELLED (limitation): exchange holidays. Only weekends are skipped.

# ---------- Column groups (stops "leakage") ----------
# Known when the trade is executed -> allowed as model inputs
EX_ANTE_COLUMNS = [
    "client_type", "requires_custodian", "side", "notional_inr", "notional_vs_client_avg",
    "security_liquidity_tier", "is_amended", "ssi_on_file", "client_age_days",
    "client_fail_rate_proxy", "exec_minute_of_day", "day_trade_count", "day_load_ratio",
    "calendar_gap_days", "minutes_exec_to_cutoff",
]
# Only known AFTER the cut-off -> NEVER use as model inputs
OUTCOME_COLUMNS = ["failed", "fail_reason", "completion_ts", "minutes_late"]
