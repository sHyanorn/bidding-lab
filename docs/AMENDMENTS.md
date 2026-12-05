# Amendments

Changes after the registration (PREREGISTRATION 15): what changed, why, and whether the change was made after R4. A rerun of an interrupted read is recorded here too (PREREGISTRATION 12).

## A001 `conversion` sets the delay of the λ fit
- Date: 2026-12-05, before R3 and R4
- Change: none to any computation. PREREGISTRATION 2 lists the column as "`conversion` (counts only)", while METHODS 5.1 and S5b (PREREGISTRATION 11) also use it to set the delay of the λ fit: `x = conversion_timestamp - timestamp` on rows with `conversion = 1` and -1 on the others, the notebook's `gap_click_sale` (cell 7). The code follows METHODS 5.1
- Why: the column list and the definitions disagree; this entry records which one the code follows
- After R4: no
