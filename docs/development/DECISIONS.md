# Decisions Log

| ID | Date | Decision | Status | Reason |
|---|---|---|---|---|
| D-001 | 2026-11-27 | Use one shared monorepo with separate member-owned module folders | CONFIRMED | Enables integration with clear ownership |
| D-002 | 2026-11-27 | Treat API/evidence contracts as drafts until team review | CONFIRMED | Prevents accidental interface lock-in |
| D-003 | 2026-11-28 | Sentinel-2 L2A from AWS Open Data (Earth Search STAC); Sentinel-1 RTC from Microsoft Planetary Computer | PROPOSED | No credentials, no download quotas, analysis-ready COGs; S1 GRD on AWS is requester-pays and would need keys |
| D-004 | 2026-11-28 | Demo geography: Cauvery delta paddy belt (Thanjavur/Thiruvarur) | PROPOSED | Paddy-dominant; S2 every ~5 days and S1 every 12 days (one consistent orbit) confirmed in catalogues for Aug-Nov 2026 |
| D-005 | 2026-11-28 | Secret scanning via git hooks + CI; no AWS keys in any repo file | PROPOSED | Repo is public; see docs/development/SECRETS_POLICY.md |

## New decision template
### D-XXX — Title
- Date:
- Status: PROPOSED / CONFIRMED / SUPERSEDED
- Context:
- Options:
- Decision:
- Reason:
- Affected modules:
- Follow-up:
