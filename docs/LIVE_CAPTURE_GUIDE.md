# Live Capture Guide (Passive, Optional)

Live capture is an optional, passive, read-only feature. It is **disabled by default**. Simulation, dataset analysis, PCAP analysis, alerts, incidents and reports work without it.

## What it does and does not do

- Captures packet **metadata** from an explicitly selected network interface using Scapy (with Npcap on Windows).
- Aggregates packets into bidirectional flows using idle/active timeouts and a flow cap.
- Extracts the same 23 features used by the trained model and runs the real hybrid detection pipeline.
- Persists flows, predictions, alerts and SSE updates with source label `live_capture`.
- **Does not** store packet payloads, send packets, inject traffic, intercept/drop connections, or change firewall/network settings.
- Only observes traffic **visible to the selected interface on this host**. A normal laptop cannot automatically see all devices on a switched network; you may need port mirroring/SPAN to see other hosts' traffic. Do not attempt to monitor networks you are not authorized to observe.

## Prerequisites (Windows)

1. **Install Npcap** from <https://npcap.com/>.
   - Enable *WinPcap API-compatible Mode*.
   - *Support raw 802.11 traffic* is not required.
   - Optional: select *Allow non-admin users to use Npcap* if you do not want to run the backend elevated.
2. **Restart the backend** after installing Npcap.
3. **Run with sufficient privileges**: usually an elevated (Administrator) PowerShell for `start.ps1` / uvicorn. Do not change system-wide security settings.
4. **Enable in Settings**: sign in as administrator → **Settings → Live Capture** → enable live capture and set default duration, maximum duration, idle timeout and max packets. (Capture preflight checks Npcap and lists interfaces; use refresh if interfaces change.)
5. **Confirm authorization**: you must be authorized to monitor traffic on the selected interface. The Start dialog requires an explicit authorization checkbox; the API rejects requests without `authorization_confirmed=true`.

The application never installs Npcap or requests elevation silently.

## Using live capture

1. Open **Simulation Lab → Live capture (passive)**.
2. Review the preflight panel. If unavailable, it shows the reason and guidance (e.g. Npcap missing, driver not loaded).
3. Select an interface from the list (non-loopback adapters with IPs are shown).
4. Set:
   - **Duration** (seconds, bounded by server max, default 300 s cap).
   - **Max packets** (10–500,000; default 20,000).
   - **Idle timeout** (2–300 s; flows are finalized after this much inactivity; open flows are flushed when capture stops).
5. Read the visibility notice and tick the authorization confirmation.
6. Start capture. The UI shows status (`starting`, `running`, `stopping`, `completed`, `failed`), elapsed time, packets seen/ignored, flows processed, verdict counts, alerts created/updated, and last session summary.
7. Stop manually, or let it stop at the duration or packet limit. Resources are released and the sniffer stops; the backend also stops capture on shutdown.

Only one data source runs at a time: stop an active simulation/monitoring run before starting live capture.

## After capture

- Flows appear in **Live Traffic Monitor** with data source "Live capture" and in **Threat Detection** alerts (dedup scope `live`).
- A capture summary is stored (`last_capture_summary` setting) and appears in preflight/settings and the **Capture Session Summary** report.
- Each start/stop/completion/failure is in **System Logs → Audit trail**.
- No raw packets are stored.

## Troubleshooting

| Message / symptom | Cause | Fix |
|---|---|---|
| "Npcap is not installed (or Scapy did not detect it)" | Npcap missing or Scapy not seeing wpcap.dll | Install Npcap with WinPcap-compatible mode; restart backend |
| "Capture permission denied" / "winpcap is not installed" at start | Backend not elevated and Npcap non-admin option not set | Run backend as Administrator, or reinstall Npcap with "Allow non-admin users to use Npcap" |
| "Live capture is disabled by default" | Setting not enabled | Admin → Settings → Live Capture → enable |
| "authorization required" | Authorization flag not confirmed | Tick the authorization confirmation in the UI |
| "Unknown interface" | Stale interface list | Refresh interface list with preflight refresh and select a listed adapter |
| "A synthetic simulation or monitoring run is active" | Another data source is running | Stop the simulation first |
| "The selected interface could not be opened" | Interface inactive/removed/VPN adapter issue | Choose an active adapter (e.g. Wi-Fi/Ethernet with an IP) and retry |
| 0 packets seen | Interface idle, wrong adapter, or VPN/bridged traffic not visible | Confirm activity on the selected adapter; check adapter selection |
| Capture status endpoint is 200 but `available=false` | Preflight dependency check failed | Read `preflight.reason` |

## Capturing safely and ethically

- Only monitor interfaces and traffic you own or are explicitly authorized to observe (lab, own devices, approved environment).
- Prefer short bounded sessions (e.g. 30–60 s, small packet cap).
- Do not attempt to collect passwords, tokens or payloads — the application does not store payloads by design.
- Do not use this to intercept others' communications or bypass access controls.

## Verification status on the delivery machine

Update (2026-12-26, Phases 1–6): Npcap **is** installed on this machine and preflight reports `available=true`, `npcap_installed=true`. Recorded user evidence in `data/nids_sentinel.db` (table `audit_logs` + `system_settings.last_capture_summary`):

- Capture `CAP-15E4A1DEFE` on interface **Wi-Fi**, stop reason `user_stopped`, duration 5.706 s.
- 1,500 packets seen, 123 ignored, 112 flows processed; verdicts benign 3 / suspicious 46 / malicious 63; 90 new + 11 updated alerts.
- Latency: decision-after-finalization avg 3614.27 ms (p95 5550.05 ms); inference batch avg 1980.46 ms.
- Raw packets were not stored; flows persisted with `source='live_capture'` (112 rows, 23 features each).

The capture manager, authorization checks, limits, aggregation and cleanup remain covered by mocked automated tests in `backend/tests/test_simulation_capture_pcap.py`, and live-capture feature compatibility with the benchmark models was confirmed (112 flows scored successfully; `derive_flow_features` keys match the 23-feature schema).
