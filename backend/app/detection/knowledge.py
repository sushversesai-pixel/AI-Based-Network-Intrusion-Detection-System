"""Local MITRE ATT&CK aligned threat knowledge base.

Mappings are contextual associations between flow-level evidence and publicly
documented ATT&CK techniques. They are not definitive attribution and are not
forced when the available telemetry cannot justify a technique.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any

ATTACK_REF = "https://attack.mitre.org/techniques/"

_ENTRIES: dict[str, dict[str, Any]] = {
    "Benign": {
        "description": "Traffic consistent with normal business or user activity. No supervised, anomaly or rule-based signal exceeded its configured threshold for this flow.",
        "indicators": ["Complete TCP handshakes or normal request/response exchanges", "Expected destination service ports", "No rule evidence in the observation window"],
        "defensive_controls": ["Maintain baseline traffic visibility", "Keep detection models and rules updated", "Monitor for changes in baseline behaviour"],
        "investigation_steps": ["No action required unless correlated with other alerts", "Escalate if the same host later raises alerts"],
        "mitre": [],
        "references": [],
        "caveat": "A benign verdict means no configured detector flagged this flow; it does not prove the traffic is safe.",
    },
    "DoS": {
        "description": "Denial-of-service-like flow behaviour: large numbers of packets or connection attempts with high packet rates, often with incomplete TCP handshakes and heavy SYN usage.",
        "indicators": ["Very high packets-per-second", "High SYN count relative to ACK count", "Many incomplete connections from the same source", "Short flow durations with small packet sizes"],
        "defensive_controls": ["Rate limiting at the perimeter", "SYN cookies / connection limits on exposed services", "Upstream scrubbing or provider DDoS protection", "WAF / load balancer rate controls"],
        "investigation_steps": ["Confirm whether the destination service is degraded", "Review firewall, load balancer and server logs for the source", "Check whether the source is expected to send high-rate traffic", "Consider temporary rate limiting through authorized change control"],
        "mitre": [
            {"tactic": "Impact", "tactic_id": "TA0040", "technique_id": "T1499", "technique": "Endpoint Denial of Service", "justification": "Flow-level flood pattern consistent with exhausting endpoint resources."},
            {"tactic": "Impact", "tactic_id": "TA0040", "technique_id": "T1498", "technique": "Network Denial of Service", "justification": "High-volume traffic may also target network bandwidth."},
        ],
        "references": [
            {"title": "MITRE ATT&CK T1499 - Endpoint Denial of Service", "url": ATTACK_REF + "T1499/"},
            {"title": "MITRE ATT&CK T1498 - Network Denial of Service", "url": ATTACK_REF + "T1498/"},
            {"title": "NIST SP 800-61 - Incident Handling Guide", "url": "https://csrc.nist.gov/pubs/sp/800/61/r2/final"},
        ],
        "caveat": "Flow features cannot confirm application-layer exhaustion; validate with service health and server telemetry.",
    },
    "DDoS": {
        "description": "Distributed denial-of-service-like behaviour: flood patterns observed from many source IP addresses towards the same service or host.",
        "indicators": ["Similar high-rate flows from many distinct sources", "Incomplete handshakes and SYN-heavy flows", "Common destination service port"],
        "defensive_controls": ["Upstream scrubbing or ISP-level DDoS mitigation", "Edge rate limiting and connection limits", "Anycast / load balancing resilience", "Alerting on service latency and error rates"],
        "investigation_steps": ["Correlate alerts by destination and time window", "Verify service availability and latency", "Review perimeter logs for the source set", "Engage the network or provider incident process for scrubbing"],
        "mitre": [
            {"tactic": "Impact", "tactic_id": "TA0040", "technique_id": "T1498", "technique": "Network Denial of Service", "justification": "Distributed high-volume flow pattern consistent with network/transport flooding."},
        ],
        "references": [
            {"title": "MITRE ATT&CK T1498 - Network Denial of Service", "url": ATTACK_REF + "T1498/"},
            {"title": "CISA - Understanding and Responding to Distributed Denial-of-Service Attacks", "url": "https://www.cisa.gov/resources-tools/resources/understanding-and-responding-distributed-denial-service-attacks"},
        ],
        "caveat": "Per-flow models cannot reliably separate DoS from DDoS; the distinction here comes from source diversity observed across alerts.",
    },
    "Port Scan": {
        "description": "Reconnaissance-like behaviour: many short connection attempts towards different destination ports or hosts, typically SYN-only with no completed handshake.",
        "indicators": ["Many distinct destination ports from one source in a short window", "Short flows with 1-3 packets", "SYN without matching ACK", "Incomplete connections"],
        "defensive_controls": ["Firewall default-deny ingress policy", "Rate limiting and connection tracking", "Close or restrict unnecessary exposed services", "IDS/IPS rules for scanning activity"],
        "investigation_steps": ["Identify the scanning source host and its owner", "Check which ports responded successfully (firewall/endpoint logs)", "Review subsequent authentication or exploit attempts from the same source", "Consider blocking or isolating the source through authorized procedures"],
        "mitre": [
            {"tactic": "Discovery", "tactic_id": "TA0007", "technique_id": "T1046", "technique": "Network Service Discovery", "justification": "Port-diversity and SYN-only flow evidence indicates service discovery attempts."},
        ],
        "references": [
            {"title": "MITRE ATT&CK T1046 - Network Service Discovery", "url": ATTACK_REF + "T1046/"},
            {"title": "MITRE ATT&CK TA0007 - Discovery", "url": "https://attack.mitre.org/tactics/TA0007/"},
        ],
        "caveat": "Authorized vulnerability scanners also produce this pattern; confirm against change records.",
    },
    "Reconnaissance": {
        "description": "Reconnaissance-like activity: a host contacts many distinct destinations or services, consistent with network discovery.",
        "indicators": ["High destination-IP diversity from one source", "Short, repeated connection attempts", "Low data transfer per destination"],
        "defensive_controls": ["Network segmentation and egress filtering", "Firewall logging and deny-by-default egress", "Authorized scanner inventory"],
        "investigation_steps": ["Identify the source host and whether a scan was authorized", "Review contacted destinations for sensitive assets", "Check follow-up connections to any responsive hosts"],
        "mitre": [
            {"tactic": "Discovery", "tactic_id": "TA0007", "technique_id": "T1046", "technique": "Network Service Discovery", "justification": "High destination diversity is consistent with network service discovery."},
        ],
        "references": [{"title": "MITRE ATT&CK T1046 - Network Service Discovery", "url": ATTACK_REF + "T1046/"}],
        "caveat": "High fan-out is also normal for proxies, load balancers and monitoring agents.",
    },
    "Brute Force": {
        "description": "Repeated short login-style connections to a remote-access service, consistent with credential guessing against services such as SSH, RDP or FTP.",
        "indicators": ["Many short flows to one remote-access port from a single source", "Similar packet sizes across attempts", "Repeated connection attempts in a short window"],
        "defensive_controls": ["Account lockout and rate limiting", "MFA on remote-access services", "Restrict management interfaces to trusted networks", "Monitor authentication logs"],
        "investigation_steps": ["Review authentication logs for the targeted service", "Check whether any attempt succeeded", "Verify the source is not an approved automation or scanner", "Apply lockout / rate limiting through authorized procedures"],
        "mitre": [
            {"tactic": "Credential Access", "tactic_id": "TA0006", "technique_id": "T1110", "technique": "Brute Force", "justification": "Repeated connection attempts to a remote-access service are consistent with credential guessing."},
        ],
        "references": [
            {"title": "MITRE ATT&CK T1110 - Brute Force", "url": ATTACK_REF + "T1110/"},
            {"title": "MITRE ATT&CK TA0006 - Credential Access", "url": "https://attack.mitre.org/tactics/TA0006/"},
        ],
        "caveat": "Flow-level telemetry cannot confirm failed or successful authentication; authentication logs are required.",
    },
    "Botnet": {
        "description": "Periodic or beacon-like communication with a small number of remote endpoints, consistent with command-and-control check-ins.",
        "indicators": ["Regular inter-connection intervals to the same destination", "Small, consistent flow sizes", "Long observation window with low interval variance"],
        "defensive_controls": ["Egress filtering and DNS monitoring", "Proxy enforcement for outbound traffic", "Endpoint detection and response on the internal host", "Block known C2 indicators through authorized processes"],
        "investigation_steps": ["Identify the internal host and its user", "Review DNS and proxy logs for the destination", "Inspect endpoint telemetry for the host", "Consider network isolation through authorized procedures if confirmed"],
        "mitre": [
            {"tactic": "Command and Control", "tactic_id": "TA0011", "technique_id": "T1071", "technique": "Application Layer Protocol", "justification": "Periodic connections to a fixed remote service are consistent with application-layer C2."},
        ],
        "references": [
            {"title": "MITRE ATT&CK T1071 - Application Layer Protocol", "url": ATTACK_REF + "T1071/"},
            {"title": "MITRE ATT&CK TA0011 - Command and Control", "url": "https://attack.mitre.org/tactics/TA0011/"},
        ],
        "caveat": "Periodic traffic is also produced by software update checks, NTP and monitoring agents.",
    },
    "Web Attack": {
        "description": "HTTP/HTTPS flow pattern whose size and timing characteristics resemble web exploitation attempts, such as injection or cross-site scripting probes.",
        "indicators": ["Asymmetric request sizes toward web ports", "Repeated short HTTP flows from one source", "Flow sizes differing from normal browsing baseline"],
        "defensive_controls": ["Web application firewall", "Input validation and secure coding", "Keep web frameworks patched", "Rate limiting and bot mitigation"],
        "investigation_steps": ["Review web server and WAF logs for the source", "Check for error responses or unusual URLs", "Verify the application version against known vulnerabilities", "Escalate to application owners if probes appear targeted"],
        "mitre": [
            {"tactic": "Initial Access", "tactic_id": "TA0001", "technique_id": "T1190", "technique": "Exploit Public-Facing Application", "justification": "Web-port flow pattern is consistent with exploitation attempts against a public-facing service."},
        ],
        "references": [
            {"title": "MITRE ATT&CK T1190 - Exploit Public-Facing Application", "url": ATTACK_REF + "T1190/"},
            {"title": "OWASP Top 10", "url": "https://owasp.org/www-project-top-ten/"},
        ],
        "caveat": "Flow metadata cannot inspect HTTP payloads; confirm with WAF/web logs before concluding an exploit was attempted.",
    },
    "Unknown Anomaly": {
        "description": "The flow deviates significantly from the normal-traffic baseline according to the Isolation Forest model but was not confidently matched to a known attack class.",
        "indicators": ["Anomaly score above the configured threshold", "Feature values unusual relative to benign reference traffic"],
        "defensive_controls": ["Continue monitoring the source and destination", "Validate unusual services against asset inventory", "Ensure logging coverage for the involved hosts"],
        "investigation_steps": ["Inspect the flow features in the flow inspector", "Compare with recent activity from the same source", "Check host and service logs around the event time", "Escalate if similar anomalies repeat"],
        "mitre": [],
        "references": [{"title": "scikit-learn - Isolation Forest", "url": "https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html"}],
        "caveat": "Anomalies are labelled suspicious, not confirmed zero-day attacks. Anomaly detection produces false positives on rare legitimate behaviour.",
    },
    "Suspicious Activity": {
        "description": "Rule-based evidence indicates behaviour that warrants review, without enough supervised or anomaly evidence to attribute a specific attack category.",
        "indicators": ["One or more heuristic detection rules triggered", "Elevated heuristic risk score"],
        "defensive_controls": ["Review the triggered rule evidence", "Confirm whether the behaviour is expected for the asset", "Maintain asset inventory and criticality labels"],
        "investigation_steps": ["Open the related flows and review triggered rule evidence", "Check whether the source is an approved scanner, backup or automation host", "Correlate with other alerts from the same source", "Record findings and mark false positive when confirmed benign"],
        "mitre": [],
        "references": [],
        "caveat": "Rule thresholds are heuristics and may require tuning for your environment.",
    },
    "Malicious": {
        "description": "Generic malicious label (for example a binary-labelled dataset where attack sub-types are not available).",
        "indicators": ["Supervised model predicted the malicious class", "Correlate with rule and anomaly evidence"],
        "defensive_controls": ["Review related logs for the involved hosts", "Apply least-privilege and segmentation controls"],
        "investigation_steps": ["Inspect the flow and related alerts", "Correlate with host and application logs"],
        "mitre": [],
        "references": [],
        "caveat": "No attack sub-type mapping is available for this label.",
    },
}

_GENERIC: dict[str, Any] = {
    "description": "This category comes from the trained dataset's labels. No specific local knowledge entry exists for it, so only generic guidance is provided.",
    "indicators": ["Supervised model predicted this dataset-specific attack category", "Review the model's per-class metrics for reliability"],
    "defensive_controls": ["Maintain logging on the involved hosts", "Apply segmentation and least privilege"],
    "investigation_steps": ["Inspect the flow features and related alerts", "Correlate with host, application and authentication logs", "Record analyst findings in the alert notes"],
    "mitre": [],
    "references": [{"title": "MITRE ATT&CK Enterprise Matrix", "url": "https://attack.mitre.org/matrices/enterprise/"}],
    "caveat": "MITRE ATT&CK mapping is intentionally omitted because the available evidence does not justify a specific technique.",
}

_ALIASES = {
    "dos": "DoS",
    "ddos": "DDoS",
    "port scan": "Port Scan",
    "portscan": "Port Scan",
    "reconnaissance": "Reconnaissance",
    "brute force": "Brute Force",
    "botnet": "Botnet",
    "web attack": "Web Attack",
    "unknown anomaly": "Unknown Anomaly",
    "suspicious activity": "Suspicious Activity",
    "benign": "Benign",
    "malicious": "Malicious",
    "attack": "Malicious",
    "normal": "Benign",
}

DISCLAIMER = (
    "MITRE ATT&CK entries are contextual associations based on flow-level evidence, "
    "not definitive attribution of an attacker or campaign."
)


def knowledge_keys() -> list[str]:
    return list(_ENTRIES.keys())


def get_knowledge(category: str | None) -> dict[str, Any]:
    raw = (category or "").strip()
    key = _ALIASES.get(raw.lower(), raw if raw in _ENTRIES else None)
    entry = deepcopy(_ENTRIES.get(key, _GENERIC)) if key else deepcopy(_GENERIC)
    entry["category"] = key or raw or "Unknown"
    entry["matched_local_entry"] = bool(key and key in _ENTRIES)
    entry["disclaimer"] = DISCLAIMER
    # Normalised view of the raw ATT&CK mapping for tables, PDFs and the UI.
    entry["mitre_techniques"] = [
        {
            "id": m.get("technique_id"),
            "name": m.get("technique"),
            "tactic": m.get("tactic"),
            "tactic_id": m.get("tactic_id"),
            "justification": m.get("justification"),
            "url": (ATTACK_REF + f"{m.get('technique_id')}/") if m.get("technique_id") else None,
        }
        for m in (entry.get("mitre") or [])
    ]
    return entry


def investigation_steps_for(category: str | None, triggered_rules: list[dict[str, Any]] | None = None) -> list[str]:
    """Deterministic, evidence-aware recommended investigation steps."""
    steps: list[str] = []
    rules = triggered_rules or []
    for step in get_knowledge(category).get("investigation_steps", []):
        if step not in steps:
            steps.append(step)
    keys = {r.get("rule_key") for r in rules}
    extra = {
        "port_diversity": "Review firewall logs for which destination ports responded from the scanning source.",
        "connection_rate": "Check whether the connection rate matches an approved scanner, load test or backup job.",
        "syn_ack_imbalance": "Inspect perimeter device logs for SYN flood patterns and confirm service responsiveness.",
        "incomplete_connections": "Verify whether connections from the source are being dropped by a firewall or failing to complete.",
        "outbound_volume": "Compare the outbound transfer volume with the host owner's expected activity and data-loss prevention logs.",
        "periodic_behavior": "Compare connection intervals with expected update checks or heartbeat services; review DNS/proxy logs.",
        "destination_diversity": "Identify whether the source is an authorized discovery tool or a compromised host performing reconnaissance.",
        "abnormal_volume": "Check link utilisation and service health dashboards around the event time.",
    }
    for key, text in extra.items():
        if key in keys and text not in steps:
            steps.append(text)
    steps.append("Do not block hosts or change firewall rules automatically - apply response actions only through authorized procedures.")
    return steps
