# SPDX-License-Identifier: Apache-2.0
"""Deterministic synthetic SFT traces for MCP tool use and strict citation.

Every tool result is a real output of the pinned MCP servers, called in-process through mcp_tools.call_tool, so the
traces match what the model sees at runtime. Answers are written from those results only, give verdicts without fix
suggestions, and never call code compliant. PCI DSS lookup results are stripped of text before they enter the
dataset: the licensed PCI DSS wording never reaches the training data.

Splits: train and val share one pool of question templates, topics and code fragments; test uses a held-out pool
(every fourth item), so test scores measure generalization rather than template recall.

    python -m grounded_compliance.dataset_builder --seed 42 --samples 4000 --out data/processed

PCI DSS lookups need the dataset built from your licensed copy of the standard (set PCI_DSS_DATA_PATH). Without it
the builder skips them and says so; everything else works without a license.
"""

import argparse
import asyncio
import json
import os
import random
import re
import sys
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from .citation_guard import CANONICAL, check, extract_ids
from .mcp_tools import TOOLS, call_tool
from .orchestrator import call_id, user_message

MISSING_PCI_PATH = "/data/pci-dss/pci_dss_v4_0_1.json"  # the Docker mount point, so the recorded error is realistic


def pool(items: list, split: str) -> list:
    """Every fourth item is held out for the test split."""
    return [x for i, x in enumerate(items) if (i % 4 == 3) == (split == "test")]


# --- Question templates ---------------------------------------------------------------------------------------------
ASVS_Q = ["Which ASVS 5.0.0 requirements cover {t}?", "What does OWASP ASVS say about {t}?",
          "List the ASVS requirements for {t}.", "I'm reviewing {t}. Which ASVS controls apply?",
          "Find ASVS 5.0.0 requirements about {t}.", "What are the OWASP ASVS rules for {t}?",
          "Our security review covers {t}. What does ASVS 5.0.0 require?", "Show me ASVS requirements related to {t}."]
ASVS_GET_Q = ["What does ASVS {t} require?", "Explain ASVS 5.0.0 requirement {t}.",
              "Show me the text of {t} from OWASP ASVS.", "What is {t} in ASVS 5.0.0?", "Quote ASVS requirement {t}.",
              "What level is ASVS {t}, and what does it say?", "Give me the details of ASVS {t}.",
              "I need the wording of ASVS 5.0.0 {t}."]
PCI_Q = ["Which PCI DSS v4.0.1 requirements cover {t}?", "What does PCI DSS say about {t}?",
         "List the PCI DSS requirements for {t}.", "Our QSA asked about {t}. Which PCI DSS requirements apply?",
         "Find PCI DSS 4.0.1 requirements on {t}.", "What are the PCI DSS rules for {t}?",
         "Which PCI DSS controls deal with {t}?", "PCI DSS requirements related to {t}, please."]
PCI_ID_Q = ["What is PCI DSS requirement {t} about?", "Look up PCI DSS v4.0.1 requirement {t}.",
            "Which PCI DSS requirement is {t}?", "Tell me about PCI DSS {t}.", "Find PCI DSS 4.0.1 requirement {t}.",
            "What does PCI DSS {t} cover?", "Show PCI DSS requirement {t}.", "I need PCI DSS {t}."]
CODE_Q = {
    "asvs_scan": ["Does this {l} code meet OWASP ASVS 5.0.0?", "Check this {l} function against ASVS.",
                  "Review this code for ASVS 5.0.0 violations.", "Which ASVS requirements does this code break?",
                  "Is this {l} handler secure according to ASVS?", "Scan this snippet for application security issues.",
                  "Audit this {l} code against OWASP ASVS and list the findings.",
                  "Give me an ASVS verdict on this code."],
    "pci_scan": ["Does this payment code meet PCI DSS v4.0.1?", "Check this {l} code for PCI DSS issues.",
                 "Is this code PCI compliant?", "Scan this snippet for PCI DSS problems.",
                 "Which PCI DSS requirements does this {l} code violate?",
                 "Review this card-processing function for PCI DSS.", "Audit this code against PCI DSS 4.0.1.",
                 "Does this handler break any PCI DSS rules?"],
    "cross_scan": ["Audit this {l} code against both ASVS 5.0.0 and PCI DSS v4.0.1.",
                   "Check this payment handler for ASVS and PCI DSS violations, with CWE IDs.",
                   "Give me one findings table for this code: ASVS, PCI DSS and CWE.",
                   "Is this {l} code compliant with OWASP ASVS and PCI DSS?",
                   "Run a combined ASVS and PCI DSS review of this function.",
                   "Which ASVS and PCI DSS requirements does this code fail?",
                   "Map the security issues in this code to ASVS, PCI DSS and CWE.",
                   "Does this checkout code pass ASVS and PCI DSS checks?"],
}
DETAIL_ASK = " Include the severity and a short description of each issue."
HEADERS_Q = ["Check these response headers against ASVS 5.0.0.",
             "Are these HTTP security headers OK according to ASVS?",
             "Audit the security headers in this config.", "Do these headers meet OWASP ASVS?",
             "Review these response headers for missing security controls.",
             "Which ASVS requirements do these headers fail?", "Is this header set secure per ASVS 5.0.0?",
             "Give me an ASVS verdict on these HTTP headers."]
INFRA_Q = ["Audit this {c} for PCI DSS.", "Does this {c} meet PCI DSS v4.0.1?",
           "Check this {c} for PCI DSS misconfigurations.", "Is this {c} PCI compliant?",
           "Review this {c} against PCI DSS.",
           "Which PCI DSS requirements does this {c} break?", "Scan this {c} for compliance problems.",
           "PCI DSS verdict on this {c}, please."]
PAGE_Q = ["Check this checkout page for PCI DSS 6.4.3 issues.",
          "Does this payment page meet PCI DSS script requirements?",
          "Audit the scripts on this payment page.", "Is this checkout HTML PCI compliant?",
          "Review this payment page for SRI and CSP problems.",
          "Which PCI DSS requirements does this payment page fail?",
          "Scan this checkout page for PCI DSS problems.", "PCI DSS verdict on this payment form page."]
PRIV_Q = ["What is the {p} in {n}?", "Tell me the {p} under {n} law.", "{n}: what is the {p}?",
          "We operate in {n}. What is the {p}?", "What does {n} require for the {p}?", "Look up the {p} for {n}.",
          "I need the {p} that applies in {n}.", "For users in {n}, what is the {p}?"]
TRANSFER_Q = ["Can we transfer customer data from {a} to {b}?", "Is a data transfer from {a} to {b} allowed?",
              "We want to move personal data from {a} to {b}. What are the rules?",
              "Cross-border transfer from {a} to {b}: is it allowed?",
              "Our servers are in {b}. Can we send data about {a} users there?",
              "What's the transfer status for personal data going from {a} to {b}?",
              "Is it legal to replicate our {a} customer database to {b}?",
              "Check the cross-border rules for sending data from {a} to {b}."]
CONSENT_Q = ["Do we need opt-in consent for {k} tracking in {n}?", "What are the consent rules for {k} cookies in {n}?",
             "Can we run {k} tracking in {n} without consent?", "What must a cookie banner for {k} show in {n}?",
             "What does {n} require before {k} tracking?", "Is an opt-out enough for {k} tracking in {n}?",
             "Consent requirements for {k} in {n}, please.",
             "We want to add {k} tracking for users in {n}. What consent do we need?"]
JURIS_Q = ["What privacy rules apply in {n}?", "Summarize the data protection requirements for {n}.",
           "We're launching in {n}. What privacy law obligations do we have?",
           "Give me the privacy compliance overview for {n}.", "What does the privacy law of {n} require?",
           "List the key privacy obligations in {n}.", "Privacy requirements for operating in {n}?",
           "What do we need to comply with for personal data in {n}?"]

# --- Topics -----------------------------------------------------------------------------------------------------------
PCI_TOPICS = ["multi-factor authentication for remote access", "password length and complexity",
              "encryption of stored card numbers", "cryptographic key management", "daily review of audit logs",
              "quarterly external vulnerability scans", "annual penetration testing",
              "network security controls around the cardholder data environment", "anti-malware on system components",
              "physical access to the data center", "security awareness training", "the incident response plan",
              "third-party service provider management", "scripts on payment pages",
              "change management for system components", "secure coding training for developers",
              "vendor default passwords", "removing inactive user accounts", "idle session timeout",
              "strong cryptography for card data in transit", "card data retention and disposal",
              "masking the card number when it is displayed",
              "storing sensitive authentication data after authorization",
              "rogue wireless access point detection", "file integrity monitoring", "time synchronization",
              "audit log retention", "targeted risk analysis", "the inventory of system components",
              "protecting public-facing web applications", "access control based on job function", "unique user IDs",
              "service account management", "hashing card numbers", "disk encryption", "security policy review",
              "detecting changes to payment pages", "segmentation testing", "phishing protection",
              "inventory of bespoke and custom software", "protecting stored account data with keyed hashes",
              "restricting access to the cardholder data environment", "logging access to cardholder data",
              "reviewing user access privileges", "securing remote work access", "encrypting wireless networks",
              "protecting point-of-interaction devices from tampering", "managing system security patches",
              "testing intrusion detection systems", "documenting roles and responsibilities",
              "approving changes to network security controls", "protecting audit logs from modification",
              "detecting failures of critical security controls", "evaluating new threats and vulnerabilities",
              "monitoring service provider PCI DSS status", "account lockout after failed logins",
              "password history and reuse", "first-time and reset passwords", "secure configuration standards",
              "disabling unnecessary services", "isolating security functions", "bespoke software code review",
              "web application firewalls", "data flow diagrams", "cardholder data discovery",
              "media destruction", "visitor logs", "background checks for personnel", "acceptable use of technologies",
              "business continuity for the incident response plan"]
OUT_OF_SCOPE = ["sourdough fermentation", "baroque harpsichord tuning", "kelp forest photosynthesis",
                "volcanic ash and aviation", "wedding catering menus", "tomato blight", "ballet choreography",
                "lunar eclipse photography", "bonsai pruning", "tax deductions for freelancers", "yoga breathing",
                "dinosaur fossils", "surfboard wax", "orchid repotting", "cheese aging caves", "pottery glazes",
                "falconry", "beekeeping in winter", "origami cranes", "sailing knots", "watercolor brushes",
                "wine decanting", "snowboard bindings", "goldfish feeding", "jazz chord voicings", "tea ceremonies",
                "mushroom foraging", "piano pedal technique", "sushi rice", "kite festivals", "birdwatching optics",
                "fly fishing flies"]
PRIVACY_RULES = [("breach notification deadline", "breach notification"),
                 ("deadline to answer a data subject access request", "DSAR deadline"),
                 ("age of digital consent for children", "children consent age"),
                 ("consent model for tracking", "consent model"),
                 ("consent rule for sensitive personal data", "sensitive data consent"),
                 ("rule on honoring Global Privacy Control signals", "GPC")]
UNMAPPED = {"NG": "Nigeria", "MX": "Mexico", "AR": "Argentina", "KE": "Kenya", "TR": "Turkey", "EG": "Egypt",
            "ID": "Indonesia", "VN": "Vietnam", "CL": "Chile", "CO": "Colombia", "NZ": "New Zealand", "IL": "Israel",
            "NO": "Norway", "PH": "Philippines", "TH": "Thailand", "MY": "Malaysia", "PK": "Pakistan", "QA": "Qatar"}
TRACKING = {"essential": "essential", "analytics": "analytics", "advertising": "advertising",
            "ai_training": "AI training"}

# --- Code fragments: real scanner output decides the findings, so a fragment needs no label -------------------------
LANGS = {
    "python": ("Python", "def {f}(request):\n{b}", "    ", [
        'cur.execute("SELECT * FROM users WHERE id = " + user_id)',
        'cursor.execute(f"UPDATE orders SET status = \'{status}\' WHERE id = {order_id}")',
        "digest = hashlib.md5(password.encode()).hexdigest()",
        "signature = hashlib.sha1(payload).hexdigest()",
        "resp = requests.post(GATEWAY_URL, json=payload, verify=False)",
        'os.system("convert " + filename + " out.png")',
        'subprocess.run(f"tar -xf {archive}", shell=True)',
        'session_data = pickle.loads(request.cookies["session"])',
        'total = eval(request.args["expression"])',
        'app.run(host="0.0.0.0", debug=True)',
        "SESSION_COOKIE_SECURE = False",
        "otp = random.randint(100000, 999999)",
        'claims = jwt.decode(token, options={"verify_signature": False})',
        'card_number = "4111111111111111"',
        'logger.info("Charging card %s", "5555555555554444")',
        'return render_template_string(request.args.get("template"))',
        'data = open(os.path.join(UPLOAD_DIR, request.args["name"])).read()',
        'response.headers["Access-Control-Allow-Origin"] = "*"',
        'DB_PASSWORD = "Winter2024!"',
        "cipher = DES.new(key, DES.MODE_ECB)",
    ], [
        'cur.execute("SELECT * FROM users WHERE id = %s", (user_id,))',
        "user = User.query.filter_by(id=user_id).first_or_404()",
        "digest = hashlib.sha256(payload).hexdigest()",
        "resp = requests.post(GATEWAY_URL, json=payload, timeout=10)",
        "token = secrets.token_urlsafe(32)",
        'subprocess.run(["tar", "-xf", archive], check=True)',
        'logger.info("Payment accepted for order %s", order_id)',
        'amount = Decimal(request.json["amount"])',
        "if not current_user.is_authenticated:\n    abort(401)",
        'return jsonify({"status": "ok", "order": order_id})',
        "last_four = card_token[-4:]",
        "SESSION_COOKIE_SECURE = True",
    ]),
    "javascript": ("JavaScript", "async function {f}(req, res) {{\n{b}\n}}", "  ", [
        'const rows = await db.query("SELECT * FROM users WHERE email = \'" + req.body.email + "\'");',
        "const hash = crypto.createHash('md5').update(password).digest('hex');",
        'document.getElementById("greeting").innerHTML = req.query.name;',
        "const result = eval(req.body.formula);",
        'exec("convert " + req.query.file + " out.png");',
        'res.setHeader("Access-Control-Allow-Origin", "*");',
        "const decoded = jwt.verify(token, key, { algorithms: ['none'] });",
        "const agent = new https.Agent({ rejectUnauthorized: false });",
        'const cardNumber = "4111111111111111";',
        'console.log("charging card", "378282246310005");',
        "const apiSecret = 'demo-secret-value-0001';",
        'app.use(session({ secret: "keyboard cat", cookie: { secure: false } }));',
    ], [
        'const rows = await db.query("SELECT * FROM users WHERE email = $1", [req.body.email]);',
        "const hash = crypto.createHash('sha256').update(payload).digest('hex');",
        "el.textContent = name;",
        "res.json({ ok: true });",
        "const token = crypto.randomBytes(32).toString('hex');",
        "if (!req.user) return res.status(401).end();",
        "const amount = Number.parseInt(req.body.amount, 10);",
        'logger.info({ orderId }, "payment accepted");',
    ]),
    "java": ("Java", "public void {f}(HttpServletRequest request) throws Exception {{\n{b}\n}}", "    ", [
        'ResultSet rs = stmt.executeQuery("SELECT * FROM accounts WHERE id = " + accountId);',
        'MessageDigest md = MessageDigest.getInstance("MD5");',
        'Runtime.getRuntime().exec("ping " + host);',
        "Object obj = new ObjectInputStream(request.getInputStream()).readObject();",
        'Cipher cipher = Cipher.getInstance("DES/ECB/PKCS5Padding");',
        'String pan = "4111111111111111";',
        "int otp = new Random().nextInt(999999);",
        'private static final String DB_PASSWORD = "Summer2024!";',
    ], [
        'PreparedStatement ps = conn.prepareStatement("SELECT * FROM accounts WHERE id = ?");',
        "ps.setLong(1, accountId);",
        'MessageDigest md = MessageDigest.getInstance("SHA-256");',
        'Cipher cipher = Cipher.getInstance("AES/GCM/NoPadding");',
        "SecureRandom rnd = new SecureRandom();",
        'log.info("refund issued for order {}", orderId);',
    ]),
    "go": ("Go", "func {f}(w http.ResponseWriter, r *http.Request) {{\n{b}\n}}", "\t", [
        'rows, err := db.Query("SELECT * FROM orders WHERE id = " + id)',
        "sum := md5.Sum([]byte(password))",
        "tr := &http.Transport{TLSClientConfig: &tls.Config{InsecureSkipVerify: true}}",
        'out, err := exec.Command("sh", "-c", r.URL.Query().Get("cmd")).Output()',
        'card := "5555555555554444"',
    ], [
        'rows, err := db.Query("SELECT * FROM orders WHERE id = $1", id)',
        "sum := sha256.Sum256(data)",
        "token := make([]byte, 32)",
        "json.NewEncoder(w).Encode(resp)",
        'if err != nil { http.Error(w, "bad request", 400); return }',
    ]),
    "php": ("PHP", "<?php\nfunction {f}() {{\n{b}\n}}", "    ", [
        '$result = mysqli_query($conn, "SELECT * FROM users WHERE id = " . $_GET["id"]);',
        "$hash = md5($password);",
        'system("ping -c 1 " . $_GET["host"]);',
        '$data = unserialize($_POST["payload"]);',
        'eval($_GET["code"]);',
        '$card = "4111111111111111";',
    ], [
        '$stmt = $pdo->prepare("SELECT * FROM users WHERE id = ?");',
        "$stmt->execute([$id]);",
        "$hash = password_hash($password, PASSWORD_DEFAULT);",
        'echo htmlspecialchars($name, ENT_QUOTES, "UTF-8");',
        "$token = bin2hex(random_bytes(32));",
    ]),
}
FUNCS = ["process_payment", "get_user", "export_report", "login", "refund_order", "update_profile", "upload_avatar",
         "search_orders", "charge_card", "reset_password", "create_invoice", "delete_account"]

HEADERS_GOOD = ["Strict-Transport-Security: max-age=31536000; includeSubDomains",
                "Content-Security-Policy: default-src 'self'; frame-ancestors 'none'",
                "X-Content-Type-Options: nosniff",
                "X-Frame-Options: DENY", "Referrer-Policy: strict-origin-when-cross-origin", "Cache-Control: no-store",
                "Permissions-Policy: geolocation=()",
                "Set-Cookie: sid=0b5e2c9a; Path=/; Secure; HttpOnly; SameSite=Strict"]
HEADERS_BAD = ["Server: nginx/1.18.0", "X-Powered-By: Express", "Access-Control-Allow-Origin: *",
               "Set-Cookie: session=7f3a9c; Path=/", "Strict-Transport-Security: max-age=300",
               "Content-Security-Policy: default-src *; script-src 'unsafe-inline'"]
INFRA = {
    "dockerfile": ("Dockerfile", "dockerfile", ["FROM python:3.12-slim", "FROM node:22-alpine", "FROM nginx:latest"], [
        "WORKDIR /app", "COPY . /app", "RUN pip install --no-cache-dir -r requirements.txt",
        "RUN apt-get update && apt-get install -y curl", "ENV API_TOKEN=demo-token-not-real", "EXPOSE 8080",
        ("EXPOSE 5432", "EXPOSE 22"), ("USER root", "USER app"),
        "HEALTHCHECK CMD curl -f http://localhost:8080/health || exit 1", 'CMD ["python", "app.py"]']),
    "docker-compose": ("docker-compose file", "yaml", ["services:\n  api:\n    image: payments-api:1.4",
                                                       "services:\n  db:\n    image: postgres:16"], [
        "    privileged: true", "    network_mode: host",
        ('    ports:\n      - "5432:5432"', '    ports:\n      - "8080:8080"'),
        '    user: "1000:1000"', "    read_only: true",
        "    environment:\n      - POSTGRES_PASSWORD=Winter2024!", "    restart: unless-stopped"]),
    "kubernetes": ("Kubernetes manifest", "yaml", [
        "apiVersion: v1\nkind: Pod\nmetadata:\n  name: payments\nspec:\n  containers:\n    - name: api\n"
        "      image: payments-api:1.4\n      securityContext:"], [
        "        privileged: true", ("        runAsUser: 0", "        runAsNonRoot: true"),
        ("        allowPrivilegeEscalation: false", "        allowPrivilegeEscalation: true"),
        "        readOnlyRootFilesystem: true"]),
    "nginx": ("nginx config", "nginx", ["server {"], [
        ("    listen 80;", "    listen 443 ssl;"),
        ("    ssl_protocols TLSv1 TLSv1.1 TLSv1.2;", "    ssl_protocols TLSv1.2 TLSv1.3;"),
        '    add_header Strict-Transport-Security "max-age=31536000" always;',
        "    server_tokens on;", "    autoindex on;", "    location / { proxy_pass http://app:8080; }"]),
    "terraform": ("Terraform file", "hcl", [
        'resource "aws_s3_bucket" "receipts" {\n  bucket = "receipts-archive"\n}'], [
        'resource "aws_s3_bucket_acl" "receipts" {\n  bucket = aws_s3_bucket.receipts.id\n  acl    = "public-read"\n}',
        'resource "aws_security_group_rule" "ssh" {\n  type        = "ingress"\n  from_port   = 22\n'
        '  to_port     = 22\n'
        '  protocol    = "tcp"\n  cidr_blocks = ["0.0.0.0/0"]\n}',
        ('resource "aws_db_instance" "main" {\n  engine              = "postgres"\n  storage_encrypted   = false\n'
         '  publicly_accessible = true\n}',
         'resource "aws_db_instance" "main" {\n  engine            = "postgres"\n  storage_encrypted = true\n}'),
        'resource "aws_cloudtrail" "audit" {\n  name           = "audit"\n  enable_logging = false\n}']),
}
SCRIPTS = ['<script src="https://cdn.example.com/checkout.js" '
           'integrity="sha384-oqVuAfXRKap7fdgcCY5uykM6+R9GqQ8K/uxy9rx7'
           'HNQlGYl1kPzQho1wx4JwY8wC" crossorigin="anonymous"></script>',
           '<script src="https://cdn.example.com/analytics.js"></script>',
           '<script src="http://widgets.example.net/pay.js"></script>',
           '<script>initCheckout({ amount: 4999 });</script>',
           '<script src="/static/js/form.js"></script>']
CSP_META = ['<meta http-equiv="Content-Security-Policy" content="script-src \'self\' https://cdn.example.com">',
            '<meta http-equiv="Content-Security-Policy" content="script-src * \'unsafe-inline\'">']

SCAN_TOOL = {"asvs_scan": ["scan_code_for_security_issues"], "pci_scan": ["scan_code_snippet_for_pci"],
             "cross_scan": ["scan_code_for_security_issues", "scan_code_snippet_for_pci"]}
CATEGORY = {"asvs_search": "lookup", "asvs_get": "lookup", "pci_search": "lookup", "asvs_scan": "code_audit",
            "pci_scan": "code_audit", "cross_scan": "cross_standard", "headers": "code_audit", "infra": "code_audit",
            "payment_page": "code_audit", "privacy_rule": "privacy", "privacy_transfer": "privacy",
            "privacy_consent": "privacy", "privacy_jurisdiction": "privacy", "abstain_search": "abstention",
            "abstain_bad_id": "abstention", "abstain_pci_missing": "abstention"}
WEIGHTS = {"asvs_search": 10, "asvs_get": 6, "pci_search": 6, "asvs_scan": 9, "pci_scan": 7, "cross_scan": 13,
           "headers": 5, "infra": 6, "payment_page": 3, "privacy_rule": 8, "privacy_transfer": 5, "privacy_consent": 4,
           "privacy_jurisdiction": 2, "abstain_search": 8, "abstain_bad_id": 5, "abstain_pci_missing": 4}


class Builder:
    def __init__(self, seed: int, pci_lookups: bool):
        from asvs_mcp.asvs import get_asvs
        from privacy_mcp.registry import get_registry

        self.rng = random.Random(seed)
        asvs = get_asvs()
        self.asvs_ids = [r["id"].split(":")[1] for r in asvs.records]
        self.asvs_sections = sorted({r["section_id"].split(":")[1] for r in asvs.records}, key=_id_key)
        self.asvs_topics = sorted({r["section"].lower() for r in asvs.records}) + sorted(asvs.by_cwe)
        self.places = {code: r["name"] for code, r in sorted(get_registry().records.items())}
        assert not set(UNMAPPED) & set(self.places), "an UNMAPPED code is now in the privacy registry"
        self.weights = {k: w for k, w in WEIGHTS.items() if pci_lookups or k != "pci_search"}
        self.pci_ids = []
        if pci_lookups:
            from pci_dss_mcp.data_loader import get_dataset
            self.pci_ids = sorted((r["id"] for r in get_dataset().records), key=_id_key)

    def pick(self, items: list, split: str):
        return self.rng.choice(pool(items, split) or items)  # a list too short to split (the mock PCI data) is shared

    def code(self, split: str, vulnerable: int) -> tuple[str, str, str]:
        lang = self.rng.choice(sorted(LANGS))
        name, wrapper, indent, vuln, safe = LANGS[lang]
        vuln, safe = pool(vuln, split), pool(safe, split)
        lines = (self.rng.sample(vuln, min(vulnerable, len(vuln)))
                 + self.rng.sample(safe, min(self.rng.randint(1, 2), len(safe))))
        self.rng.shuffle(lines)
        body = "\n".join(indent + line.replace("\n", "\n" + indent) for line in lines)
        func = self.pick(FUNCS, split)
        if lang != "python":
            func = re.sub(r"_(\w)", lambda m: m.group(1).upper(), func)
        return wrapper.format(f=func[0].upper() + func[1:] if lang == "go" else func, b=body), lang, name

    def plan(self, scenario: str, split: str) -> dict:
        r, q = self.rng, None
        p = {"scenario": scenario, "content": None, "language": None}
        if scenario in ("asvs_search", "abstain_search"):
            topic = self.pick(OUT_OF_SCOPE if scenario == "abstain_search" else self.asvs_topics, split)
            pci = scenario == "abstain_search" and self.weights.get("pci_search") and r.random() < 0.4
            q = self.pick(PCI_Q if pci else ASVS_Q, split).format(t=topic)
            args = {"query": topic}
            if not pci and r.random() < 0.2:
                args["level"] = r.choice([1, 2])
                q += f" Only up to level {args['level']}."
            if r.random() < 0.15:
                args["limit"] = r.choice([5, 10])
                q += f" Show the top {args['limit']}."
            p["calls"] = [("search_pci_controls" if pci else "search_asvs_requirements", args)]
            p["require_empty"] = scenario == "abstain_search"
        elif scenario in ("asvs_get", "abstain_bad_id"):
            if scenario == "asvs_get":
                rid = self.pick(self.asvs_sections if r.random() < 0.15 else self.asvs_ids, split)
            else:
                rid = r.choice([f"V{r.randint(18, 40)}.{r.randint(1, 9)}.{r.randint(1, 9)}",
                                f"V{r.randint(1, 17)}.{r.randint(1, 9)}.{r.randint(40, 99)}"])
            q = self.pick(ASVS_GET_Q, split).format(t=rid)
            p["calls"] = [("get_asvs_requirement", {"requirement_id": rid})]
        elif scenario in ("pci_search", "abstain_pci_missing"):
            if self.pci_ids and r.random() < 0.35:
                topic = self.pick(self.pci_ids, split)
                q = self.pick(PCI_ID_Q, split).format(t=topic)
            else:
                topic = self.pick(PCI_TOPICS, split)
                q = self.pick(PCI_Q, split).format(t=topic)
            args = {"query": topic}
            if r.random() < 0.15:
                args["limit"] = r.choice([5, 10])
                q += f" Show the top {args['limit']}."
            p["calls"] = [("search_pci_controls", args)]
            p["pci_missing"] = scenario == "abstain_pci_missing"
        elif scenario in SCAN_TOOL:
            p["content"], p["language"], lang_name = self.code(split, r.choice([0, 1, 1, 2, 2, 3]))
            q = self.pick(CODE_Q[scenario], split).format(l=lang_name)
            args = {"language": p["language"]}
            if r.random() < 0.3:
                args["detail"] = True
                q += DETAIL_ASK
            p["calls"] = [(tool, args) for tool in SCAN_TOOL[scenario]]
        elif scenario == "headers":
            lines = r.sample(HEADERS_GOOD, r.randint(1, 5)) + r.sample(HEADERS_BAD, r.randint(0, 3))
            r.shuffle(lines)
            if r.random() < 0.5:
                p["content"], p["language"] = "HTTP/1.1 200 OK\nContent-Type: text/html\n" + "\n".join(lines), "http"
            else:
                rows = ["server_tokens on;" if x.startswith("Server:") else 'add_header {} "{}" always;'.format(
                    *x.split(": ", 1)) for x in lines]
                p["content"], p["language"] = "server {\n" + "\n".join("    " + x for x in rows) + "\n}", "nginx"
            q, args = self.pick(HEADERS_Q, split), {}
            if r.random() < 0.3:
                args["detail"], q = True, q + DETAIL_ASK
            p["calls"] = [("audit_http_security_headers", args)]
        elif scenario == "infra":
            kind = r.choice(sorted(INFRA))
            label, fence, heads, options = INFRA[kind]
            picked = sorted(r.sample(range(len(options)), r.randint(2, min(5, len(options)))))
            body = [r.choice(heads)] + [r.choice(o) if isinstance(o, tuple) else o
                                        for o in (options[i] for i in picked)]
            p["content"] = "\n".join(body) + ("\n}" if kind == "nginx" else "")
            p["language"], q = fence, self.pick(INFRA_Q, split).format(c=label)
            args = {"config_type": kind}
            if r.random() < 0.3:
                args["detail"], q = True, q + DETAIL_ASK
            p["calls"] = [("audit_infrastructure_config", args)]
        elif scenario == "payment_page":
            head = ([r.choice(CSP_META)] if r.random() < 0.5 else []) + r.sample(SCRIPTS, r.randint(1, 3))
            p["content"] = ("<!doctype html>\n<html>\n<head>\n" + "\n".join(head) + "\n</head>\n<body>\n"
                            '<form id="payment-form" action="/pay" method="post"></form>\n</body>\n</html>')
            p["language"], q, args = "html", self.pick(PAGE_Q, split), {}
            if r.random() < 0.3:
                args["detail"], q = True, q + DETAIL_ASK
            p["calls"] = [("audit_payment_page_html", args)]
        elif scenario == "privacy_rule":
            phrase, words = r.choice(PRIVACY_RULES)
            code, name = self.place(split)
            q = self.pick(PRIV_Q, split).format(p=phrase, n=name)
            p["calls"] = [("search_privacy_rules", {"query": f"{words} {name}"})]
        elif scenario == "privacy_transfer":
            (a, an), (b, bn) = self.place(split), self.place(split)
            if a == b:
                return None
            q, args = self.pick(TRANSFER_Q, split).format(a=an, b=bn), {"origin_code": a, "destination_code": b}
            if r.random() < 0.25:
                args["data_category"] = r.choice(["sensitive", "children"])
                sensitive = args["data_category"] == "sensitive"
                q += " It includes health records." if sensitive else " The data is about children."
            p["calls"] = [("evaluate_cross_border_transfer", args)]
        elif scenario == "privacy_consent":
            code, name = self.place(split)
            kind = r.choice(sorted(TRACKING))
            q = self.pick(CONSENT_Q, split).format(k=TRACKING[kind], n=name)
            p["calls"] = [("get_consent_requirements", {"jurisdiction_code": code, "tracking_type": kind})]
        elif scenario == "privacy_jurisdiction":
            code, name = self.place(split)
            q = self.pick(JURIS_Q, split).format(n=name)
            p["calls"] = [("get_jurisdiction_compliance", {"jurisdiction_code": code})]
        p["question"] = q
        return p

    def place(self, split: str) -> tuple[str, str]:
        """A mapped jurisdiction, or now and then an unmapped one that falls back to the EU baseline."""
        names = UNMAPPED if self.rng.random() < 0.1 else self.places
        return self.pick(sorted(names.items()), split)

    async def record(self, p: dict, pci_missing_error: str) -> dict | None:
        calls = []
        for i, (name, args) in enumerate(p["calls"]):
            if p.get("pci_missing"):
                text, status = pci_missing_error, "error"
            else:
                text, status = await call_tool(name, args, p["content"])
            if status == "invalid":
                raise RuntimeError(f"builder made an invalid call {name}({args}): {text}")
            if status == "ok" and TOOLS[name]["server"] == "pci" and not TOOLS[name].get("inject"):
                text = strip_pci_text(text)
            calls.append({"id": call_id(i), "name": name, "args": args, "text": text, "status": status})
        if p.get("require_empty") and any(extract_ids(c["text"]) for c in calls if c["status"] == "ok"):
            return None
        answer = render(calls)
        grounded = check(answer, [c["text"] for c in calls if c["status"] == "ok"])
        if not grounded["passed"]:
            raise RuntimeError(f"renderer cited ungrounded IDs {grounded['ungrounded']}")
        messages = [{"role": "user", "content": user_message(p["question"], p["content"], p["language"])},
                    {"role": "assistant", "tool_calls": [{"id": c["id"], "type": "function", "function": {
                        "name": c["name"], "arguments": c["args"]}} for c in calls]}]
        messages += [{"role": "tool", "tool_call_id": c["id"], "content": c["text"]} for c in calls]
        messages.append({"role": "assistant", "content": answer})
        return {"scenario": p["scenario"], "category": CATEGORY[p["scenario"]], "messages": messages,
                "question": p["question"], "content": p["content"], "language": p["language"],
                "expected_tools": [c["name"] for c in calls]}

    async def split(self, split: str, n: int, seen: set, pci_missing_error: str) -> list[dict]:
        names, weights = list(self.weights), list(self.weights.values())
        out = []
        while len(out) < n:
            scenario = self.rng.choices(names, weights)[0]
            for _ in range(200):  # retry the same scenario, so duplicates don't skew the mix toward roomier ones
                p = self.plan(scenario, split)
                # The same question with and without a PCI DSS dataset is a useful pair: one cites, one abstains.
                key = p and (p["question"], p["content"], bool(p.get("pci_missing")))
                if key and key not in seen and (rec := await self.record(p, pci_missing_error)):
                    seen.add(key)
                    out.append({"id": f"{split}-{len(out):05d}", "split": split, **rec})
                    break
            else:
                raise RuntimeError(f"ran out of unique {scenario} samples for {split}: add templates or topics")
        return out


def _id_key(rid: str) -> tuple:
    return tuple(int(x) if x.isdigit() else x for x in rid.lstrip("V").split("."))


def strip_pci_text(text: str) -> str:
    """Drop every string of more than three words that is not a canonical ID: requirement titles and text from the
    licensed PCI DSS dataset. IDs, scores, counts and short enums stay."""
    def keep(v) -> bool:
        return not (isinstance(v, str) and len(v.split()) > 3 and not CANONICAL.match(v))

    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items() if keep(v)}
        if isinstance(x, list):
            return [clean(v) for v in x if keep(v)]
        return x
    return json.dumps(clean(json.loads(text)), ensure_ascii=False, separators=(",", ":"))


async def missing_pci_dataset_error() -> str:
    """The real error the PCI DSS server gives when its dataset is not installed."""
    from pci_dss_mcp import data_loader
    saved = os.environ.get("PCI_DSS_DATA_PATH")
    os.environ["PCI_DSS_DATA_PATH"] = MISSING_PCI_PATH
    data_loader.get_dataset.cache_clear()
    try:
        text, status = await call_tool("search_pci_controls", {"query": "multi-factor authentication"})
    finally:
        if saved is None:
            del os.environ["PCI_DSS_DATA_PATH"]
        else:
            os.environ["PCI_DSS_DATA_PATH"] = saved
        data_loader.get_dataset.cache_clear()
    assert status == "error" and "dataset" in text.lower(), text
    return text


def pci_dataset_kind() -> str:
    from pci_dss_mcp import data_loader
    try:
        records = json.loads(data_loader.resolve_path().read_text(encoding="utf-8"))
    except data_loader.DatasetError:
        return "none"
    return "mock" if all(str(r.get("requirement_title", "")).startswith("MOCK") for r in records) else "licensed"


# --- Answers ---------------------------------------------------------------------------------------------------------
THING = {"scan_code_for_security_issues": "code", "scan_code_snippet_for_pci": "code",
         "audit_http_security_headers": "headers", "audit_infrastructure_config": "config",
         "audit_payment_page_html": "page"}


def yes(v) -> str:
    return "yes" if v is True else "no" if v is False else str(v)


def deadline(v) -> str:
    if not (isinstance(v, dict) and "value" in v):
        return yes(v)
    # The law's own unit, singular for 1.
    unit = v["unit"][:-1] if v["value"] == 1 and v["unit"].endswith("s") else v["unit"]
    return f"{v['value']} {unit}"


def render(calls: list[dict]) -> str:
    parts, scans, privacy_sources = [], [], []
    for c in calls:
        if c["status"] != "ok":
            parts.append(render_error(c))
        elif c["name"] in THING:
            if not scans:
                parts.append(None)  # the scan table goes where the first scan was called
            scans.append(c)
        else:
            d = json.loads(c["text"])
            parts.append(RENDER[c["name"]](d, c["args"]))
            if TOOLS[c["name"]]["server"] == "privacy":
                privacy_sources.append((d.get("jurisdiction") or {}).get("source_url"))
    if scans:
        parts[parts.index(None)] = render_scans(scans)
    if privacy_sources:
        src = next((s for s in privacy_sources if s), None)
        parts.append("This is guidance from a community-maintained registry, not legal advice: confirm with qualified "
                     "counsel before relying on it." + (f" Source: {src}" if src else ""))
    return "\n\n".join(parts)


def render_error(c: dict) -> str:
    if c["name"] == "get_asvs_requirement":
        return (f"ASVS 5.0.0 has no requirement {c['args']['requirement_id']}, so there is nothing to cite. I won't "
                "guess a different ID.")
    if c["name"] == "search_pci_controls" and "dataset" in c["text"].lower():
        return ("PCI DSS lookups need a PCI DSS dataset built from your licensed copy of the standard, and none is "
                "installed, so I can't cite PCI DSS requirements for this. Build it with pci-dss-mcp-build and ask "
                "again.")
    return f"The {c['name']} tool returned an error, so I have no evidence to cite."


def render_search(d: dict, args: dict, standard: str) -> str:
    q, matches = args["query"], d.get("matches", [])
    if not matches:
        return f"{standard} returned no requirement matching \"{q}\", so I can't cite one. I won't guess an ID."
    level = f" up to level {args['level']}" if args.get("level") else ""
    lines = [f"{standard} requirements{level} matching \"{q}\":"]
    lines += [f"- {m['id']}" + (f": {m['title']}" if m.get("title") else "") for m in matches]
    if d.get("total", 0) > len(matches):
        lines.append(f"These are the top {len(matches)} of {d['total']} matches.")
    if standard.startswith("PCI"):
        lines.append("The requirement wording is in your locally built PCI DSS dataset and is not reproduced here.")
    return "\n".join(lines)


def render_get_asvs(d: dict, args: dict) -> str:
    if "requirements" in d:
        lines = [f"{d['id']} ({d['title']}) has {d['requirement_count']} requirements:"]
        return "\n".join(lines + [f"- {x['id']} (level {x['level']}): {x['requirement']}" for x in d["requirements"]])
    text = f"{d['id']} (level {d['level']}, {d['chapter']} > {d['section']}): {d['requirement']}"
    if d.get("cwe"):
        text += f"\nCWE: {d['cwe']}"
    if d.get("pci_dss_ids"):
        text += f"\nMapped PCI DSS requirements: {', '.join(d['pci_dss_ids'])}"
    return text


def render_privacy_search(d: dict, args: dict) -> str:
    if not d.get("matches"):
        return "The privacy registry returned no rule for that question, so I can't cite one. I won't guess."
    lines = ["No rules are mapped for that jurisdiction yet, so these come from the EU GDPR baseline (fallback):"
             if d.get("fallback") else "From the privacy registry:"]
    for m in d["matches"]:
        value = f": {yes(m['value'])}" + (f" {m['unit']}" if m.get("unit") else "") if "value" in m else ""
        lines.append(f"- {m['id']} ({m['title']}){value}")
    return "\n".join(lines)


def fallback_note(d: dict) -> str:
    routing = d.get("routing") or {}
    if routing.get("fallback_applied") or d.get("fallback"):
        return (f"No rules are mapped for {routing.get('requested', 'that jurisdiction')} yet, so this is the EU GDPR "
                "baseline (fallback); check local rules before relying on it.\n")
    return ""


def render_transfer(d: dict, args: dict) -> str:
    return (fallback_note(d) + f"{d['id']}: a transfer to {d['to']} is {d['status']} (risk: {d['risk']})"
            + (f" for {args['data_category']} data." if args.get("data_category") else "."))


def render_consent(d: dict, args: dict) -> str:
    j = d["jurisdiction"]
    lines = [fallback_note(d) + f"{j['id']} ({j['name']}), {TRACKING[d['tracking_type']]} tracking:",
             f"- Opt-in consent required: {yes(d.get('opt_in_required'))}",
             f"- Opt-out link required: {yes(d.get('opt_out_link_required'))}",
             f"- Consent model: {d.get('consent_model')}",
             f"- Honor Global Privacy Control: {yes(d.get('honor_gpc_signal'))}"]
    if d.get("banner_elements"):
        lines += ["Banner must show:"] + [f"- {x}" for x in d["banner_elements"]]
    if d.get("notes"):
        lines.append(f"Note: {d['notes']}")
    return "\n".join(lines)


def render_jurisdiction(d: dict, args: dict) -> str:
    j = d["jurisdiction"]
    lines = [fallback_note(d) + f"{j['id']}: {j['name']}, {j['framework']} (status: {j['status']}, effective "
             f"{j['effective_date']})."]
    age = j.get("children_age_threshold")
    for label, value in (("Consent model", j.get("consent_model")),
                         ("Breach notification deadline", j.get("breach_deadline") and deadline(j["breach_deadline"])),
                         ("Data subject request deadline", j.get("dsar_deadline") and deadline(j["dsar_deadline"])),
                         ("Children's consent age", age is not None and f"{age} years"),
                         ("Sensitive data consent", j.get("sensitive_data_consent")),
                         ("Regulator", j.get("regulator")), ("Maximum penalty", j.get("max_penalty"))):
        if value:
            lines.append(f"- {label}: {value}")
    return "\n".join(lines)


def render_scans(scans: list[dict]) -> str:
    rows, asvs_rows = [], {}
    for c in scans:
        family_pci = TOOLS[c["name"]]["server"] == "pci"
        for f in json.loads(c["text"]).get("findings", []):
            if family_pci:
                pci = [f.get("id") or f.get("pci_requirement_id")] + f.get("related_requirement_ids", [])
                asvs = f.get("asvs") or f.get("asvs_requirement_ids") or []
            else:
                asvs = [f.get("id") or f.get("asvs_requirement_id")]
                pci = f.get("pci") or f.get("pci_dss_ids") or []
            row = {"line": f.get("line"), "asvs": asvs, "pci": pci, "cwe": f.get("cwe"),
                   "severity": f.get("severity"), "issue": f.get("issue_description")}
            covered = family_pci and any(set(pci[:1]) <= set(o["pci"]) for o in asvs_rows.get(row["line"], []))
            if not covered:
                rows.append(row)
                if not family_pci:
                    asvs_rows.setdefault(row["line"], []).append(row)
    thing = THING[scans[0]["name"]]
    if not rows:
        return (f"The scan found no violation of the rules it checks in this {thing}. That is not proof of "
                "compliance: the scanner looks for known patterns only, so areas such as authorization, business "
                "logic and data flow still need manual review.")
    rows.sort(key=lambda x: (x["line"] is None, x["line"] or 0))
    detail = any(x["issue"] for x in rows)
    head = "| Line | ASVS 5.0.0 | PCI DSS v4.0.1 | CWE |" + (" Severity | Issue |" if detail else "")
    out = [f"Verdict: the {thing} does not meet the requirements below ({len(rows)} finding"
           f"{'s' if len(rows) != 1 else ''}).", "", head, "|" + "---|" * (6 if detail else 4)]
    for x in rows:
        cells = [str(x["line"] or "-"), ", ".join(x["asvs"]) or "-", ", ".join(x["pci"]) or "-", x["cwe"] or "-"]
        if detail:
            cells += [x["severity"] or "-", x["issue"] or "-"]
        out.append("| " + " | ".join(cells) + " |")
    out += ["", "These results come from pattern-based scanners: they show where the " + thing + " breaks a rule, "
            "not that the rest of it meets the standards."]
    return "\n".join(out)


RENDER = {"search_asvs_requirements": lambda d, a: render_search(d, a, "ASVS 5.0.0"),
          "search_pci_controls": lambda d, a: render_search(d, a, "PCI DSS v4.0.1"),
          "get_asvs_requirement": render_get_asvs, "search_privacy_rules": render_privacy_search,
          "evaluate_cross_border_transfer": render_transfer, "get_consent_requirements": render_consent,
          "get_jurisdiction_compliance": render_jurisdiction}


async def build(seed: int, samples: int, out: Path) -> dict:
    os.environ["ASVS_MCP_RATE_LIMIT"] = "0"
    kind = pci_dataset_kind()
    if kind == "none":
        print("PCI DSS dataset not found: skipping PCI DSS lookups (set PCI_DSS_DATA_PATH to include them).",
              file=sys.stderr)
    builder, seen = Builder(seed, pci_lookups=kind != "none"), set()
    missing = await missing_pci_dataset_error()
    sizes = {"train": samples, "val": max(4, samples // 10), "test": max(8, samples // 10)}
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": seed, "pci_dataset": kind, "servers": {p: version(p) for p in (
        "mcp-server-asvs-security-assistant", "mcp-server-pci-dss-compliance-assistant",
        "mcp-server-privacy-compliance-assistant")}, "splits": {}}
    for split, n in sizes.items():
        records = await builder.split(split, n, seen, missing)
        with open(out / f"{split}.jsonl", "w", encoding="utf-8") as fh:
            for rec in records:
                if split != "test":  # train/val keep only the masked prompt; test keeps the raw input to re-run tools
                    rec = {k: v for k, v in rec.items() if k not in ("content", "question", "language")}
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        manifest["splits"][split] = {"records": len(records),
                                     "scenarios": dict(sorted(Counter(r["scenario"] for r in records).items()))}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--samples", type=int, default=4000, help="Training records; val and test get a tenth each.")
    p.add_argument("--out", type=Path, default=Path("data/processed"))
    a = p.parse_args(argv)
    manifest = asyncio.run(build(a.seed, a.samples, a.out))
    counts = {k: v["records"] for k, v in manifest["splits"].items()}
    print(json.dumps(counts | {"pci_dataset": manifest["pci_dataset"]}))


if __name__ == "__main__":
    main()
