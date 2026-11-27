# 🛡️ AI Cyber Defense — 2-PC Live Demo Guide
### Step-by-Step Instructions for College Project Evaluation

---

## 📌 Overview

| Item | Details |
|------|---------|
| **Machine A** | Your laptop — runs the AI detection system |
| **Machine B** | Evaluator's/second laptop — generates attack traffic |
| **Network** | Both must be on the **same Wi-Fi** |
| **Machine A IP** | `192.168.1.31` *(verify before demo — see Step 1)* |

---

## ✅ PRE-DEMO CHECKLIST (Do This the Night Before)

- [ ] Both PCs connected to **same Wi-Fi network**
- [ ] Python 3.x installed on **Machine B** (`python --version`)
- [ ] `tools/attacker_sim.py` copied to Machine B (via USB / Google Drive / Bluetooth)
- [ ] Project folder exists on Machine A: `c:\Users\saiha\Downloads\Intrusion\`
- [ ] Models present: `dir c:\Users\saiha\Downloads\Intrusion\artifacts\models\production_model\`
- [ ] Windows Defender Firewall **temporarily disabled** on Machine A (or ports 80, 22, 21, 8080, 4444 added as exceptions)

---

## 🔥 DEMO SEQUENCE — STEP BY STEP

---

### STEP 1 — Find Machine A's IP Address

Open **PowerShell** on Machine A and run:

```powershell
ipconfig
```

Look for **Wi-Fi adapter** → **IPv4 Address**. It should show:

```
IPv4 Address. . . . . . . . . . . : 192.168.1.31
```

> ⚠️ This IP may change if you reconnect to Wi-Fi. Always confirm before demo.

---

### STEP 2 — Start the AI Detection Dashboard (Machine A — Terminal 1)

Open **PowerShell Terminal 1** on Machine A:

```powershell
cd c:\Users\saiha\Downloads\Intrusion
python training/predict.py
```

**Wait for this output:**
```
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
```

Then open the browser and go to:
```
http://127.0.0.1:8000
```

You'll see the **AI Cyber Defense dashboard** showing:
- Champion Model: **LightGBM**
- Macro F1-Score: **0.9154**
- Test Accuracy: **99.87%**
- Buttons: Load DDoS Flood, Load PortScan, Load SSH-Patator, Load SQL Injection

> 💡 **What to tell the evaluator**: "This is our real-time AI defense dashboard. It uses our trained LightGBM model — the champion out of 7 models we trained — to classify any incoming network flow in under 5 milliseconds."

---

### STEP 3 — Start the Live Network Sensor (Machine A — Terminal 2)

Open a **new PowerShell Terminal 2** on Machine A (keep Terminal 1 running):

```powershell
cd c:\Users\saiha\Downloads\Intrusion
python training/live_sensor.py
```

**Wait for this output:**
```
============================================================
  AI CYBER DEFENSE — LIVE NETWORK SENSOR
============================================================
[+] Listening on port 80   (HTTP)
[+] Listening on port 22   (SSH)
[+] Listening on port 21   (FTP)
[+] Listening on port 8080 (HTTP-Alt)
[+] Listening on port 4444 (C2/Backdoor)
[+] Listening on port 9999 (Custom)
------------------------------------------------------------
  SENSOR READY — Waiting for connections...
============================================================
```

> 💡 **What to tell the evaluator**: "This sensor listens on 6 TCP ports simultaneously. When Machine B sends traffic, the sensor captures it, extracts 70 network flow features — things like packet count, flow duration, window size — and feeds them to the AI model for real-time classification."

---

### STEP 4 — Demonstrate Normal (Benign) Traffic (Machine B)

On **Machine B**, open a browser and visit:
```
http://192.168.1.31:80
```

**What you'll see on Machine A — Terminal 2:**
```
[2024-xx-xx xx:xx:xx] CONNECTION from 192.168.1.XX:PORT → port 80
  Features extracted: 70
  🟢 BENIGN  (confidence: 98.3%)  [LightGBM]
```

> 💡 **What to tell the evaluator**: "Normal web browsing is correctly classified as BENIGN. Notice the source IP — that's Machine B's real IP address. Real network traffic, real classification."

---

### STEP 5 — Port Scan Attack (Machine B)

On **Machine B**, open **PowerShell** and run:

```powershell
# Option A — Pure PowerShell (no Python needed)
80, 22, 21, 8080, 4444 | ForEach-Object { Test-NetConnection -ComputerName 192.168.1.31 -Port $_ }
```

OR if Python is available on Machine B:

```powershell
# Option B — Python attacker script
python attacker_sim.py --target 192.168.1.31 --mode portscan
```

**What you'll see on Machine A — Terminal 2:**
```
[2024-xx-xx xx:xx:xx] CONNECTION from 192.168.1.XX:PORT → port 80
  Features extracted: 70
  🔴 ATTACK DETECTED: PortScan  (confidence: 94.1%)  [LightGBM]
  ⚠  ALERT: Intrusion attempt flagged from 192.168.1.XX

[2024-xx-xx xx:xx:xx] CONNECTION from 192.168.1.XX:PORT → port 22
  Features extracted: 70
  🔴 ATTACK DETECTED: PortScan  (confidence: 92.7%)  [LightGBM]
```

> 💡 **What to tell the evaluator**: "Port scanning is one of the first things an attacker does — they probe which ports are open. Our model detects this pattern. The key features are: short flow duration, SYN flag count, and connections across multiple ports in rapid succession."

---

### STEP 6 — DDoS Flood Attack (Machine B)

```powershell
python attacker_sim.py --target 192.168.1.31 --mode ddos --rate 50
```

This sends 50 rapid connection floods per second to Machine A.

**What you'll see on Machine A — Terminal 2:**
```
[2024-xx-xx xx:xx:xx] CONNECTION from 192.168.1.XX:PORT → port 80
  Features extracted: 70
  🔴 ATTACK DETECTED: DDoS  (confidence: 97.2%)  [LightGBM]
  ⚠  ALERT: Intrusion attempt flagged from 192.168.1.XX

[2024-xx-xx xx:xx:xx] CONNECTION from 192.168.1.XX:PORT → port 80
  Features extracted: 70
  🔴 ATTACK DETECTED: DDoS  (confidence: 96.8%)  [LightGBM]
```

> 💡 **What to tell the evaluator**: "DDoS — Distributed Denial of Service — tries to overwhelm a server with traffic. The AI picks up on the abnormally high packet count, tiny flow duration, and zero backward packets. These are classic DDoS signatures in the feature space."

---

### STEP 7 — SSH Brute Force Attack (Machine B)

```powershell
python attacker_sim.py --target 192.168.1.31 --mode ssh-patator
```

Simulates repeated SSH login attempts (like the tool Patator used in real attacks).

**What you'll see on Machine A — Terminal 2:**
```
[2024-xx-xx xx:xx:xx] CONNECTION from 192.168.1.XX:PORT → port 22
  Features extracted: 70
  🔴 ATTACK DETECTED: SSH-Patator  (confidence: 89.5%)  [LightGBM]
  ⚠  ALERT: Intrusion attempt flagged from 192.168.1.XX
```

> 💡 **What to tell the evaluator**: "This simulates a brute-force SSH attack — repeatedly trying to guess the password. The AI recognizes the pattern: repeated short-lived connections to port 22, with specific window sizes and sequence numbers."

---

### STEP 8 — SQL Injection Attack (Machine B)

```powershell
python attacker_sim.py --target 192.168.1.31 --mode sqli
```

**What you'll see on Machine A — Terminal 2:**
```
[2024-xx-xx xx:xx:xx] CONNECTION from 192.168.1.XX:PORT → port 80
  Features extracted: 70
  🔴 ATTACK DETECTED: Web Attack SQL Injection  (confidence: 85.3%)  [LightGBM]
  ⚠  ALERT: Intrusion attempt flagged from 192.168.1.XX
```

> 💡 **What to tell the evaluator**: "SQL Injection targets web applications by injecting malicious database commands. At the network level, the payload size anomaly, the destination port, and packet structure give it away."

---

### STEP 9 — Run All Attacks Sequentially (Grand Finale)

For maximum impact at the end of the demo:

```powershell
python attacker_sim.py --target 192.168.1.31 --mode all
```

This runs all attack modes back-to-back. Machine A's terminal will light up with consecutive `🔴 ATTACK DETECTED` alerts.

---

### STEP 10 — Show the Dashboard While Attacks Run

While the attacks run, switch to **Machine A — Terminal 1's browser** (`http://127.0.0.1:8000`) and click each button:

| Button | Shows |
|--------|-------|
| **Load DDoS Flood** | Feature vector of a typical DDoS flow |
| **Load PortScan** | Feature vector of a port scan |
| **Load SSH-Patator** | Feature vector of an SSH brute force |
| **Load SQL Injection** | Feature vector of an SQL injection |

Then click **"Inspect Network Flow"** → Shows:
- **Classification result** (top right)
- **Confidence %**
- **Anomaly Score** (Isolation Forest)
- **Top Contributing Features** with deviation from normal

> 💡 **What to tell the evaluator**: "The dashboard shows which features drove the decision. For example, 'Flow Duration: +49813 deviation from median' means this flow lasted much longer than a normal connection — a classic indicator of malicious activity."

---

## 🗣️ WHAT TO SAY — EVALUATOR TALKING POINTS

### Q: "What is this project?"
> "This is an AI-powered Network Intrusion Detection System (NIDS). We trained 7 machine learning models on the CIC-IDS2017 dataset — 2.56 million real network flows including 15 types of attacks. The best model, LightGBM, achieves 99.87% test accuracy and 0.9154 Macro F1-score. It runs in real-time, classifying any network connection in under 5 milliseconds."

### Q: "How does it detect attacks?"
> "Every network connection produces a 'flow' — a summary of statistics. We extract 70 features from each flow: things like how long the connection lasted, how many packets were sent, what TCP flags were used, and the initial window size. These 70 numbers are fed into the LightGBM model, which learned from millions of real attack examples what attack patterns look like versus normal traffic."

### Q: "What's the difference between packets and flows?"
> "A packet is a single unit of data. A flow is a collection of all packets between two endpoints during one connection session. We work at the flow level — it's more reliable because one flow summarizes thousands of packets into 70 meaningful statistics."

### Q: "Why LightGBM and not deep learning?"
> "We tested 7 models including a PyTorch Deep Neural Network. LightGBM outperformed all others on the Macro F1-score (0.9154), which matters because it treats all 15 attack classes equally — not just the common ones. It also trains 10x faster and runs inference in under 5ms, which is critical for real-time detection."

### Q: "What dataset did you use?"
> "CIC-IDS2017 — the Canadian Institute for Cybersecurity's benchmark dataset. It contains real attack traffic generated in a controlled lab environment: DDoS, PortScan, Brute Force, Infiltration, Heartbleed, Web Attacks, and Botnets."

---

## 🔧 TROUBLESHOOTING

| Problem | Solution |
|---------|---------|
| Machine B can't reach Machine A | Disable Windows Firewall on Machine A, or add exceptions for ports 80, 22, 21, 8080, 4444 |
| Sensor says "port already in use" | Normal — it skips ports that Windows already uses (e.g., IIS on port 80). It still listens on others. |
| Dashboard shows error on startup | Make sure `artifacts/models/production_model/` exists. Run `dir artifacts\models\production_model\` to verify. |
| Attack classified as BENIGN | The sensor captures TCP connection metadata. Accuracy improves with more connections. Run `--mode all` for best results. |
| Machine A IP changed | Re-run `ipconfig` on Machine A and give the new IP to Machine B. |
| `attacker_sim.py` not found | Copy it from Machine A: `c:\Users\saiha\Downloads\Intrusion\tools\attacker_sim.py` |

---

## 📁 KEY FILES REFERENCE

| File | Purpose |
|------|---------|
| `training/predict.py` | FastAPI server + dashboard (port 8000) |
| `training/live_sensor.py` | Real-time TCP sensor (ports 80, 22, 21, 8080, 4444, 9999) |
| `tools/attacker_sim.py` | Attack simulator — copy this to Machine B |
| `artifacts/models/production_model/` | Trained LightGBM champion model |
| `artifacts/logs/` | Training logs, metrics, feature importance |

---

## ⏱️ DEMO TIMELINE (10 minutes)

| Time | Action |
|------|--------|
| 0:00 — 1:00 | Intro: Explain the project (use Q&A talking points above) |
| 1:00 — 2:00 | Show dashboard at `http://127.0.0.1:8000`, explain each metric |
| 2:00 — 3:00 | Start live sensor, explain what it listens for |
| 3:00 — 4:00 | Machine B: Benign traffic → show BENIGN detection |
| 4:00 — 5:30 | Machine B: Port Scan + DDoS → show alerts |
| 5:30 — 7:00 | Machine B: SSH Brute Force + SQL Injection → show alerts |
| 7:00 — 8:30 | Dashboard: Click each attack button, show feature vectors + top contributors |
| 8:30 — 10:00 | Q&A — use talking points section |

---

*Generated for: AI Cyber Defense — Network Intrusion Detection System*  
*Dataset: CIC-IDS2017 | Champion Model: LightGBM | Macro F1: 0.9154 | Accuracy: 99.87%*
