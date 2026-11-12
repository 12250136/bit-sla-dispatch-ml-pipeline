"""
test_api.py
Pengujian Otomatis Validasi Pydantic, Skenario Ekstrim (Edge Cases),
dan Benchmark Latensi Inferensi Microservice (< 50 ms).

Kelompok 04 (Kelas 12.8A.12 - KG.043.10.A) - Universitas Nusa Mandiri
"""

import json
import time
import joblib
import numpy as np
import pandas as pd

try:
    from fastapi.testclient import TestClient
    from api import app
    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False


def run_all_tests():
    print("=" * 72)
    print("PENGUJIAN OTOMATIS MICROSERVICE API & VALIDASI PYDANTIC (TUGAS 06 / UTS)")
    print("Objek Riset: PT Bringin Inti Teknologi (BIT) - Divisi IT Operational")
    print("=" * 72)

    scenarios = [
        {
            "name": "Kasus Normal (Audit Rutin CMDB)",
            "payload": {
                "Ticket_ID": "TICKET_0201",
                "Daily_Ticket_Load": 10,
                "Engineer_Queue_Load": 3,
                "Hour_Created": 10,
                "Day_Of_Week": 1,
                "Is_Weekend": 0,
                "Text_Char_Length": 62,
                "Text_Word_Count": 9,
                "Initial_Priority_Score": 1,
                "Historical_Component_Risk": 0.15,
                "Infrastructure_Domain": "IBM_Control_Desk_CMDB",
                "Ticket_Type": "Audit_Verification",
                "Client_Segment": "Internal_DIIO",
                "Ticket_Summary": "Verifikasi inventaris CMDB ICD aset server cabang rutin harian",
            },
        },
        {
            "name": "Kasus Borderline (TICKET_0119 - NGINX P2G/EDC)",
            "payload": {
                "Ticket_ID": "TICKET_0119",
                "Daily_Ticket_Load": 22,
                "Engineer_Queue_Load": 12,
                "Hour_Created": 9,
                "Day_Of_Week": 3,
                "Is_Weekend": 0,
                "Text_Char_Length": 55,
                "Text_Word_Count": 9,
                "Initial_Priority_Score": 2,
                "Historical_Component_Risk": 0.65,
                "Infrastructure_Domain": "Banking_BRI_EDC_P2G",
                "Ticket_Type": "Change_Configuration",
                "Client_Segment": "BRI_Channel_EDC",
                "Ticket_Summary": "Setup Open Port NGINX P2G EDC and PARI firewall approval",
            },
        },
        {
            "name": "Kasus Kritis Tinggi (Storage HPE Alletra Core Banking)",
            "payload": {
                "Ticket_ID": "TICKET_0612",
                "Daily_Ticket_Load": 32,
                "Engineer_Queue_Load": 19,
                "Hour_Created": 18,
                "Day_Of_Week": 4,
                "Is_Weekend": 0,
                "Text_Char_Length": 64,
                "Text_Word_Count": 9,
                "Initial_Priority_Score": 4,
                "Historical_Component_Risk": 0.92,
                "Infrastructure_Domain": "Storage_HPE_Alletra",
                "Ticket_Type": "Incident",
                "Client_Segment": "BRI_Core_Banking",
                "Ticket_Summary": "Storage HPE Alletra LUN expansion replication delay cluster node",
            },
        },
    ]

    if HAS_FASTAPI:
        client = TestClient(app)
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health_data = health_resp.json()
        assert health_data["model_loaded"] is True
        assert health_data["optimal_threshold"] == 0.35
        print(f"[PASS] 1. Health Check & Threshold Verification: {health_data}")

        resp_empty = client.post("/predict", json={})
        assert resp_empty.status_code == 422
        print(f"[PASS] 2. Edge Case Body Kosong -> HTTP {resp_empty.status_code} (Validasi Pydantic aktif)")

        invalid_negative = dict(scenarios[1]["payload"])
        invalid_negative["Engineer_Queue_Load"] = -5
        resp_neg = client.post("/predict", json=invalid_negative)
        assert resp_neg.status_code == 422
        print(f"[PASS] 3. Edge Case Queue Load Negatif (-5) -> HTTP {resp_neg.status_code}")

        invalid_domain = dict(scenarios[1]["payload"])
        invalid_domain["Infrastructure_Domain"] = "Unknown_Legacy_Server"
        resp_dom = client.post("/predict", json=invalid_domain)
        assert resp_dom.status_code == 422
        print(f"[PASS] 4. Edge Case Kategori Domain Tidak Valid -> HTTP {resp_dom.status_code}")

        print("\n--- HASIL INFERENSI 3 PROFIL SKENARIO RIIL (THRESHOLD = 0.35) ---")
        for sc in scenarios:
            r = client.post("/predict", json=sc["payload"])
            assert r.status_code == 200
            res = r.json()
            print(
                f"  * {sc['name']}: Prob={res['probabilitas_sla_breach']:.4f} | "
                f"Status={res['status_prediksi']} | Zona={res['zona_triase']}"
            )

        latencies = []
        bench_payload = scenarios[1]["payload"]
        for _ in range(100):
            t0 = time.perf_counter()
            resp = client.post("/predict", json=bench_payload)
            t1 = time.perf_counter()
            assert resp.status_code == 200
            latencies.append((t1 - t0) * 1000.0)
    else:
        print("[INFO] FastAPI tidak terpasang di runtime minimal; menjalankan uji langsung Pipeline Joblib.")
        model = joblib.load("model_final_bit_sla.joblib")
        with open("model_metadata.json", "r", encoding="utf-8") as f:
            meta = json.load(f)
        th = float(meta["decision_thresholds"]["optimal_oof_threshold"])
        assert th == 0.35
        print(f"[PASS] 1. Model & Metadata Loaded (Optimal Threshold = {th})")

        print("\n--- HASIL INFERENSI 3 PROFIL SKENARIO RIIL (THRESHOLD = 0.35) ---")
        for sc in scenarios:
            row = {k: v for k, v in sc["payload"].items() if k != "Ticket_ID"}
            prob = float(model.predict_proba(pd.DataFrame([row]))[0][1])
            status = "TERLAMBAT (SLA BREACHED)" if prob >= th else "AMAN (SLA MET)"
            print(f"  * {sc['name']}: Prob={prob:.4f} | Status={status}")

        latencies = []
        bench_df = pd.DataFrame([{k: v for k, v in scenarios[1]["payload"].items() if k != "Ticket_ID"}])
        for _ in range(100):
            t0 = time.perf_counter()
            _ = model.predict_proba(bench_df)[0][1]
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000.0)

    mean_lat = float(np.mean(latencies))
    p95_lat = float(np.percentile(latencies, 95))
    max_lat = float(np.max(latencies))

    print("\n--- BENCHMARK LATENSI INFERENSI (100 REQUEST) ---")
    print(f"  * Rata-rata Latensi : {mean_lat:.2f} ms (Target Proposal UTS: < 50.00 ms)")
    print(f"  * Persentil-95 (P95): {p95_lat:.2f} ms")
    print(f"  * Latensi Maksimum  : {max_lat:.2f} ms")
    print("=" * 72)


if __name__ == "__main__":
    run_all_tests()
