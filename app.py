"""
app.py
Portal Web Interaktif Human-in-the-Loop (HITL) Prediksi Risiko SLA Tiket TI
Divisi IT Operational (DIIO SME) - PT Bringin Inti Teknologi (BIT)

Kelompok 04 (Kelas 12.8A.12 - KG.043.10.A) - Universitas Nusa Mandiri
"""

import os
import json
import joblib
import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model_final_bit_sla.joblib")
METADATA_PATH = os.path.join(BASE_DIR, "model_metadata.json")

st.set_page_config(
    page_title="BIT SLA Dispatch Risk Portal - DIIO SME",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_resource
def load_pipeline_and_metadata():
    model = joblib.load(MODEL_PATH)
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta


try:
    model, metadata = load_pipeline_and_metadata()
    optimal_th = float(metadata["decision_thresholds"]["optimal_oof_threshold"])
    hitl_band = metadata["decision_thresholds"]["uncertainty_band_hitl"]
except Exception as e:
    st.error(f"Gagal memuat model atau metadata: {e}")
    st.stop()

# Header Portal Operasional
st.title("🛡️ Sistem Peringatan Dini Risiko Pelanggaran SLA Tiket TI")
st.caption(
    "PT Bringin Inti Teknologi (BIT) — Divisi Digital Infrastructure & IT Operations (DIIO SME) | "
    f"Model: Optuna-Tuned Random Forest | Optimal OOF Threshold: {optimal_th:.2f}"
)

# Preset Skenario Uji Nyata (Benchmark dari Tugas 05 & 06)
PRESET_SCENARIOS = {
    "Input Manual Kustom": None,
    "Skenario 1: Kasus Normal (Audit CMDB Rutin)": {
        "Ticket_ID": "TICKET_0201",
        "Daily_Ticket_Load": 11,
        "Engineer_Queue_Load": 4,
        "Hour_Created": 10,
        "Day_Of_Week": 1,
        "Is_Weekend": 0,
        "Initial_Priority_Score": 1,
        "Historical_Component_Risk": 0.18,
        "Infrastructure_Domain": "IBM_Control_Desk_CMDB",
        "Ticket_Type": "Audit_Verification",
        "Client_Segment": "Internal_DIIO",
        "Ticket_Summary": "Verifikasi inventaris CMDB ICD aset server cabang rutin harian",
    },
    "Skenario 2: Kasus Near-Boundary (TICKET_0119 - Open Port NGINX P2G/EDC)": {
        "Ticket_ID": "TICKET_0119",
        "Daily_Ticket_Load": 21,
        "Engineer_Queue_Load": 11,
        "Hour_Created": 9,
        "Day_Of_Week": 3,
        "Is_Weekend": 0,
        "Initial_Priority_Score": 2,
        "Historical_Component_Risk": 0.64,
        "Infrastructure_Domain": "Banking_BRI_EDC_P2G",
        "Ticket_Type": "Change_Configuration",
        "Client_Segment": "BRI_Channel_EDC",
        "Ticket_Summary": "Setup Open Port NGINX P2G EDC and PARI firewall approval",
    },
    "Skenario 3: Kasus Near-Boundary (TICKET_0524 - Pentest & VA ISO)": {
        "Ticket_ID": "TICKET_0524",
        "Daily_Ticket_Load": 23,
        "Engineer_Queue_Load": 12,
        "Hour_Created": 11,
        "Day_Of_Week": 4,
        "Is_Weekend": 0,
        "Initial_Priority_Score": 2,
        "Historical_Component_Risk": 0.68,
        "Infrastructure_Domain": "Security_ISO_Compliance",
        "Ticket_Type": "Audit_Verification",
        "Client_Segment": "BRI_Core_Banking",
        "Ticket_Summary": "Pentest VA and Create Document for ISO security compliance audit",
    },
    "Skenario 4: Kasus Kritis Tinggi (Storage HPE Alletra & Core Banking)": {
        "Ticket_ID": "TICKET_0612",
        "Daily_Ticket_Load": 31,
        "Engineer_Queue_Load": 18,
        "Hour_Created": 17,
        "Day_Of_Week": 4,
        "Is_Weekend": 0,
        "Initial_Priority_Score": 4,
        "Historical_Component_Risk": 0.91,
        "Infrastructure_Domain": "Storage_HPE_Alletra",
        "Ticket_Type": "Incident",
        "Client_Segment": "BRI_Core_Banking",
        "Ticket_Summary": "Storage HPE Alletra LUN expansion replication delay cluster node",
    },
}

with st.sidebar:
    st.header("⚡ Simulasi Skenario Cepat")
    selected_preset = st.selectbox("Pilih Profil Tiket Uji:", list(PRESET_SCENARIOS.keys()))
    preset_data = PRESET_SCENARIOS[selected_preset]
    st.markdown("---")
    st.markdown("**Kebijakan Kalibrasi Threshold:**")
    st.info(
        f"- **Zona Hijau (`< {hitl_band[0]:.2f}`)**: Aman (SLA Met)\n"
        f"- **Zona Kuning (`{hitl_band[0]:.2f} - {hitl_band[1]:.2f}`)**: Uncertainty Band (HITL Review)\n"
        f"- **Zona Merah (`> {hitl_band[1]:.2f}`)**: Kritis (Eskalasi P1 + Co-PIC)"
    )

col_form, col_result = st.columns([1.15, 1.35])

with col_form:
    st.subheader("📋 Parameter Pra-Resolusi Tiket Masuk")
    with st.form("dispatch_ticket_form"):
        ticket_id = st.text_input(
            "ID Tiket (Teranonimisasi)",
            value=preset_data["Ticket_ID"] if preset_data else "TICKET_0683",
        )
        c1, c2 = st.columns(2)
        with c1:
            daily_load = st.number_input(
                "Daily Ticket Load", min_value=0, max_value=500,
                value=preset_data["Daily_Ticket_Load"] if preset_data else 15,
            )
            hour_created = st.slider(
                "Jam Pembukaan Tiket (WIB)", min_value=0, max_value=23,
                value=preset_data["Hour_Created"] if preset_data else 10,
            )
            priority_score = st.selectbox(
                "Initial Priority Score (1-4)", options=[1, 2, 3, 4],
                index=(preset_data["Initial_Priority_Score"] - 1) if preset_data else 1,
            )
        with c2:
            queue_load = st.number_input(
                "Engineer Queue Load", min_value=0, max_value=200,
                value=preset_data["Engineer_Queue_Load"] if preset_data else 7,
            )
            day_of_week = st.selectbox(
                "Hari Pembukaan (0=Senin..6=Minggu)", options=[0, 1, 2, 3, 4, 5, 6],
                index=preset_data["Day_Of_Week"] if preset_data else 2,
            )
            comp_risk = st.slider(
                "Historical Component Risk", min_value=0.0, max_value=1.0, step=0.01,
                value=float(preset_data["Historical_Component_Risk"]) if preset_data else 0.40,
            )

        domains = [
            "Storage_HPE_Alletra", "Nutanix_VM_Cluster", "Network_Firewall_OVPN",
            "IBM_Control_Desk_CMDB", "Banking_BRI_EDC_P2G", "Security_ISO_Compliance",
            "Database_Middleware",
        ]
        types = [
            "Incident", "Service_Request", "Change_Configuration",
            "Audit_Verification", "Preventive_Maintenance",
        ]
        segments = [
            "BRI_Core_Banking", "BRI_Channel_EDC", "External_Enterprise",
            "Internal_DIIO", "BRI_Regional_Branch",
        ]

        infra_domain = st.selectbox(
            "Infrastructure Domain", options=domains,
            index=domains.index(preset_data["Infrastructure_Domain"]) if preset_data else 0,
        )
        ticket_type = st.selectbox(
            "Ticket Type", options=types,
            index=types.index(preset_data["Ticket_Type"]) if preset_data else 0,
        )
        client_segment = st.selectbox(
            "Client Segment", options=segments,
            index=segments.index(preset_data["Client_Segment"]) if preset_data else 0,
        )
        summary = st.text_area(
            "Ticket Summary (Bebas PII sesuai UU PDP)",
            value=preset_data["Ticket_Summary"] if preset_data else "Setup Open Port NGINX P2G EDC and PARI firewall approval",
            height=90,
        )

        submit_btn = st.form_submit_button("🚀 Jalankan Prediksi Risiko SLA", use_container_width=True)

with col_result:
    st.subheader("📊 Hasil Inferensi & Rekomendasi Triase HITL")
    if submit_btn:
        is_weekend = 1 if day_of_week >= 5 else 0
        input_df = pd.DataFrame([{
            "Daily_Ticket_Load": int(daily_load),
            "Engineer_Queue_Load": int(queue_load),
            "Hour_Created": int(hour_created),
            "Day_Of_Week": int(day_of_week),
            "Is_Weekend": int(is_weekend),
            "Text_Char_Length": len(summary.strip()),
            "Text_Word_Count": len(summary.strip().split()),
            "Initial_Priority_Score": int(priority_score),
            "Historical_Component_Risk": float(comp_risk),
            "Infrastructure_Domain": infra_domain,
            "Ticket_Type": ticket_type,
            "Client_Segment": client_segment,
            "Ticket_Summary": summary.strip(),
        }])

        prob_breach = float(model.predict_proba(input_df)[0][1])
        is_breach = prob_breach >= optimal_th

        m1, m2, m3 = st.columns(3)
        m1.metric("Probabilitas SLA Breach", f"{prob_breach * 100:.2f}%")
        m2.metric("Threshold Operasional", f"{optimal_th * 100:.0f}%")
        m3.metric("Status Keputusan", "TERLAMBAT" if is_breach else "AMAN")

        if prob_breach < hitl_band[0]:
            st.success(
                f"🟢 **ZONA HIJAU — AMAN (SLA MET)** (`{ticket_id}`)\n\n"
                "Tiket dapat diproses melalui antrean dispatch standar tanpa eskalasi darurat."
            )
        elif hitl_band[0] <= prob_breach <= hitl_band[1]:
            st.warning(
                f"🟡 **ZONA KUNING — UNCERTAINTY BAND HITL ({hitl_band[0]:.2f}–{hitl_band[1]:.2f})** (`{ticket_id}`)\n\n"
                "**Tindakan Wajib:** Koordinator Helpdesk melakukan tinjauan manual 1–2 menit "
                "(memeriksa ketergantungan persetujuan keamanan/vendor pihak ketiga) sebelum penugasan final."
            )
        else:
            st.error(
                f"🔴 **ZONA MERAH — KRITIS / HIGH RISK SLA BREACH** (`{ticket_id}`)\n\n"
                "**Tindakan Wajib:** Aktifkan Eskalasi Prioritas P1 dan tugaskan Co-PIC Senior DIIO SME segera!"
            )

        st.markdown("#### 🔍 Atribusi Faktor Risiko Lokal (Pre-Dispatching Signals)")
        risk_factors = []
        if daily_load >= 20:
            risk_factors.append(f"- 🔺 **Kepadatan Harian Tinggi ({daily_load} tiket/hari)** meningkatkan risiko antrean menumpuk.")
        if queue_load >= 10:
            risk_factors.append(f"- 🔺 **Beban Antrean Teknisi ({queue_load} tiket aktif)** mendekati titik jenuh kapasitas.")
        if comp_risk >= 0.60:
            risk_factors.append(f"- 🔺 **Risiko Historis Komponen Tinggi ({comp_risk:.2f})** pada domain `{infra_domain}` (potensi bottleneck vendor/security approval).")
        if is_weekend == 1 or hour_created >= 17:
            risk_factors.append(f"- 🔺 **Waktu Pembukaan Non-Standar (Jam {hour_created:02d}:00 WIB / Weekend={is_weekend})** memperbesar peluang keterlambatan respons.")
        if not risk_factors:
            risk_factors.append("- 🔹 **Seluruh indikator beban antrean, waktu pembukaan, dan risiko komponen berada pada rentang aman.**")

        for item in risk_factors:
            st.markdown(item)

        with st.expander("Lihat Payload Input Terstruktur (Bebas PII)"):
            st.dataframe(input_df, use_container_width=True)
    else:
        st.info(
            "Silakan pilih profil simulasi di sidebar kiri atau lengkapi parameter tiket, "
            "lalu tekan **Jalankan Prediksi Risiko SLA**."
        )
