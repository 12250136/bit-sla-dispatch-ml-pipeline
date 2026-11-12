"""
api.py
Microservice REST API Prediksi Risiko Pelanggaran SLA Tiket TI (Pre-Dispatching)
Menggunakan FastAPI & Validasi Skema Pydantic v2.

PT Bringin Inti Teknologi (BIT) - Divisi IT Operational (DIIO SME)
Kelompok 04 (Kelas 12.8A.12 - KG.043.10.A) - Universitas Nusa Mandiri
"""

import os
import json
import time
from typing import List, Literal, Optional
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model_final_bit_sla.joblib")
METADATA_PATH = os.path.join(BASE_DIR, "model_metadata.json")

app = FastAPI(
    title="BIT SLA Dispatch Risk Prediction API",
    description=(
        "Microservice peringatan dini risiko pelanggaran SLA tiket dukungan teknis TI "
        "pada fase pra-resolusi (Pre-Dispatching) untuk PT Bringin Inti Teknologi."
    ),
    version="1.0.0",
)

# Muat Artefak Model & Metadata saat startup
try:
    pipeline_model = joblib.load(MODEL_PATH)
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        model_metadata = json.load(f)
    OPTIMAL_THRESHOLD = float(
        model_metadata.get("decision_thresholds", {}).get("optimal_oof_threshold", 0.35)
    )
    HITL_BAND = model_metadata.get("decision_thresholds", {}).get(
        "uncertainty_band_hitl", [0.35, 0.55]
    )
except Exception as exc:
    pipeline_model = None
    model_metadata = {}
    OPTIMAL_THRESHOLD = 0.35
    HITL_BAND = [0.35, 0.55]
    print(f"[WARNING] Gagal memuat model saat startup: {exc}")


class TicketInputSchema(BaseModel):
    """Skema input fitur pra-resolusi tiket TI dengan validasi ketat Pydantic."""
    model_config = ConfigDict(populate_by_name=True)

    Ticket_ID: Optional[str] = Field(
        default="TICKET_NEW", description="ID tiket teranonimisasi (opsional)"
    )
    Daily_Ticket_Load: int = Field(
        ..., ge=0, le=500, description="Jumlah total tiket harian masuk pada hari pembukaan tiket"
    )
    Engineer_Queue_Load: int = Field(
        ..., ge=0, le=200, description="Jumlah antrean aktif teknisi/PIC saat tiket dibuka"
    )
    Hour_Created: int = Field(
        ..., ge=0, le=23, description="Jam pembukaan tiket (0-23 WIB)"
    )
    Day_Of_Week: int = Field(
        ..., ge=0, le=6, description="Indeks hari (0=Senin s.d. 6=Minggu)"
    )
    Is_Weekend: int = Field(
        ..., ge=0, le=1, description="Indikator akhir pekan (0=Hari Kerja, 1=Akhir Pekan)"
    )
    Text_Char_Length: int = Field(
        ..., ge=1, le=5000, description="Panjang karakter ringkasan deskripsi tiket"
    )
    Text_Word_Count: int = Field(
        ..., ge=1, le=1000, description="Jumlah kata pada ringkasan deskripsi tiket"
    )
    Initial_Priority_Score: int = Field(
        ..., ge=1, le=4, description="Skor urgensi awal (1=Low, 2=Medium, 3=High, 4=Critical)"
    )
    Historical_Component_Risk: float = Field(
        ..., ge=0.0, le=1.0, description="Skor historis risiko komponen/ketergantungan vendor (0.0-1.0)"
    )
    Infrastructure_Domain: Literal[
        "Storage_HPE_Alletra",
        "Nutanix_VM_Cluster",
        "Network_Firewall_OVPN",
        "IBM_Control_Desk_CMDB",
        "Banking_BRI_EDC_P2G",
        "Security_ISO_Compliance",
        "Database_Middleware",
    ] = Field(..., description="Domain infrastruktur TI terdampak")
    Ticket_Type: Literal[
        "Incident",
        "Service_Request",
        "Change_Configuration",
        "Audit_Verification",
        "Preventive_Maintenance",
    ] = Field(..., description="Jenis permintaan atau insiden tiket")
    Client_Segment: Literal[
        "BRI_Core_Banking",
        "BRI_Channel_EDC",
        "External_Enterprise",
        "Internal_DIIO",
        "BRI_Regional_Branch",
    ] = Field(..., description="Segmen klien layanan TI")
    Ticket_Summary: str = Field(
        ..., min_length=3, max_length=2000, description="Ringkasan keluhan teknis bebas PII"
    )


class PredictionResponse(BaseModel):
    ticket_id: str
    status_prediksi: str
    zona_triase: str
    probabilitas_sla_breach: float
    threshold_operasional: float
    perlu_tinjauan_hitl: bool
    rekomendasi_tindakan: str
    latency_ms: float


def _evaluate_single_ticket(ticket: TicketInputSchema) -> PredictionResponse:
    if pipeline_model is None:
        raise HTTPException(status_code=500, detail="Artefak model belum dimuat ke memori.")

    start_time = time.perf_counter()
    row_dict = {
        "Daily_Ticket_Load": ticket.Daily_Ticket_Load,
        "Engineer_Queue_Load": ticket.Engineer_Queue_Load,
        "Hour_Created": ticket.Hour_Created,
        "Day_Of_Week": ticket.Day_Of_Week,
        "Is_Weekend": ticket.Is_Weekend,
        "Text_Char_Length": ticket.Text_Char_Length,
        "Text_Word_Count": ticket.Text_Word_Count,
        "Initial_Priority_Score": ticket.Initial_Priority_Score,
        "Historical_Component_Risk": ticket.Historical_Component_Risk,
        "Infrastructure_Domain": ticket.Infrastructure_Domain,
        "Ticket_Type": ticket.Ticket_Type,
        "Client_Segment": ticket.Client_Segment,
        "Ticket_Summary": ticket.Ticket_Summary,
    }
    input_df = pd.DataFrame([row_dict])

    prob_breach = float(pipeline_model.predict_proba(input_df)[0][1])
    is_breach = prob_breach >= OPTIMAL_THRESHOLD

    if prob_breach < HITL_BAND[0]:
        zona = "ZONA HIJAU (AMAN / SLA MET)"
        hitl = False
        rekomendasi = "Lanjutkan alur dispatch standar otomatis ke antrean teknisi terjadwal."
    elif HITL_BAND[0] <= prob_breach <= HITL_BAND[1]:
        zona = "ZONA KUNING (UNCERTAINTY BAND - HUMAN-IN-THE-LOOP)"
        hitl = True
        rekomendasi = (
            "Wajib verifikasi manual 1-2 menit oleh Koordinator Helpdesk untuk mengecek "
            "potensi bottleneck persetujuan keamanan/vendor pihak ketiga."
        )
    else:
        zona = "ZONA MERAH (KRITIS / HIGH RISK SLA BREACH)"
        hitl = True
        rekomendasi = (
            "Eskalasi Prioritas P1 otomatis dan tugaskan Co-PIC Senior DIIO SME segera."
        )

    elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

    return PredictionResponse(
        ticket_id=ticket.Ticket_ID or "TICKET_NEW",
        status_prediksi="TERLAMBAT (SLA BREACHED)" if is_breach else "AMAN (SLA MET)",
        zona_triase=zona,
        probabilitas_sla_breach=round(prob_breach, 4),
        threshold_operasional=OPTIMAL_THRESHOLD,
        perlu_tinjauan_hitl=hitl,
        rekomendasi_tindakan=rekomendasi,
        latency_ms=elapsed_ms,
    )


@app.get("/health")
def health_check():
    return {
        "status": "healthy" if pipeline_model is not None else "degraded",
        "model_loaded": pipeline_model is not None,
        "optimal_threshold": OPTIMAL_THRESHOLD,
        "uncertainty_band": HITL_BAND,
    }


@app.get("/metadata")
def get_metadata():
    if not model_metadata:
        raise HTTPException(status_code=404, detail="Metadata model tidak ditemukan.")
    return model_metadata


@app.post("/predict", response_model=PredictionResponse)
def predict_single_ticket(ticket: TicketInputSchema):
    return _evaluate_single_ticket(ticket)


@app.post("/batch-predict", response_model=List[PredictionResponse])
def predict_batch_tickets(tickets: List[TicketInputSchema]):
    if not tickets:
        raise HTTPException(status_code=400, detail="Daftar tiket batch tidak boleh kosong.")
    return [_evaluate_single_ticket(t) for t in tickets]
