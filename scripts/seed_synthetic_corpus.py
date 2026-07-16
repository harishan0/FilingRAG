"""Seed a small synthetic demo corpus for offline smoke tests."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SAMPLES = {
    ("NVDA", "10-K", "FY2025", "Risk Factors"): (
        "NVIDIA Corporation faces supply chain risks related to advanced semiconductor manufacturing capacity, "
        "TSMC process node allocation, and packaging constraints for AI GPUs. Mitigation strategies include "
        "multi-year capacity reservations, inventory buffers for HBM memory, and diversification of OSAT partners."
    ),
    ("NVDA", "earnings_call", "Q4-2025", "CFO"): (
        "Our data center revenue was driven by AI infrastructure demand. Hyperscalers continue to expand GPU clusters. "
        "We see sustained demand for Blackwell platform deployments into calendar 2025 and 2026."
    ),
    ("MU", "10-K", "FY2025", "Risk Factors"): (
        "Micron Technology depends on a limited number of suppliers for materials and equipment used in DRAM and HBM production. "
        "Supply chain risks include geopolitical tensions affecting Taiwan and South Korea manufacturing ecosystems. "
        "We mitigate through long-term supplier agreements, dual-sourcing where feasible, and expanding HBM capacity."
    ),
    ("MU", "earnings_call", "Q2-2025", "CEO"): (
        "AI-driven demand for high-bandwidth memory is accelerating. HBM is a key growth vector as GPU platforms scale. "
        "We characterize AI demand as structurally higher versus prior DRAM cycles."
    ),
    ("IREN", "10-Q", "Q1-2025", "Business"): (
        "Iris Energy Limited reported total operating power capacity of approximately 510 MW as of the latest quarter end, "
        "with additional energized capacity planned at Childress and other sites supporting AI cloud and Bitcoin mining operations."
    ),
    ("IREN", "earnings_call", "Q1-2025", "CEO"): (
        "Our strategy is to expand liquid-cooled AI data center capacity. Power capacity and grid interconnects are the scarce assets. "
        "We are converting mining sites into AI cloud capacity where economics favor GPU hosting."
    ),
    ("NBIS", "earnings_call", "Q4-2024", "CEO"): (
        "Nebius is building AI infrastructure cloud capacity. Capex is framed around GPU cluster buildout and power availability."
    ),
    ("META", "earnings_call", "Q4-2024", "CFO"): (
        "Meta continues significant AI capex investment to support Llama training and inference infrastructure."
    ),
    ("AMZN", "earnings_call", "Q1-2025", "CEO"): (
        "AWS AI infrastructure investment remains a priority. We continue expanding Trainium and Inferentia capacity alongside NVIDIA GPUs."
    ),
    ("AMZN", "earnings_call", "Q4-2024", "CFO"): (
        "AWS capex increased to support AI services. Customers are adopting Bedrock and custom model training workloads."
    ),
    ("AMZN", "earnings_call", "Q3-2024", "CEO"): (
        "We are investing ahead of demand in AI-capable data centers. AWS AI infrastructure is a multi-year build program."
    ),
    ("GOOGL", "earnings_call", "Q4-2024", "CEO"): (
        "Alphabet frames consumer AI features through Gemini integration across Search, Android, and Workspace."
    ),
    ("DUOL", "earnings_call", "Q4-2024", "CEO"): (
        "Duolingo describes AI-driven product strategy around personalized tutoring, Max subscription features, and LLM-powered exercises."
    ),
    ("AVGO", "10-Q", "Q1-2025", "MD&A"): (
        "Broadcom AI semiconductor demand remains robust for custom accelerators and networking silicon used in AI clusters."
    ),
    ("SMCI", "earnings_call", "Q2-2025", "CEO"): (
        "Super Micro continues to ship liquid-cooled AI server platforms. Demand is tied to NVIDIA GPU availability."
    ),
}


def main() -> None:
    manifest = []
    for (ticker, doc_type, period, section), text in SAMPLES.items():
        doc_id = f"{ticker}_{doc_type}_{period}"
        if doc_type in ("10-K", "10-Q"):
            out_dir = ROOT / "data" / "raw" / "sec" / ticker / doc_type / doc_id
        else:
            out_dir = ROOT / "data" / "raw" / "transcripts" / ticker / doc_id
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "text.txt").write_text(text.strip() + "\n", encoding="utf-8")
        meta = {
            "doc_id": doc_id,
            "ticker": ticker,
            "cik": "",
            "form": doc_type if doc_type in ("10-K", "10-Q") else "earnings_call",
            "accession": doc_id,
            "fiscal_period": period,
            "filed_date": "2025-01-01",
            "source_url": "",
            "ingest_source": "synthetic_demo",
            "section": section,
        }
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        manifest.append(
            {
                "doc_id": doc_id,
                "ticker": ticker,
                "doc_type": doc_type,
                "fiscal_period": period,
                "filed_date": "2025-01-01",
                "source_path": str(out_dir / "text.txt"),
                "status": "ok",
                "ingest_source": "synthetic_demo",
            }
        )
    processed = ROOT / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    (processed / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Seeded {len(manifest)} synthetic documents")


if __name__ == "__main__":
    main()
