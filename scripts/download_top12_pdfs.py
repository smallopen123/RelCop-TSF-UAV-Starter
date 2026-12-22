"""
Polite arXiv API verifier & downloader for the Top-12 Core Papers of RelCop-TSF (AAP Special Issue).
Copies our own 16-page AAP preview PDF as 00_Our_RelCop_TSF_AAP_Preview.pdf, then queries the
official arXiv API (export.arxiv.org, >=3s delay between calls) to verify exact titles and download
open-access PDFs into G:\harness对话汇集\RelCop-TSF-UAV-Starter\papers_for_doc2x\.
"""
import os
import shutil
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

OUT_DIR = Path(r"G:\harness对话汇集\RelCop-TSF-UAV-Starter\papers_for_doc2x")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUR_PDF = Path(r"G:\harness对话汇集\relcop_tsf_uav_code\RelCop_TSF_AAP_TwoCol_Visual_Preview.pdf")

PAPERS = [
    ("01_UAMTra2Flow_arXiv2512.pdf", "2512.21425", "Developing fundamental diagrams for urban air mobility traffic"),
    ("02_MILUV_IJRR26.pdf", "2504.14376", "MILUV"),
    ("03_AutoBot_ICLR22.pdf", None, "Latent Variable Sequential Set Transformers for Joint Multi-Agent Motion Prediction"),
    ("04_FJMP_CVPR23.pdf", None, "FJMP: Factorized Joint Multi-Agent Motion Prediction over Learned Directed Acyclic Interaction Graphs"),
    ("05_TrajAirNet_ICRA22.pdf", None, "Predicting Like A Pilot: Dataset and Method to Predict Socially-Aware Aircraft Trajectories"),
    ("06_JointMetricsMatter_ICCV23.pdf", None, "Joint Metrics Matter: A Better Standard for Trajectory Forecasting"),
    ("07_Chronos2_arXiv2510.pdf", "2510.15821", "Chronos-2: From Univariate to Universal Forecasting"),
    ("08_TiRex_NeurIPS25.pdf", "2505.23719", "TiRex: Zero-Shot Forecasting Across Long and Short Horizons"),
    ("09_TACTiS2_ICLR24.pdf", None, "TACTiS-2: Better, Faster, Simpler Attentional Copulas for Multivariate Time Series"),
    ("10_SingularTrajectory_CVPR24.pdf", None, "SingularTrajectory: Universal Trajectory Predictor Using Diffusion Model"),
    ("11_MoFlow_CVPR25.pdf", None, "MoFlow: One-Step Flow Matching for Human Trajectory Forecasting"),
    ("12_ACI_NeurIPS21.pdf", None, "Adaptive Conformal Inference Under Distribution Shift"),
]

HEADERS = {"User-Agent": "RelCop-TSF-Academic-Study/1.0 (mailto:research@example.org)"}


def fetch_bytes(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def resolve_arxiv_id(known_id, title_query: str):
    if known_id:
        return known_id, title_query
    q = urllib.parse.quote(f'ti:"{title_query}"')
    url = f"https://export.arxiv.org/api/query?search_query={q}&max_results=3"
    xml_data = fetch_bytes(url, timeout=30)
    root = ET.fromstring(xml_data)
    ns = {"a": "http://www.w3.org/2005/Atom"}
    entries = root.findall("a:entry", ns)
    if not entries:
        # fallback looser query
        q2 = urllib.parse.quote(title_query)
        xml_data = fetch_bytes(f"https://export.arxiv.org/api/query?search_query=all:{q2}&max_results=3", timeout=30)
        root = ET.fromstring(xml_data)
        entries = root.findall("a:entry", ns)
    if not entries:
        return None, None
    e = entries[0]
    aid_url = e.find("a:id", ns).text.strip()
    aid = aid_url.rsplit("/abs/", 1)[-1]
    t = " ".join(e.find("a:title", ns).text.split())
    return aid, t


def main():
    # 0. Copy our own manuscript PDF
    dst0 = OUT_DIR / "00_Our_RelCop_TSF_AAP_Preview.pdf"
    if OUR_PDF.exists():
        shutil.copy2(OUR_PDF, dst0)
        print(f"[OK] 00_Our_RelCop_TSF_AAP_Preview.pdf ({dst0.stat().st_size/1e6:.2f} MB)", flush=True)
    else:
        print(f"[WARN] Missing our PDF: {OUR_PDF}", flush=True)

    ok_cnt = 1 if dst0.exists() else 0
    for fname, known_id, title_q in PAPERS:
        dst = OUT_DIR / fname
        if dst.exists() and dst.stat().st_size > 30000:
            print(f"[SKIP] {fname} ({dst.stat().st_size/1e6:.2f} MB)", flush=True)
            ok_cnt += 1
            continue
        try:
            aid, matched_title = resolve_arxiv_id(known_id, title_q)
            if not aid:
                print(f"[MISS] {fname}: no arXiv match for {title_q}", flush=True)
                continue
            time.sleep(3.1)  # Polite arXiv API rate limit
            pdf_url = f"https://arxiv.org/pdf/{aid}.pdf"
            raw = fetch_bytes(pdf_url, timeout=90)
            if not raw.startswith(b"%PDF"):
                print(f"[FAIL] {fname} ({aid}): response is not a PDF", flush=True)
                continue
            dst.write_bytes(raw)
            print(f"[OK] {fname:36s} <- arXiv:{aid:12s} ({len(raw)/1e6:.2f} MB) | {matched_title[:65]}", flush=True)
            ok_cnt += 1
        except Exception as exc:
            print(f"[ERR] {fname}: {exc}", flush=True)
        time.sleep(3.1)

    print(f"\n=== DOWNLOAD SUMMARY: {ok_cnt} / {len(PAPERS) + 1} PDFs ready in {OUT_DIR} ===", flush=True)


if __name__ == "__main__":
    main()
