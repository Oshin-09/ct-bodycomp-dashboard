# Open-Source Data + Canada Positioning for the CT Body-Composition Dashboard

**Two goals, one move.** You want (1) open data to make the dashboard adaptable beyond your single 105-scan DAFS export, and (2) to use the project as leverage for a job in Canada. The highest-value action serves both: build a small **pipeline that turns public CT scans into your `slab;tissue;metric` schema** using open-source segmentation tools. That makes the dashboard data-agnostic, and it closes the #1 credibility gap for imaging roles — right now you consume DAFS *outputs* but never touch DICOM or pixels.

*Research current as of June 2026. Verify licenses before any commercial use; for a personal portfolio/job hunt, the "non-commercial" flags below do not restrict you.*

---

## 1. The pipeline (do this first)

```
Public CT (DICOM/NIfTI)
   → TotalSegmentator  "total" task   → per-vertebra masks C1–L5 (the SLAB axis) + organ masks
   → TotalSegmentator  "tissue_types" → skeletal muscle / VAT / SAT / IMAT  (the TISSUE axis)   [non-commercial task]
   → Comp2Comp                        → L3/T12–L5 muscle+VAT+SAT area & HU, + aortic-calcium Agatston/volume/HU
   → pyradiomics / --statistics       → volume_cm3, HU_mean/std/min/max, cross_sectional_area_cm2 (the METRIC axis)
   → thin pivot script                → columns named  slab;tissue;metric   → your dashboard's DuckDB ingest
```

This regenerates your dashboard's exact column schema on *any* public scan. Comp2Comp is the fastest path because it's DICOM-native, Apache-2.0, and its CSV outputs (per-level muscle/VAT/SAT + Agatston) already line up with your metrics. [Comp2Comp (Stanford MIMI)](https://github.com/StanfordMIMI/Comp2Comp) · [TotalSegmentator](https://github.com/wasserth/TotalSegmentator)

---

## 2. Recommended starter datasets

| Dataset | Modality | # scans | Annotations | License | Link |
|---|---|---|---|---|---|
| **TotalSegmentator v2** ⭐ | CT | 1,228 | 117 structures incl. C1–L5 vertebrae, organs, aorta, bones | **CC BY 4.0** (commercial OK) | [Zenodo 10047292](https://zenodo.org/records/10047292) |
| **SAROS** ⭐ | CT | 900 series / 882 pts | Body-composition labels: muscle, subcutaneous fat, abdominal/thoracic cavity, bones (purpose-built for body comp) | Segmentations **CC BY 4.0**; some source DICOMs CC BY-NC / TCIA-Restricted | [TCIA SAROS](https://wiki.cancerimagingarchive.net/pages/viewpage.action?pageId=157287899) · [paper](https://www.nature.com/articles/s41597-024-03337-6) |
| **VerSe 2019/2020** ⭐ | CT | 374 scans / 4,505 vertebrae | Vertebra segmentation + labelling **C1–L6** (matches your vertebral-level features) | **CC BY-SA 4.0** | [GitHub anjany/verse](https://github.com/anjany/verse) |
| AMOS22 | CT+MRI | 500 CT + 100 MRI | 15 abdominal organs | research (verify) | [amos22.grand-challenge.org](https://amos22.grand-challenge.org) |
| AbdomenCT-1K | CT | 1,112 | liver, kidney, spleen, pancreas | research-only (likely) | [GitHub AbdomenCT-1K](https://github.com/JunMa11/AbdomenCT-1K) |
| CT-ORG | CT/PET-CT | 140 | lung, bones, liver, kidney, bladder | TCIA policy | [TCIA CT-ORG](https://www.cancerimagingarchive.net/collection/ct-org/) |
| CTSpine1K | CT | 1,005 / >11k vertebrae | spine C1–L6 | CC BY-NC-SA (verify) | [GitHub CTSpine1K](https://github.com/MIRACLE-Center/CTSpine1K) |
| AutoPET | whole-body PET/CT | 1,014 | tumor lesions (not body comp) — useful CT input only | TCIA | [TCIA FDG-PET-CT-Lesions](https://www.cancerimagingarchive.net/collection/fdg-pet-ct-lesions/) |

**Start with the three starred.** TotalSegmentator v2 gives you slab + tissue axes already labeled and is fully commercial-friendly; SAROS is the only dataset purpose-built for CT body composition (use it to validate muscle/fat); VerSe is clean ground truth for the vertebral-level features.

There is **no large dedicated public "L3 muscle-area" dataset** — the practical path is to run Comp2Comp on the abdominal datasets above and extract L3 yourself (which is also the better portfolio story).

---

## 3. Open-source tools

| Tool | Outputs | License | Link |
|---|---|---|---|
| **Comp2Comp** ⭐ | DICOM-native: T12–L5 muscle/VAT/SAT area & HU; aortic calcium Agatston + volume_cm3 + HU; liver/spleen/pancreas; writes CSV to `./metrics/` | **Apache-2.0** | [GitHub](https://github.com/StanfordMIMI/Comp2Comp) |
| **TotalSegmentator** | 117 CT structure masks; `--statistics` → volume + mean HU per class; `--radiomics` for more | core `total` **Apache-2.0**; **`tissue_types` (muscle/VAT/SAT/IMAT) is NON-COMMERCIAL** | [GitHub](https://github.com/wasserth/TotalSegmentator) |
| **pyradiomics** | first-order HU stats (mean/median/std/min/max), shape (volume, area) from any image+mask | BSD-3 | PyPI `pyradiomics` |

**Commercial caveat (matters only if you sell it):** TotalSegmentator's muscle/VAT/SAT/IMAT task is non-commercial — exactly the tissues a product would sell. For a commercializable build, compute fat/muscle from the Apache-licensed `total` masks via HU thresholding + pyradiomics, or license the task. For a portfolio, use it freely.

---

## 4. Canada positioning

### Organizations to target (verified June 2026)

| Organization | Location | Why it's relevant | Link |
|---|---|---|---|
| **Voronoi Health Analytics** ⭐ | Vancouver, BC | Makes DAFS — *the exact software your data comes from*. Your single strongest lead: you already know their domain, output format, and clinical use. Active, 11–50 staff. | [Crunchbase](https://www.crunchbase.com/organization/voronoi-health-analytics) · [site](https://www.voronoihealthanalytics.com) |
| 16 Bit | Toronto, ON | Opportunistic imaging AI (osteoporosis from routine X-rays), deployed at UHN — conceptually adjacent to opportunistic body-comp CT | [UHN eval](https://www.canhealth.com/2025/08/06/16-bit-evaluates-its-osteoporosis-system-at-uhn/) |
| PocketHealth | Toronto, ON | Cloud medical-image sharing; heavy DICOM engineering; 700+ sites | [raise](https://www.theglobeandmail.com/business/article-torontos-pockethealth-raises-45-million-to-expand-digital-medical/) |
| Synaptive Medical | Toronto, ON | Imaging + surgical navigation device company | [site](https://www.synaptivemedical.com/) |
| UHN — Techna Institute | Toronto, ON | Major imaging-research + clinical-AI deployment engine | [UHN Research](https://www.uhnresearch.ca/news/canadas-research-leaders-uhn) |
| Sunnybrook Research Institute | Toronto, ON | Imaging research powerhouse (MRI/US/oncology imaging) | (verify current PIs) |
| Sinai Health — LTRI | Toronto, ON | Top biomedical/health-informatics institute | [LTRI](https://www.lunenfeld.ca/?page=about-us) |
| BC Cancer Research Institute | Vancouver, BC | Oncology + PET/CT imaging; co-located with Voronoi; matches your oncology body-comp angle | [BC Cancer imaging](https://www.bccancer.bc.ca/health-professionals/clinical-resources/molecular-imaging-therapy) |
| Vector Institute / Mila / Amii | Toronto / Montreal / Edmonton | National AI institutes with health-AI programs; research-data-scientist roles | [Vector Smart Health](https://vectorinstitute.ai/vector-institute-introduces-a-smart-health-initiative-to-drive-innovation-in-healthcare/) · [Mila Health](https://mila.quebec/en/research/strategic-priorities/ai-and-health) · [Amii Health Lab](https://www.amii.ca/updates-insights/amii-launches-10m-health-innovation-lab) |

### Where the project fits today

Strong, immediate fit: **health data analyst** and **clinical research data scientist** (end-to-end dashboard, cohort stats, clinical thresholds are a direct match). Credible *entry* into **medical-imaging data scientist / healthcare ML engineer** once you close the gaps. Not yet a radiomics-scientist portfolio without raw-image feature work. Employers consistently ask for Python, PyTorch/TensorFlow, and **DICOM** literacy. [medical imaging scientist jobs CA (Glassdoor)](https://www.glassdoor.ca/Job/canada-medical-imaging-scientist-jobs-SRCH_IL.0,6_IN3_KO7,32.htm)

### Gaps to close (and the pipeline closes the biggest one)

1. **No DICOM / pixel work** → the pipeline in §1 fixes this directly; it's the highest-leverage addition.
2. **Single-dataset prototype** → run on a second public cohort (TotalSegmentator/SAROS) to prove generalization.
3. **Unvalidated, leakage-prone ML** → leak-free pipeline, honest cross-validated metrics + baseline (already started in our earlier code fixes).
4. **Reproducibility** → README, pinned env, seeds, one-command rebuild.
5. **Regulatory awareness** → one line that you understand the SaMD / Health Canada reality and don't claim diagnostic use (see the companion regulatory roadmap doc) signals maturity.

### Market context (directional, CAD/yr — aggregator estimates, not guarantees)

ML Engineer Canada-wide ~\$134–139K [Indeed](https://ca.indeed.com/career/machine-learning-engineer/salaries); DS/ML combined ~\$109K (\$83–150K IQR) [Glassdoor](https://www.glassdoor.ca/Salaries/data-scientist-and-machine-learning-engineer-salary-SRCH_KO0,44.htm); Vancouver ML ~\$129–153K [Glassdoor](https://www.glassdoor.ca/Salaries/vancouver-bc-machine-learning-engineer-salary-SRCH_IL.0,12_IM972_KO13,38.htm). Hiring hubs: Toronto (deepest by volume), Montreal (research), Vancouver (Voronoi + BC Cancer), Waterloo. Hospital/institute roles often pay below private ML-engineer ranges. [tech jobs in Canada 2026](https://www.staffingjournal.ca/the-state-of-tech-jobs-in-canada-in-2026/)

---

## 5. A 4-step plan to turn this into job leverage

1. **Build the pipeline** (§1) on TotalSegmentator v2 + Comp2Comp → ingest a second public cohort into the dashboard. Now it's "I built an end-to-end DICOM → segmentation → body-composition analytics platform," not "I made a dashboard for one CSV."
2. **Make the ML honest** — leak-free pipeline, cross-validated metrics, baseline comparison, and a written "what 105 patients can/can't support" note. Reviewers trust honesty over inflated scores.
3. **Polish the repo for skimming** — README with a screenshot/GIF, pinned `requirements.txt`, seeds, one-command run, and a short "clinical thresholds + sources" section (cite Martin 2013, Agatston, etc.).
4. **Target Voronoi first**, then the Toronto cluster. Lead with the imaging-domain + clinical-threshold story for imaging employers; lead with end-to-end pipeline + deployment + LLM for general data teams.

---

## Sources

Datasets/tools: [TotalSegmentator v2 (Zenodo)](https://zenodo.org/records/10047292) · [TotalSegmentator tool](https://github.com/wasserth/TotalSegmentator) · [SAROS (TCIA)](https://wiki.cancerimagingarchive.net/pages/viewpage.action?pageId=157287899) · [SAROS paper](https://www.nature.com/articles/s41597-024-03337-6) · [VerSe](https://github.com/anjany/verse) · [AMOS22](https://amos22.grand-challenge.org) · [AbdomenCT-1K](https://github.com/JunMa11/AbdomenCT-1K) · [CT-ORG](https://www.cancerimagingarchive.net/collection/ct-org/) · [CTSpine1K](https://github.com/MIRACLE-Center/CTSpine1K) · [AutoPET](https://www.cancerimagingarchive.net/collection/fdg-pet-ct-lesions/) · [Comp2Comp](https://github.com/StanfordMIMI/Comp2Comp) · [Comp2Comp paper](https://arxiv.org/abs/2302.06568)

Canada: [Voronoi (Crunchbase)](https://www.crunchbase.com/organization/voronoi-health-analytics) · [16 Bit @ UHN](https://www.canhealth.com/2025/08/06/16-bit-evaluates-its-osteoporosis-system-at-uhn/) · [PocketHealth](https://www.theglobeandmail.com/business/article-torontos-pockethealth-raises-45-million-to-expand-digital-medical/) · [Vector Smart Health](https://vectorinstitute.ai/vector-institute-introduces-a-smart-health-initiative-to-drive-innovation-in-healthcare/) · [Mila Health](https://mila.quebec/en/research/strategic-priorities/ai-and-health) · [Amii Health Lab](https://www.amii.ca/updates-insights/amii-launches-10m-health-innovation-lab) · [Indeed ML salary](https://ca.indeed.com/career/machine-learning-engineer/salaries) · [Glassdoor DS/ML salary](https://www.glassdoor.ca/Salaries/data-scientist-and-machine-learning-engineer-salary-SRCH_KO0,44.htm) · [Canada tech jobs 2026](https://www.staffingjournal.ca/the-state-of-tech-jobs-in-canada-in-2026/)
