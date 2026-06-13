# Real-World Requirements for a CT Body-Composition Analysis Product as Regulated Clinical Decision Support

**Scope:** US + EU markets, intended use class = clinical decision support (regulated Software as a Medical Device).
**Audience:** founder/engineer taking this from a local research prototype to a market-ready, regulated product.
**Date:** June 2026. Regulatory items change frequently; re-verify dated guidance before relying on it.

---

## Bottom line up front

The moment this dashboard is marketed to *inform a clinician's diagnostic or therapeutic decision*, it stops being a research dashboard and becomes a **regulated medical device** in both markets. It analyzes image-derived data, so in the US it **cannot** use the non-device Clinical Decision Support carve-out, and in the EU it lands at **Class IIa or higher** under MDR Rule 11, which also makes it **high-risk under the EU AI Act**. That single fact reorders everything: clinical thresholds must be validated and version-controlled, the data layer must speak DICOM and protect PHI, and the company needs a quality system, security certifications, and clinical evidence before a hospital will buy.

The four requirement domains below, then a gap analysis against your current codebase and a phased roadmap.

---

## 1. Regulatory & privacy

### United States (FDA)

Image-analysis software is a device. Failing any one of the four Cures Act CDS criteria makes software a regulated device, and the FDA's final CDS guidance (Sept 2022) explicitly lists computer-aided detection/diagnosis and "medical images" as functions that fail Criterion 1 — so a tool that analyzes CT pixel data is a device, not exempt CDS. [Clinical Decision Support Software FAQs (FDA)](https://www.fda.gov/medical-devices/software-medical-device-samd/clinical-decision-support-software-frequently-asked-questions-faqs)

Expected pathway is **Class II, 510(k)** — not PMA. Quantitative radiological image-processing software is codified at **21 CFR 892.2050**; the AI product code **QIH** covers AI/non-adaptive-ML radiological image processing for non-cancer pathologies (and explicitly excludes continuously-learning algorithms). [Product Classification QIH (FDA)](https://www.accessdata.fda.gov/scripts/cdrh/cfdocs/cfPCD/classification.cfm?id=QIH) All radiology AI product codes are Class II, so the route is 510(k) where a predicate exists, **De Novo** where none does. [FDA Diagnostic Radiology Product Codes (Hardian Health)](https://www.hardianhealth.com/insights/fda-codes)

A real predicate already exists for body composition: **MEDICAL IP's DeepCatch** (whole-body CT body-composition quantification) was 510(k)-cleared as K223556 on 16 June 2023 under QIH / 892.2050. [DeepCatch K223556 (openFDA)](https://api.fda.gov/device/510k.json?search=device_name:DeepCatch&limit=5) Automated coronary calcium (Agatston) scoring software is likewise a well-populated Class II predicate space (AI versions under QIH, conventional under JAK). [FDA Diagnostic Radiology Product Codes (Hardian Health)](https://www.hardianhealth.com/insights/fda-codes)

Newer rule to watch: effective **13 June 2025**, the FDA codified a new generic type "radiological computer-assisted detection and diagnosis software" at **21 CFR 892.2090** (Class II, special controls), requiring standalone performance testing with diagnostic-accuracy measures (ROC, sensitivity/specificity, PPV/NPV) on a representative, subgroup-enriched test set, plus labeling of limitations and failure modes. [Federal Register 90 FR 24969](https://www.federalregister.gov/documents/2025/06/13/2025-10789/medical-devices-radiology-devices-classification-of-the-radiological-computer-assisted-detection-and)

AI/ML lifecycle. If you plan to retrain or update models post-clearance, file a **Predetermined Change Control Plan (PCCP)** with the submission — final guidance issued 4 Dec 2024 — describing the planned modifications, validation methodology, and impact assessment. [PCCP for AI-Enabled Device Software Functions (FDA)](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/marketing-submission-recommendations-predetermined-change-control-plan-artificial-intelligence) The Jan 2025 draft guidance on AI-enabled device software functions adds a total-product-lifecycle approach. [AI-Enabled Device Software Functions: Lifecycle Management (FDA, draft Jan 2025)](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/artificial-intelligence-enabled-device-software-functions-lifecycle-management-and-marketing)

Quality system. As of **2 Feb 2026**, 21 CFR Part 820 became the **Quality Management System Regulation (QMSR)**, incorporating **ISO 13485:2016** by reference — an ISO 13485-aligned QMS is now mandatory for device manufacturers. [QMSR FAQs (FDA)](https://www.fda.gov/medical-devices/quality-management-system-regulation-qmsr/quality-management-system-regulation-frequently-asked-questions)

### European Union (MDR + AI Act)

MDR up-classifies medical software. Under Regulation (EU) 2017/745, standalone medical-purpose software is a device, and **Rule 11** makes software that informs diagnostic/therapeutic decisions **Class IIa** by default — escalating to IIb or III by severity. The MDCG states this sub-rule is "generally applicable to all MDSW," so most decision-support software is **IIa or higher** and **cannot self-certify**. [MDCG 2019-11 §4.2](https://health.ec.europa.eu/system/files/2020-09/md_mdcg_2019_11_guidance_en_0.pdf) Only Class I devices may self-declare (MDR Art. 52), so a IIa+ SaMD needs **Notified Body conformity assessment + CE marking**. [Regulation (EU) 2017/745, Art. 52 (EUR-Lex)](https://eur-lex.europa.eu/eli/reg/2017/745/oj/eng) This is a deliberate jump from the old MDD, under which most standalone software self-certified as Class I.

EU AI Act stacks on top. Under Article 6(1), AI that is (or is a safety component of) an MDR device requiring third-party conformity assessment is **high-risk** — exactly the situation of a Class IIa+ AI SaMD. [AI Act Art. 6(1) (OJ text)](https://artificialintelligenceact.eu/article/6/) The Act does not replace MDR; it adds Chapter III obligations — risk management (Art. 9), data governance (Art. 10), technical documentation (Art. 11), logging (Art. 12), transparency (Art. 13), human oversight (Art. 14), accuracy/robustness/cybersecurity (Art. 15) — which can be integrated into a single Notified-Body assessment. [MDCG 2025-6 / AIB 2025-1 interplay guidance](https://health.ec.europa.eu/document/download/b78a17d7-e3cd-4943-851d-e02a2f22bbb4_en?filename=mdcg_2025-6_en.pdf) The medical-device route's obligations apply from **2 August 2027** (vs. the Act's general 2 Aug 2026 date). [AI Act Art. 113 (OJ text)](https://artificialintelligenceact.eu/article/113/)

Harmonized technical standards. Conformity is built on **IEC 62304** (software lifecycle; safety classes A/B/C, where B/C demand detailed architecture, unit verification, and full traceability — your tool is likely B or C), **ISO 13485** (QMS), **ISO 14971** (risk management, which *derives* the 62304 safety class), and **IEC 82304-1** (standalone health software). [IEC 62304 software safety classes (Greenlight Guru)](https://www.greenlight.guru/blog/iec-62304-software-safety-classes) MDR Art. 61/Annex XIV also require a documented **clinical evaluation** demonstrating conformity with the General Safety and Performance Requirements (Annex I). [Article 61 Clinical Evaluation (TÜV SÜD)](https://de-mdr-ivdr.tuvsud.com/Article-61-Clinical-evaluation.html)

### Privacy (both markets)

- **HIPAA (US):** de-identify PHI by one of two methods only — **Safe Harbor** (remove 18 identifier types + no actual knowledge of re-identifiability) or **Expert Determination** (qualified expert finds re-id risk "very small"), per 45 CFR 164.514. [HHS De-identification Guidance](https://www.hhs.gov/hipaa/for-professionals/special-topics/de-identification/index.html)
- **GDPR (EU):** CT-derived health data is special-category data, prohibited under Art. 9(1) unless an Art. 9(2) condition (e.g., 9(2)(h) healthcare provision) applies; large-scale clinical-AI processing will likely require a **Data Protection Impact Assessment** (Art. 35). [GDPR Art. 9](https://gdpr-info.eu/art-9-gdpr/) · [GDPR Art. 35](https://gdpr-info.eu/art-35-gdpr/)
- **DICOM de-identification:** apply **PS3.15 Annex E** confidentiality profiles to scrub header PHI; burned-in pixel PHI is a *separate* problem needing the Clean Pixel Data option (less relevant for CT, critical for ultrasound). [DICOM PS3.15 Annex E](https://dicom.nema.org/medical/dicom/current/output/chtml/part15/sect_E.3.html)

---

## 2. Clinical validation

Your dashboard hard-codes clinical thresholds. To be credible (and to pass FDA standalone-performance and MDR clinical-evaluation requirements), each threshold must cite a validated source, state its population, and be version-controlled. Validated reference values:

| Measure | Validated threshold | Population / source |
|---|---|---|
| L3 skeletal muscle index (sarcopenia) | Men BMI<25: **<43 cm²/m²**; men BMI≥25: **<53**; women: **<41** | Cancer (lung/GI). Martin 2013, JCO |
| L3 SMI (obese cancer) | Men **<52.4**, women **<38.5 cm²/m²** *(low confidence on exact figures)* | Obese cancer. Prado 2008, Lancet Oncol |
| Myosteatosis (muscle attenuation) | **<41 HU** (BMI<25); **<33 HU** (BMI≥25) | Cancer. Martin 2013, JCO |
| Muscle segmentation window | **−29 to +150 HU** | L3 single-slice method (Mourtzakis 2008) |
| Hepatic steatosis (non-contrast CT) | Liver **≤40 HU** = ≥moderate steatosis; liver−spleen ≤ −2 to −5 HU; liver/spleen <1.0 | Pickhardt/Boyce 2010; RadioGraphics 2024 |
| Coronary calcium (Agatston) | Plaque **≥130 HU**, density factor 1–4 × area; tiers **0 / 1–100 / 101–400 / >400** | Agatston 1990, JACC; RSNA 2021 |
| CAC percentile reference | Age/sex/race percentiles | MESA reference population |
| VAT area risk | **No universal cutoff**; ~115–142 cm² (cardiometabolic) — sex/ethnicity/level-specific | Crit Rev Oncol Hematol 2023 |
| HU calibration anchors | Water = **0 HU**, air = **−1000 HU**; QCT needs a hydroxyapatite phantom | QCT methodology |

Sources: [Martin 2013, JCO](https://ascopubs.org/doi/10.1200/JCO.2012.45.2722) · [Prado 2008, Lancet Oncol](https://pubmed.ncbi.nlm.nih.gov/18539529/) · [Mourtzakis 2008](https://pubmed.ncbi.nlm.nih.gov/19011281/) · [Pickhardt/Boyce 2010, AJR](https://www.ajronline.org/doi/10.2214/AJR.09.2590) · [CT hepatic steatosis meta-analysis, Radiology 2024](https://pubs.rsna.org/doi/full/10.1148/radiol.241171) · [Agatston 1990 method](https://www.jacc.org/doi/10.1016/j.jcmg.2021.11.004) · [MESA CAC reference](https://mesa-nhlbi.org/researchers/tools/cac-score-reference-values) · [VAT thresholds review 2023](https://www.sciencedirect.com/science/article/abs/pii/S1094695023000379)

**Three validation caveats that directly affect your product:**

1. **Population specificity.** The Prado/Martin sarcopenia and myosteatosis cutoffs were derived in **cancer cohorts** and are not automatically valid in general or non-oncology populations. EWGSOP2 cutoffs (grip strength <27/<16 kg; ASMI <7.0/<6.0 kg/m²) are **DXA/functional, not CT** and are not interchangeable. [EWGSOP2, Age Ageing 2019](https://www.esceo.org/sites/esceo/files/pdf/2019%20Age%20Ageing%20EWGSOP2.pdf)
2. **Contrast phase.** HU-based cutoffs (muscle, liver) were validated on specific non-contrast/contrast protocols; contrast shifts attenuation and can flip a classification. Liver steatosis thresholds (40–48 HU) apply to **non-contrast CT only**.
3. **Reproducibility / segmentation accuracy.** Regulators expect quantified agreement. DL body-composition segmentation typically reaches **Dice ~0.93–0.98 (muscle, VAT)** and **~0.85–0.97 (SAT)** vs. manual reference, with an informal acceptance convention of **Dice ≥0.90** (not a codified standard). CAC interscan reproducibility is notably poor (~15–41% Agatston variability) due to the fixed 130-HU threshold. [DL L3 segmentation validation, medRxiv 2023](https://www.medrxiv.org/content/10.1101/2023.04.23.23288981v1) · [CAC reproducibility, JACC Cardiovasc Imaging 2021](https://pubmed.ncbi.nlm.nih.gov/34261083/)

---

## 3. Data & technical standards

A clinical product must ingest and emit standards-based imaging objects, not CSV.

- **Ingest/store:** DICOM (PS3.10) is the foundational imaging format. [DICOM PS3.10](https://dicom.nema.org/medical/dicom/current/output/chtml/part01/sect_6.10.html)
- **Emit segmentations:** the **DICOM Segmentation (SEG)** object (Supplement 111) stores per-pixel tissue classifications referenced to the source CT. [DICOM SEG IOD A.51](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_A.51.html)
- **Emit measurements:** **DICOM SR template TID 1500** ("Measurement Report") is the standard for quantitative measurements tied to ROIs/segmentations; **Parametric Maps** (Sup 172) store per-pixel derived values. [DICOM SR TID 1500](https://dicom.nema.org/medical/dicom/current/output/chtml/part21/sect_a.7.2.html)
- **Push results into clinical systems:** the **IHE Radiology AI Results (AIR)** profile standardizes DICOM-based storage/display of AI outputs (findings, measurements, segmentations, parametric maps) across PACS and workstations. [IHE AI Results profile](https://wiki.ihe.net/index.php/AI_Results)
- **Surface into the EHR:** **HL7 FHIR R5** via `ImagingStudy` + `DiagnosticReport` + `Observation` (+ `ImagingSelection` to point at the exact evidence). [FHIR R5 ImagingStudy](https://www.hl7.org/fhir/imagingstudy.html)
- **Governance/traceability:** secure, computer-generated, time-stamped **audit trails** (record creation/modification/deletion) and **model/version traceability** (which model version + inputs produced each result) — required for reproducibility and mapping onto ISO 13485 record control and 21 CFR Part 11. [21 CFR Part 11 audit trails (eCFR)](https://www.ecfr.gov/current/title-21/chapter-I/subchapter-A/part-11)

A practical end-to-end stack: ingest DICOM CT → de-identify via PS3.15 Annex E → segment → emit DICOM SEG + SR TID 1500 → distribute via IHE AIR into PACS/VNA → surface into the EHR via FHIR DiagnosticReport/Observation.

---

## 4. Commercial / buyer & clinical-trial requirements

FDA/CE clearance is necessary but **not sufficient** to sell. Buyers add their own gates.

- **SOC 2 Type II** (AICPA Trust Services Criteria — Security, Availability, Processing Integrity, Confidentiality, Privacy). Type II tests *operating effectiveness over 6–12 months*, which is why enterprise health buyers require it rather than HIPAA self-attestation. [AICPA SOC 2](https://us.aicpa.org/interestareas/frc/assuranceadvisoryservices/aicpasoc2report)
- **HITRUST CSF** certification (harmonizes HIPAA + NIST + ISO into one certifiable framework; tiered e1/i1/r2) is widely required of healthcare vendors in due diligence. [HITRUST CSF](https://hitrustalliance.net/hitrust-framework)
- **HIPAA Business Associate Agreement (BAA):** if your software creates/receives/maintains/transmits PHI on a covered entity's behalf — even encrypted, even if you can't view it — you are a business associate and **must** sign a BAA; operating without one is itself a violation. [HHS HIPAA & Cloud Computing](https://www.hhs.gov/hipaa/for-professionals/special-topics/health-information-technology/cloud-computing/index.html)
- **Clinical evidence for procurement:** US hospitals route purchases through a **Value Analysis Committee** that weighs peer-reviewed evidence against cost; reliance on a single or vendor-sponsored study is a common rejection reason. Plan published, independent validation. [Value Analysis Committee (Value in Health)](https://www.valueinhealthjournal.com/article/S1098-3015(15)00349-6/fulltext)
- **EHR/PACS integration:** expected via DICOM, HL7 v2, FHIR/SMART on FHIR, and IHE; Epic (Showroom, formerly App Orchard) and Oracle Cerner (CODE) require privacy/security/API-conformance review to list. [Integrating AI in the Radiology Workflow (RSNA)](https://pubs.rsna.org/doi/full/10.1148/radiol.232653)
- **Clinical-trial / pharma use:** **21 CFR Part 11** for electronic records/signatures (validation, time-stamped audit trails, access/authority controls, signature-record linkage). [21 CFR Part 11 (eCFR)](https://www.ecfr.gov/current/title-21/chapter-I/subchapter-A/part-11) For body composition as a trial *endpoint*, the **FDA Biomarker Qualification Program** qualifies the biomarker (not your tool) for a context of use, and **RSNA QIBA Profiles** provide the imaging-biomarker standardization framework — note there is currently **no dedicated QIBA Profile for body composition**, so you'd follow QIBA's methodology rather than conform to an existing profile. [FDA Biomarker Qualification](https://www.fda.gov/drugs/biomarker-qualification-program/about-biomarkers-and-qualification) · [QIBA Profiles (RSNA)](https://qibawiki.rsna.org/index.php?title=What_Are_Profiles_and_Protocols%3F)

---

## 5. Gap analysis — your current prototype vs. these requirements

Mapping the requirements onto the codebase reviewed earlier:

| Area | Current state | Gap to clinical/market grade |
|---|---|---|
| Use class | Research dashboard, informal | Defining a clinical intended-use makes it a regulated device (FDA 510(k); EU Class IIa+ & AI-Act high-risk) |
| Data input | CSV (DAFS Publish export) | Needs DICOM ingest + DICOM SEG/SR output + PS3.15 de-identification |
| Thresholds | Hard-coded (e.g., myosteatosis `<41 HU`; liver `<50 HU`; Agatston tiers) | Myosteatosis missing the `<33 HU` BMI≥25 arm; **liver `<50` is too lenient — literature is ≤40 HU**; all need cited, population-tagged, version-controlled provenance; cancer-cohort cutoffs shouldn't be applied to general populations |
| VAT/SAT logic | "VAT/SAT >0.5 = elevated" note | No standardized VAT cutoff exists; present as descriptive, not a risk flag |
| ML | Unvalidated, leakage-prone, p≫n | Standalone performance testing (ROC/sens/spec on representative, subgroup-enriched data) required for clearance |
| LLM assistant | Local model giving clinical info | An unvalidated LLM emitting clinical guidance is a regulatory and safety liability; constrain to non-diagnostic info, validate, and log |
| Security/privacy | Single-file DuckDB, no auth/encryption/audit | Needs access control, encryption, audit trails, BAA-ready hosting; gates SOC 2 / HITRUST / HIPAA |
| Reproducibility | No model versioning or run log | Needs model/version traceability + audit trail (Part 11, ISO 13485) |
| QMS / evidence | None | ISO 13485 QMS (QMSR mandatory Feb 2026), IEC 62304 lifecycle, ISO 14971 risk file, peer-reviewed validation |

---

## 6. Phased roadmap

**Phase 0 — Decide intended use (do this first).** "Non-diagnostic research/analytics tool" vs. "clinical decision support" determines whether *any* of the regulatory burden applies. Everything below assumes you commit to the clinical path.

**Phase 1 — De-risk the data and science (no regulator needed yet).**
DICOM ingest + PS3.15 de-identification; replace hard-coded thresholds with a cited, population-tagged, versioned reference table; fix the ML (leak-free pipeline, honest cross-validated metrics, feature selection); constrain/validate or sandbox the LLM; add audit logging and model versioning. This also makes the tool publishable for the validation studies you'll need.

**Phase 2 — Build the quality and evidence base.**
Stand up an ISO 13485 QMS, an ISO 14971 risk file, and IEC 62304 lifecycle documentation; run prospective/retrospective **validation studies** (agreement vs. reference standard, Dice, reproducibility) and aim for peer-reviewed publication; implement DICOM SEG/SR output + FHIR results.

**Phase 3 — Regulatory submission.**
US: 510(k) under QIH/892.2050 using DeepCatch (K223556) or a CAC tool as predicate, with a PCCP if models will update. EU: Notified-Body conformity assessment for MDR Class IIa+ CE marking, integrated with EU AI Act Chapter III obligations.

**Phase 4 — Commercial readiness.**
SOC 2 Type II and/or HITRUST certification; BAA-ready cloud; EHR/PACS integration (Epic/Cerner + IHE AIR); a clinical-evidence package for hospital Value Analysis Committees. For pharma/trial sales, add 21 CFR Part 11 controls and pursue biomarker qualification / QIBA-aligned methodology.

---

## Confidence notes

Primary-source, high-confidence: FDA CDS/CADe device status, 892.2050/QIH and 892.2090, DeepCatch predicate, PCCP and QMSR dates; MDR Rule 11 / Class IIa+ and AI-Act high-risk status and the 2 Aug 2027 date; the Martin 2013 and Agatston thresholds; HIPAA two-method de-id; DICOM SEG/SR/PS3.15; FHIR R5 resources; HHS BAA rules; 21 CFR Part 11; FDA Biomarker Qualification.

Lower-confidence (flagged inline): exact Prado SMI cutoffs and Boyce liver−spleen offsets; specific VAT risk thresholds (genuinely non-standardized); the Dice ≥0.90 convention; Epic Showroom tier details; and the absence of a dedicated body-composition QIBA Profile (verify directly with QIBA before relying on it).

---

## Sources

Regulatory (US): [FDA CDS Software FAQs](https://www.fda.gov/medical-devices/software-medical-device-samd/clinical-decision-support-software-frequently-asked-questions-faqs) · [Product Classification QIH](https://www.accessdata.fda.gov/scripts/cdrh/cfdocs/cfPCD/classification.cfm?id=QIH) · [Federal Register 90 FR 24969 (892.2090)](https://www.federalregister.gov/documents/2025/06/13/2025-10789/medical-devices-radiology-devices-classification-of-the-radiological-computer-assisted-detection-and) · [DeepCatch K223556 (openFDA)](https://api.fda.gov/device/510k.json?search=device_name:DeepCatch&limit=5) · [PCCP guidance](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/marketing-submission-recommendations-predetermined-change-control-plan-artificial-intelligence) · [AI-Enabled Device Software Functions draft guidance](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/artificial-intelligence-enabled-device-software-functions-lifecycle-management-and-marketing) · [QMSR FAQs](https://www.fda.gov/medical-devices/quality-management-system-regulation-qmsr/quality-management-system-regulation-frequently-asked-questions) · [FDA Diagnostic Radiology Product Codes (Hardian)](https://www.hardianhealth.com/insights/fda-codes)

Regulatory (EU): [MDR Regulation (EU) 2017/745 (EUR-Lex)](https://eur-lex.europa.eu/eli/reg/2017/745/oj/eng) · [MDCG 2019-11](https://health.ec.europa.eu/system/files/2020-09/md_mdcg_2019_11_guidance_en_0.pdf) · [EU AI Act Art. 6](https://artificialintelligenceact.eu/article/6/) · [AI Act Art. 113 (timeline)](https://artificialintelligenceact.eu/article/113/) · [MDCG 2025-6 (MDR/AI-Act interplay)](https://health.ec.europa.eu/document/download/b78a17d7-e3cd-4943-851d-e02a2f22bbb4_en?filename=mdcg_2025-6_en.pdf) · [IEC 62304 safety classes](https://www.greenlight.guru/blog/iec-62304-software-safety-classes) · [MDR Art. 61 clinical evaluation](https://de-mdr-ivdr.tuvsud.com/Article-61-Clinical-evaluation.html)

Privacy: [HHS De-identification Guidance](https://www.hhs.gov/hipaa/for-professionals/special-topics/de-identification/index.html) · [GDPR Art. 9](https://gdpr-info.eu/art-9-gdpr/) · [GDPR Art. 35](https://gdpr-info.eu/art-35-gdpr/) · [DICOM PS3.15 Annex E](https://dicom.nema.org/medical/dicom/current/output/chtml/part15/sect_E.3.html)

Clinical validation: [Martin 2013, JCO](https://ascopubs.org/doi/10.1200/JCO.2012.45.2722) · [Prado 2008, Lancet Oncol](https://pubmed.ncbi.nlm.nih.gov/18539529/) · [Mourtzakis 2008](https://pubmed.ncbi.nlm.nih.gov/19011281/) · [Pickhardt/Boyce 2010, AJR](https://www.ajronline.org/doi/10.2214/AJR.09.2590) · [CT hepatic steatosis meta-analysis, Radiology 2024](https://pubs.rsna.org/doi/full/10.1148/radiol.241171) · [Agatston 1990 method](https://www.jacc.org/doi/10.1016/j.jcmg.2021.11.004) · [MESA CAC reference](https://mesa-nhlbi.org/researchers/tools/cac-score-reference-values) · [EWGSOP2 2019](https://www.esceo.org/sites/esceo/files/pdf/2019%20Age%20Ageing%20EWGSOP2.pdf) · [DL L3 segmentation validation, medRxiv 2023](https://www.medrxiv.org/content/10.1101/2023.04.23.23288981v1) · [CAC reproducibility, JACC CI 2021](https://pubmed.ncbi.nlm.nih.gov/34261083/) · [VAT thresholds review 2023](https://www.sciencedirect.com/science/article/abs/pii/S1094695023000379)

Data standards: [DICOM PS3.10](https://dicom.nema.org/medical/dicom/current/output/chtml/part01/sect_6.10.html) · [DICOM SEG IOD](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_A.51.html) · [DICOM SR TID 1500](https://dicom.nema.org/medical/dicom/current/output/chtml/part21/sect_a.7.2.html) · [DICOM Parametric Map](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_A.75.html) · [IHE AI Results profile](https://wiki.ihe.net/index.php/AI_Results) · [FHIR R5 ImagingStudy](https://www.hl7.org/fhir/imagingstudy.html)

Commercial/trial: [AICPA SOC 2](https://us.aicpa.org/interestareas/frc/assuranceadvisoryservices/aicpasoc2report) · [HITRUST CSF](https://hitrustalliance.net/hitrust-framework) · [HHS HIPAA & Cloud Computing (BAA)](https://www.hhs.gov/hipaa/for-professionals/special-topics/health-information-technology/cloud-computing/index.html) · [Value Analysis Committee (Value in Health)](https://www.valueinhealthjournal.com/article/S1098-3015(15)00349-6/fulltext) · [Integrating AI in Radiology Workflow (RSNA)](https://pubs.rsna.org/doi/full/10.1148/radiol.232653) · [21 CFR Part 11 (eCFR)](https://www.ecfr.gov/current/title-21/chapter-I/subchapter-A/part-11) · [FDA Biomarker Qualification](https://www.fda.gov/drugs/biomarker-qualification-program/about-biomarkers-and-qualification) · [QIBA Profiles (RSNA)](https://qibawiki.rsna.org/index.php?title=What_Are_Profiles_and_Protocols%3F)
