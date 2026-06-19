# Learning Analytics for Early Intervention
### Synthetic Dataset — Data Science Course, Individual Assignment

This repository contains the **synthetic (simulated) dataset** used in the assignment *"Learning Analytics for Early Intervention: Identifying At-Risk Students Before the Final Examination."*

No real student data is used. All records were generated programmatically to model realistic learning-analytics patterns for educational purposes only.

---

## Why synthetic data?

No raw course dataset was provided for this assignment. The lecturer confirmed that a **simulated / synthetic dataset is permitted** for this task. To make the simulation realistic and defensible, the variable structure (attendance, VLE/LMS activity, assessment scores, forum interaction) is modelled on the publicly available **Open University Learning Analytics Dataset (OULAD)**, a real, peer-reviewed learning analytics dataset widely used in academic research:

> Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). Open University Learning Analytics Dataset. *Scientific Data*, 4, 170171. https://doi.org/10.1038/sdata.2017.171
> Dataset available at: https://analyse.kmi.open.ac.uk/open_dataset

This project does **not** reuse any OULAD records — it only borrows the *type* of indicators (attendance/VLE clicks, assessment submission behaviour, forum activity) that are known to be meaningful in real learning analytics research, then generates new, fictitious values for a simulated Data Science course.

---

## Dataset overview

- **120 simulated students**, across **4 completed semesters**
- All Student IDs are anonymised placeholders (e.g., `STU001`)
- Indicators are split into two groups to avoid data leakage:
  - **Early indicators (Week 1–7 only):** Attendance rate, LMS views, quiz attempts, forum interactions, draft submission
  - **Validation outcomes (NOT used as prediction inputs):** Final mark (%), Final outcome (Distinction / Credit / Pass / Fail)
- An `Early_Risk_Flag` is derived purely from Week 1–7 behavioural indicators, before final outcomes are known — this mirrors how a lecturer would use the data in real time, before the final exam.

## Files in this repository

| File | Description | Used for |
|---|---|---|
| `data/main_simulated_student_dataset.csv` | Main student-level dataset (120 rows) | Source for all 4 charts |
| `data/ppt_heatmap_source_data.csv` | Weekly engagement indicators (Week 1–14) | Engagement Risk Heatmap |
| `data/ppt_boxplot_source_data.csv` | Final marks by engagement group | Box Plot of Final Marks |
| `data/ppt_sankey_source_data.csv` | Profile → Engagement → Outcome flow counts | Student Journey Sankey Map |
| `data/ppt_network_nodes.csv` | Student discussion-network nodes and roles | LMS Discussion Network Graph |
| `data/ppt_network_edges.csv` | Student discussion-network connections | LMS Discussion Network Graph |
| `generate_learning_analytics_outputs.py` | Script used to generate the synthetic dataset and chart visuals | Reproducibility |

## Key terms

- **Engagement Group:** `Consistent`, `Recovering`, `Cramming`, `Silent` — behavioural patterns derived from Week 1–7 indicators
- **Profile Band:** `Strong / Moderate / Weak Foundation` — simulated prior-academic-background tier
- **Early_Risk_Flag:** Yes/No flag derived only from Week 1–7 indicators (no data leakage from final marks)
- **Final_Outcome:** `Distinction / Credit / Pass / Fail` — used only to validate whether the early signals were meaningful

## Assumptions

- This is a fully synthetic dataset; no real student records are included or referenced.
- `Final_Mark_Percent` and `Final_Outcome` are validation outcomes only, never used as inputs to the early-warning flag.
- The dataset is intended solely to support a classroom learning-analytics exercise on early intervention strategy.

## License / Use

Created for academic assignment purposes (Data Science course, Learning Analytics module). Free to reference for educational, non-commercial purposes.
