# Data attribution and third-party notice

The **MIT-BIH Arrhythmia Database, version 1.0.0** is used under the
**Open Data Commons Attribution License v1.0 (ODC-By 1.0)**. The database is
not redistributed in this repository; `python -m ecg_arrhythmia download`
retrieves the 144 core WFDB files from PhysioNet mirrors and verifies them
against the SHA-256 manifest in `manifests/mitdb_sha256.txt`.

Please cite the dataset and PhysioNet when using the data:

- Moody, G. B., & Mark, R. G. (2005). *MIT-BIH Arrhythmia Database*
  (version 1.0.0) [Data set]. PhysioNet. RRID:SCR_007345.
  https://doi.org/10.13026/C2F305
- Moody, G. B., & Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia
  Database. *IEEE Engineering in Medicine and Biology Magazine, 20*(3), 45–50.
  https://doi.org/10.1109/51.932724
- Goldberger, A. L., et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet:
  Components of a new research resource for complex physiologic signals.
  *Circulation, 101*(23), e215–e220.
  https://doi.org/10.1161/01.CIR.101.23.e215

PhysioNet project page: https://physionet.org/content/mitdb/1.0.0/

The source code, figures, and narrative documents created for this project
are released under the MIT License (`LICENSE`). The dataset retains its own
license and attribution requirements.

## Software

The implementation uses NumPy, SciPy, pandas, Matplotlib, scikit-learn, WFDB,
and Requests. Their licenses and citation information are available from the
respective projects. This is an academic course project and is **not** a
medical device or a substitute for supervised clinical ECG interpretation.
