"""Download the datasets used by the tested notebooks, so that their runtime excludes the download."""

import alphapepttools as apt

# keep in sync with the notebooks run by run_notebook_tests.sh
NOTEBOOK_DATASETS = (
    "bader2020_full_diann",
    "bader2020_metadata",
    "bader2020_pg_alphadia",
    "bader2020_pg_diann",
    "bader2020_psm_alphadia",
    "bader2020_psm_diann",
    "hela_metadata",
    "hela_pg_diann",
    "khan2018",
    "kinase_table",
    "pelsa_metadata",
    "pelsa_report_diann",
)

if __name__ == "__main__":
    for dataset in NOTEBOOK_DATASETS:
        apt.data.get_data(dataset)
