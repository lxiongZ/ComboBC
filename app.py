"""ComboBC's Streamlit Home and Prediction pages."""

from base64 import b64encode
from pathlib import Path

import streamlit as st


ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"


@st.cache_resource
def get_predictor():
    from predictor import ComboBC

    return ComboBC()


def apply_style():
    font = b64encode((ASSETS / "nunito.woff2").read_bytes()).decode("ascii")
    css = (ROOT / "style.css").read_text(encoding="utf-8")
    st.html(f"<style>{css.replace('__FONT__', font)}</style>")


def home():
    st.html("""
        <div class="home-heading">
          <h1>ComboBC</h1>
          <p>Knowledge-informed drug representations and pathway gating for synergy prediction
          in breast cancer cell lines</p>
        </div>
    """)
    st.html("""
        <p class="home-copy">
          ComboBC represents drugs using prior knowledge and weights cell-line pathways for each drug
          to estimate Loewe synergy scores. Use the Prediction page to look up measured scores or
          predict scores for drug pairs with no measurements in the datasets.
        </p>
    """)
    if st.button("Open Prediction", type="primary", icon=":material/arrow_forward:"):
        st.switch_page(prediction_page)

    st.image(str(ASSETS / "framework.png"), width="stretch")

    datasets, ensembles = st.columns(2, gap="large")
    with datasets:
        st.html("""
            <section class="home-section">
              <h3>Datasets</h3>
              <p class="home-copy">NCI-ALMANAC, AstraZeneca, and O’Neil.</p>
            </section>
        """)
    with ensembles:
        st.html("""
            <section class="home-section">
              <h3>Prediction models</h3>
              <p class="home-copy">
                <strong>LTO</strong> leaves out drug-pair–cell-line triplets.
                <strong>LPO</strong> leaves out drug pairs.
                Each prediction averages five models selected by validation PCC.
              </p>
            </section>
        """)


def fill_example():
    st.session_state["drug_a"], st.session_state["drug_b"] = get_predictor().example
    st.session_state["prediction_result"] = None


def clear_prediction(default_study, default_split):
    st.session_state.update(
        drug_a="",
        drug_b="",
        prediction_dataset=default_study,
        prediction_split=default_split,
        prediction_result=None,
    )


def prediction():
    from predictor import PROTOCOLS, canonicalize

    st.title("Prediction")
    st.markdown("Enter two drug SMILES to look up measured Loewe scores or run a ComboBC prediction.")
    predictor = get_predictor()
    study_ids = tuple(predictor.studies)
    splits = tuple(PROTOCOLS)

    with st.form("drug_pair"):
        a_column, b_column = st.columns(2, gap="medium")
        with a_column:
            first = st.text_input("Drug A SMILES", key="drug_a", max_chars=2048,
                                  placeholder="Paste SMILES")
        with b_column:
            second = st.text_input("Drug B SMILES", key="drug_b", max_chars=2048,
                                   placeholder="Paste SMILES")

        st.markdown("#### Prediction settings")
        st.caption("These settings apply when the pair has no measured scores in the three datasets.")
        dataset, split = st.columns(2, gap="medium")
        with dataset:
            study = st.selectbox("Dataset", study_ids, key="prediction_dataset",
                                 format_func=predictor.studies.__getitem__)
        with split:
            protocol = st.selectbox("Split", splits, key="prediction_split")

        with st.container(horizontal=True):
            submitted = st.form_submit_button("Get Loewe scores", type="primary",
                                              icon=":material/arrow_forward:")
            st.form_submit_button("Load example", on_click=fill_example, icon=":material/science:")
            st.form_submit_button("Clear form", on_click=clear_prediction, args=(study_ids[0], splits[0]),
                                  icon=":material/restart_alt:")

    if submitted:
        st.session_state["prediction_result"] = None
        try:
            a = canonicalize(first, "Drug A")
            b = canonicalize(second, "Drug B")
            label = f"{predictor.drug_name(a, 'Drug A')} + {predictor.drug_name(b, 'Drug B')}"
            if a not in predictor.drug_index and b not in predictor.drug_index:
                label = "Submitted drug pair"
            measured = predictor.lookup(a, b)
            if measured.empty:
                with st.spinner("Running five ComboBC models…"):
                    predicted = predictor.predict(a, b, study, protocol)
                st.session_state["prediction_result"] = (
                    "Predicted scores", label,
                    f"{predictor.studies[study]} · {protocol} · Mean of five PCC-selected models",
                    predicted,
                )
            else:
                st.session_state["prediction_result"] = (
                    "Measured scores", label,
                    "Experimental Loewe scores found in the datasets.",
                    measured,
                )
        except ValueError as error:
            st.error(str(error))
    result = st.session_state.get("prediction_result")
    if result:
        heading, label, detail, table = result
        st.subheader(heading)
        st.text(label)
        st.caption(detail)
        score = table.columns[-1]
        st.dataframe(
            table, hide_index=True, width="stretch",
            column_config={score: st.column_config.NumberColumn(format="%.3f")},
        )


st.set_page_config(page_title="ComboBC", page_icon=":material/science:",
                   layout="wide", initial_sidebar_state="auto")
apply_style()
home_page = st.Page(home, title="Home", icon=":material/home:", default=True)
prediction_page = st.Page(prediction, title="Prediction", icon=":material/biotech:", url_path="prediction")
navigation = st.navigation([home_page, prediction_page])
navigation.run()
