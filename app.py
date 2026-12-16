import streamlit as st
from dotenv import load_dotenv

from audit import STRATEGIES, benchmark, compare, run_local
from corpus import CASES, SESSIONS

load_dotenv()
st.set_page_config(page_title="Approval evidence audit", layout="wide")
st.title("Approval evidence audit")
st.write("Compare the records behind an approval decision across ten synthetic conversations.")
mode = st.radio("Memory and answering engine", ["Local extractive reader", "Redis Iris + OpenRouter"], horizontal=True)
questions = [case["question"] for case in CASES]
question = st.selectbox("Audit question", questions)
index = questions.index(question)
case = CASES[index]
if mode == "Local extractive reader":
    st.caption("The local reader matches project names and extracts labeled decisions and conditions. "
               "Token counts cover prompt text encoded with o200k_base.")
    results = run_local(case)
else:
    from providers import IrisStore, ProviderError, openrouter_answer
    st.caption("One comparison uses three calls to the configured answering model. "
               "Run the seed command in the README before comparing. Token counts come from the provider.")
    if st.button("Compare with live services"):
        try:
            contexts = IrisStore().contexts(case["question"], list(SESSIONS))
            st.session_state["live_result"] = (index, compare(case, contexts, openrouter_answer, SESSIONS))
        except (ProviderError, ValueError) as exc:
            st.session_state.pop("live_result", None)
            st.error(str(exc))
    item = st.session_state.get("live_result")
    results = item[1] if item and item[0] == index else None

if results:
    for column, result in zip(st.columns(3), results):
        with column:
            st.subheader(STRATEGIES[result.strategy])
            st.write(f"**{result.decision.capitalize()}** · {'matches' if result.correct else 'differs from'} the reference")
            st.metric("Input tokens", f"{result.input_tokens:,}")
            st.write(f"**{result.recovered} of {result.required}** required quotes verified")
            for quote in result.quotes:
                st.text(quote)
            if result.unsupported:
                st.warning(f"{result.unsupported} quoted passage(s) could not be verified against the supplied original messages.")
    full, linked = results[1].input_tokens, results[2].input_tokens
    if full:
        st.write(f"Linked-session input is {linked / full * 100:.1f}% of full-history input for this question.")
    with st.expander("Reference decision and evidence"):
        st.write(case["decision"].capitalize())
        for quote in case["quotes"]:
            st.text(quote)

if mode == "Local extractive reader":
    with st.expander("Local benchmark · all 15 questions"):
        scores = st.cache_data(benchmark)()
        st.table([{"Context": STRATEGIES[key], "Correct decisions": s["correct"],
                   "Complete evidence sets": s["complete"], "Questions": s["cases"],
                   "Total input tokens": s["tokens"]} for key, s in scores.items()])
