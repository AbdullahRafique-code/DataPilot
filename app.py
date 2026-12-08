"""Simple synchronous Streamlit interface for DataPilot."""

from hashlib import sha256

import pandas as pd
import streamlit as st

from agent import (
    AUTO_ANALYSIS_QUESTION,
    DEFAULT_DEEPSEEK_MODEL,
    DEFAULT_OLLAMA_MODEL,
    SUPPORTED_DEEPSEEK_MODELS,
    _is_model_loaded,
    generate_dataset_overview,
    get_local_model_status,
    initialize_local_model,
    list_loaded_ollama_models,
    list_ollama_models,
    run_agent,
    unload_local_model,
)
from tools import build_figure, execute_tool, load_csv


OLLAMA_LABEL = "Ollama (local)"
DEEPSEEK_LABEL = "DeepSeek (cloud)"
DELIMITERS = {",": "Comma (,)", ";": "Semicolon (;)", "\t": "Tab", "|": "Pipe (|)"}


def _init_state() -> None:
    defaults = {
        "upload_version": 0,
        "dataset_sig": None,
        "dataset": None,
        "upload_error": None,
        "auto_result": None,
        "overview_cache": {},
        "model_status": {},
        "keep_loaded_pref": True,
        "last_memory_sync": None,
        "conversation": [],
        "cloud_consent": False,
        "consent_context": None,
        "consent_epoch": 0,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def _clear_dataset() -> None:
    st.session_state.upload_version += 1
    st.session_state.dataset_sig = None
    st.session_state.dataset = None
    st.session_state.upload_error = None
    st.session_state.auto_result = None
    st.session_state.overview_cache = {}
    st.session_state.conversation = []
    st.session_state.cloud_consent = False


def _clear_conversation() -> None:
    st.session_state.conversation = []


def _sync_upload(uploaded_file, delimiter: str) -> None:
    if uploaded_file is None:
        if st.session_state.dataset_sig is not None:
            st.session_state.dataset_sig = None
            st.session_state.dataset = None
            st.session_state.auto_result = None
            st.session_state.overview_cache = {}
            st.session_state.conversation = []
            st.session_state.cloud_consent = False
        return

    raw = uploaded_file.getvalue()
    sig = (uploaded_file.name, sha256(raw).hexdigest(), delimiter)
    if sig == st.session_state.dataset_sig:
        return

    st.session_state.dataset_sig = sig
    st.session_state.dataset = None
    st.session_state.upload_error = None
    st.session_state.auto_result = None
    st.session_state.overview_cache = {}
    st.session_state.conversation = []
    st.session_state.cloud_consent = False

    try:
        df = load_csv(raw, uploaded_file.name, delimiter=delimiter)
        profile = execute_tool(df, "profile_dataset", {})
        st.session_state.dataset = {
            "name": uploaded_file.name,
            "size": len(raw),
            "df": df,
            "profile": profile,
        }
    except ValueError as exc:
        st.session_state.upload_error = str(exc)


def _show_overview(dataset: dict) -> None:
    df = dataset["df"]
    profile = dataset["profile"]["data"]
    st.header("Dataset overview")
    st.caption(f"{dataset['name']} ({dataset['size'] / 1024:,.1f} KiB)")

    cols = st.columns(4)
    cols[0].metric("Rows", f"{profile['rows']:,}")
    cols[1].metric("Columns", f"{profile['columns']:,}")
    cols[2].metric("Missing values", f"{profile['missing_cells']:,}")
    cols[3].metric("Duplicate rows", f"{profile['duplicate_rows']:,}")

    with st.expander("Data preview (first 20 rows)", expanded=True):
        st.dataframe(df.head(20), width="stretch", hide_index=True)

    with st.expander("Column summary"):
        summary_df = pd.DataFrame(profile["column_summary"])
        st.dataframe(summary_df, width="stretch", hide_index=True)


def _show_result(result: dict, key_prefix: str) -> None:
    status = result.get("status", "error")
    latency = result.get("latency_ms", 0) / 1000
    st.caption(f"{result.get('provider')} ({result.get('model')}) · {status} · {latency:.2f} s")

    if status in {"unsupported", "unverified"}:
        st.badge("Unsupported", color="orange")
    if status == "error":
        st.error(result["answer"])
    elif status == "limit":
        st.warning(result["answer"])
    else:
        st.write(result["answer"])

    raw_response = result.get("raw_response")
    if raw_response:
        with st.expander("Raw model response (debug)"):
            st.text(raw_response)

    for idx, entry in enumerate(result.get("trace", [])):
        out = entry.get("result")
        if not out:
            continue
        if out["operation"] == "create_chart":
            st.plotly_chart(build_figure(out["data"]), width="stretch", key=f"{key_prefix}_chart_{idx}")
        elif out["operation"] == "query_table":
            table_df = pd.DataFrame(out["data"]["rows"], columns=out["data"]["columns"])
            st.dataframe(table_df, width="stretch", hide_index=True)

    trace = result.get("trace", [])
    if trace:
        with st.expander(f"Tool execution details ({len(trace)})"):
            for idx, entry in enumerate(trace, start=1):
                st.markdown(f"**{idx}. `{entry['tool']}`** ({entry['latency_ms']} ms)")
                st.json(entry["arguments"])
                if entry["error"]:
                    st.error(entry["error"])
                elif entry["result"] is not None:
                    st.json(entry["result"])


def _history_for_provider(conversation: list[dict], provider: str, model: str) -> list[dict]:
    if provider == "ollama":
        return [
            t for t in conversation
            if t.get("provider") == "ollama" and t.get("status") in {"answered", "guidance"}
        ]
    epoch = st.session_state.consent_epoch
    return [
        t for t in conversation
        if t.get("provider") == "deepseek"
        and t.get("model") == model
        and t.get("consent_epoch") == epoch
        and t.get("status") in {"answered", "guidance"}
    ]


def _render_model_status(slot, provider: str, model: str, mstatus: dict, cloud_consent: bool) -> None:
    if provider == "deepseek":
        if cloud_consent:
            slot.info(f"Status: Ready (cloud) · `{model}`")
        else:
            slot.info(f"Status: Waiting for consent · `{model}`")
        return

    state = mstatus.get("state", "unavailable")
    if state == "loading":
        slot.info(f"Status: Loading `{model}` into memory...")
    elif state == "unloading":
        slot.info(f"Status: Unloading `{model}` from memory...")
    elif state == "loaded":
        slot.success(f"Status: Loaded · `{model}` is resident in local memory.")
    elif state == "unloaded":
        slot.info(f"Status: Unloaded · `{model}` will load on demand and unload after each AI request.")
    else:
        slot.error(f"Status: Unavailable (`{model}`) · {mstatus.get('error', 'Local Ollama model is unavailable.')}")


def main() -> None:
    st.set_page_config(page_title="DataPilot", layout="wide")
    _init_state()
    st.title("DataPilot")

    with st.sidebar:
        st.header("Data & Model")
        uploaded = st.file_uploader(
            "Upload CSV dataset",
            type=["csv"],
            key=f"upload_{st.session_state.upload_version}",
        )
        delimiter = st.selectbox(
            "CSV delimiter",
            list(DELIMITERS),
            format_func=DELIMITERS.__getitem__,
            key="csv_delimiter",
        )
        _sync_upload(uploaded, delimiter)
        st.button(
            "Clear dataset",
            key="clear_dataset",
            on_click=_clear_dataset,
            disabled=uploaded is None and st.session_state.dataset is None,
        )
        analyze_on_upload = st.toggle("Analyze on upload", value=True, key="analyze_on_upload")

        provider_label = st.selectbox("Provider", [OLLAMA_LABEL, DEEPSEEK_LABEL], key="provider_choice")
        provider = "deepseek" if provider_label == DEEPSEEK_LABEL else "ollama"
        if provider == "ollama":
            model = st.text_input("Ollama model tag", value=DEFAULT_OLLAMA_MODEL, key="ollama_model").strip()
            keep_model_loaded = st.toggle(
                "Keep model loaded in memory",
                value=st.session_state.keep_loaded_pref,
                key="keep_model_loaded",
            )
            st.session_state.keep_loaded_pref = keep_model_loaded
            installed = list_ollama_models()
            if installed:
                st.caption("Installed local tags: " + ", ".join(installed))
            else:
                st.caption("Local inference uses Ollama at 127.0.0.1:11434.")
        else:
            model = st.selectbox("DeepSeek model", list(SUPPORTED_DEEPSEEK_MODELS), key="deepseek_model")
            keep_model_loaded = False

        consent_context = (st.session_state.dataset_sig, provider, model)
        if consent_context != st.session_state.consent_context:
            st.session_state.consent_context = consent_context
            st.session_state.cloud_consent = False
            st.session_state.consent_epoch += 1

        st.divider()
        st.subheader("Privacy")
        if provider == "deepseek":
            st.warning(
                "Cloud mode sends your questions, column schema, and selected aggregated results to DeepSeek. "
                "Raw dataset rows and chart coordinates stay on this computer."
            )
            st.checkbox(
                "I consent to send schema and selected aggregates to DeepSeek",
                key="cloud_consent",
                disabled=st.session_state.dataset is None,
            )
        else:
            st.caption("Local mode keeps all data and inference on localhost (127.0.0.1). Uploaded data stays in memory only.")

    if provider == "ollama":
        if not model:
            st.subheader("Active model: none selected")
            model_status_slot = st.empty()
            model_status_slot.warning("Status: Unavailable · Enter a local Ollama model tag in the sidebar.")
            mstatus = {"available": False, "loaded": False, "state": "unavailable", "error": "No model selected."}
        else:
            st.subheader(f"Active model: {model} (Ollama · local)")
            model_status_slot = st.empty()
            sync_key = (model, keep_model_loaded)
            if sync_key != st.session_state.last_memory_sync or model not in st.session_state.model_status:
                status = get_local_model_status(model)
                if keep_model_loaded and status.get("state") == "unloaded":
                    _render_model_status(model_status_slot, provider, model, {"state": "loading"}, False)
                    status = initialize_local_model(model)
                elif not keep_model_loaded and status.get("state") == "loaded":
                    _render_model_status(model_status_slot, provider, model, {"state": "unloading"}, False)
                    unload_local_model(model)
                    status = get_local_model_status(model)
                st.session_state.model_status[model] = status
                st.session_state.last_memory_sync = sync_key
            else:
                status = st.session_state.model_status[model]
                if status.get("available"):
                    loaded_models = list_loaded_ollama_models()
                    if loaded_models is None:
                        status = {
                            **status,
                            "available": False,
                            "loaded": False,
                            "ready": False,
                            "state": "unavailable",
                            "error": "Could not reach local Ollama /api/ps.",
                        }
                    else:
                        is_loaded = _is_model_loaded(model, loaded_models)
                        status = {
                            **status,
                            "loaded": is_loaded,
                            "ready": is_loaded,
                            "state": "loaded" if is_loaded else "unloaded",
                        }
                    st.session_state.model_status[model] = status

            mstatus = st.session_state.model_status[model]
            _render_model_status(model_status_slot, provider, model, mstatus, False)
            if mstatus.get("state") == "unavailable":
                if st.button("Retry model initialization", key="retry_model_init"):
                    st.session_state.model_status.pop(model, None)
                    st.session_state.last_memory_sync = None
                    st.rerun()
        local_available = bool(mstatus.get("available"))
        disable_thinking = mstatus.get("disable_thinking")
    else:
        st.subheader(f"Active model: {model} (DeepSeek · cloud)")
        model_status_slot = st.empty()
        _render_model_status(model_status_slot, provider, model, {}, st.session_state.cloud_consent)
        local_available = False
        disable_thinking = None

    if st.session_state.upload_error:
        st.error(st.session_state.upload_error)
    dataset = st.session_state.dataset
    if dataset is None:
        st.info("Upload a CSV file from the sidebar to begin analyzing.")
        return

    cloud_blocked = provider == "deepseek" and not st.session_state.cloud_consent
    action_disabled = cloud_blocked or (provider == "ollama" and not local_available)
    overview_key = (st.session_state.dataset_sig, provider, model)

    overview_slot = st.empty() if analyze_on_upload else None
    if overview_slot is not None:
        if overview_key in st.session_state.overview_cache:
            with overview_slot.container():
                st.subheader("Initial AI overview")
                _show_result(st.session_state.overview_cache[overview_key], "initial_overview")
        elif not action_disabled:
            overview_slot.info("Generating initial AI dataset explanation...")

    _show_overview(dataset)
    if cloud_blocked:
        st.info("Confirm DeepSeek consent in the sidebar before running cloud analysis.")

    if analyze_on_upload and not action_disabled and overview_key not in st.session_state.overview_cache:
        if provider == "ollama" and not st.session_state.model_status.get(model, {}).get("loaded"):
            _render_model_status(model_status_slot, provider, model, {"state": "loading"}, False)
        st.session_state.overview_cache[overview_key] = generate_dataset_overview(
            dataset["df"],
            dataset["profile"],
            dataset_name=dataset["name"],
            provider=provider,
            model=model,
            cloud_consent=st.session_state.cloud_consent,
            disable_thinking=disable_thinking,
            keep_loaded=keep_model_loaded,
        )
        with overview_slot.container():
            st.subheader("Initial AI overview")
            _show_result(st.session_state.overview_cache[overview_key], "initial_overview")
        if provider == "ollama":
            st.session_state.model_status[model] = get_local_model_status(model)
            _render_model_status(model_status_slot, provider, model, st.session_state.model_status[model], False)

    st.header("Automatic analysis")
    if st.button("Run Automatic Analysis", key="run_auto", disabled=action_disabled):
        if provider == "ollama" and not st.session_state.model_status.get(model, {}).get("loaded"):
            _render_model_status(model_status_slot, provider, model, {"state": "loading"}, False)
        with st.spinner("Running automatic analysis..."):
            st.session_state.auto_result = run_agent(
                dataset["df"],
                AUTO_ANALYSIS_QUESTION,
                provider=provider,
                model=model,
                cloud_consent=st.session_state.cloud_consent,
                keep_loaded=keep_model_loaded,
            )
        if provider == "ollama":
            st.session_state.model_status[model] = get_local_model_status(model)
            _render_model_status(model_status_slot, provider, model, st.session_state.model_status[model], False)
    if st.session_state.auto_result is not None:
        _show_result(st.session_state.auto_result, "auto")

    col_title, col_clear = st.columns([4, 1])
    col_title.header("Ask the data")
    col_clear.button(
        "Clear conversation",
        key="clear_conversation",
        on_click=_clear_conversation,
        disabled=not st.session_state.conversation,
    )

    for idx, turn in enumerate(st.session_state.conversation):
        with st.chat_message("user"):
            st.write(turn["question"])
        with st.chat_message("assistant"):
            _show_result(turn, f"chat_{idx}")

    question = st.chat_input("Ask a question about this CSV dataset", key="chat_question", disabled=action_disabled)
    if question and question.strip() and not action_disabled:
        clean_q = question.strip()
        history = _history_for_provider(st.session_state.conversation, provider, model)
        if provider == "ollama" and not st.session_state.model_status.get(model, {}).get("loaded"):
            _render_model_status(model_status_slot, provider, model, {"state": "loading"}, False)
        with st.spinner("Analyzing..."):
            result = run_agent(
                dataset["df"],
                clean_q,
                provider=provider,
                model=model,
                history=history,
                cloud_consent=st.session_state.cloud_consent,
                keep_loaded=keep_model_loaded,
            )
        if provider == "ollama":
            st.session_state.model_status[model] = get_local_model_status(model)
        turn = {"question": clean_q, **result}
        if provider == "deepseek":
            turn["consent_epoch"] = st.session_state.consent_epoch
        st.session_state.conversation.append(turn)
        st.rerun()


if __name__ == "__main__":
    main()
