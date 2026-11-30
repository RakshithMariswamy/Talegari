import os
import time

import requests
import streamlit as st

API = os.environ.get("TALEGARI_API", "http://localhost:8000")
st.set_page_config(page_title="Tāḷegari", page_icon="🌴", layout="wide")

ss = st.session_state
ss.setdefault("nb", None)        # currently opened notebook (dict) or None for home
ss.setdefault("uploader_key", 0)


def api(method, path, **kw):
    kw.setdefault("timeout", 300)
    return requests.request(method, f"{API}{path}", **kw)


def open_nb(nb):
    ss["nb"] = nb
    ss.pop("quiz", None)
    ss.pop("guide", None)
    ss["chat"] = [{"role": m["role"], "content": m["content"], "citations": []}
                  for m in api("GET", f"/notebooks/{nb['id']}/messages").json()]


def go_home():
    ss["nb"] = None


def show_cites(cites):
    for c in cites:
        with st.expander(f"[{c['n']}] {c['source']} — p.{c['page']}"):
            st.write(c["snippet"])


def err(r):
    try:
        return r.json().get("detail", r.text)
    except ValueError:
        return r.text


# ---------------- Model picker + frontier connections ----------------
def model_picker() -> dict:
    """Sidebar block: choose the chat model and connect hosted providers. Returns the selection."""
    opts = api("GET", "/llm/options").json()
    choices = {}
    for m in opts["local"]["models"]:
        tag = "☁️ Ollama Cloud" if m.endswith(":cloud") else "🖥️ Local"
        choices[f"{tag} · {m}"] = {"connection_id": None, "model": m}
    for c in opts["connections"]:
        for m in c["models"]:
            choices[f"☁️ {c['label']} · {m}"] = {"connection_id": c["id"], "model": m}

    st.subheader("🤖 Model")
    if not choices:
        st.warning("No models available. Start Ollama or connect a provider below.")
        sel = {"connection_id": None, "model": None}
    else:
        labels = list(choices)
        default = next((l for l in labels if opts["local"]["default"] in l), labels[0])
        if ss.get("model_label") not in choices:
            ss["model_label"] = default
        st.selectbox("Chat model", labels, key="model_label")
        sel = choices[ss["model_label"]]
    if sel["connection_id"] or ss.get("model_label", "").startswith("☁️"):
        st.caption("☁️ Hosted model: your question and the retrieved passages are sent to this provider.")
    else:
        st.caption("🔒 Runs fully on your machine.")

    with st.expander("🔌 Connect a frontier model"):
        provs = api("GET", "/llm/providers").json()
        pmap = {p["label"]: p for p in provs}
        pick = st.selectbox("Provider", list(pmap), key="prov_pick")
        with st.form("connect_form", clear_on_submit=True):
            key = st.text_input("API key", type="password", help="Stored encrypted on the server; never shown again.")
            label = st.text_input("Name (optional)", placeholder="e.g. Work OpenAI")
            base = st.text_input("Base URL", placeholder="https://api.example.com/v1") \
                if pmap[pick]["needs_base_url"] else None
            if st.form_submit_button("Connect"):
                r = api("POST", "/llm/connections", timeout=60, json={
                    "provider": pmap[pick]["id"], "api_key": key, "label": label or None, "base_url": base or None})
                if r.status_code >= 400:
                    st.error(err(r))
                else:
                    st.success(f"Connected. {len(r.json()['models'])} models found.")
                    st.rerun()
        st.caption("Your key is verified, then stored encrypted. Only the chat model is remote; "
                   "document embeddings always stay local.")

    if opts["connections"]:
        st.markdown("**Connected providers**")
    for c in opts["connections"]:
        a, b, d = st.columns([4, 1, 1])
        a.write(f"☁️ {c['label']}  \n`{c['key_hint']}`")
        if b.button("🔄", key=f"rf_{c['id']}", help="Refresh model list"):
            r = api("POST", f"/llm/connections/{c['id']}/refresh", timeout=60)
            st.error(err(r)) if r.status_code >= 400 else st.rerun()
        if d.button("✖", key=f"dc_{c['id']}", help="Disconnect and delete key"):
            api("DELETE", f"/llm/connections/{c['id']}")
            st.rerun()
    return sel


# ---------------- Home: create + list of notebooks ----------------
def home():
    with st.sidebar:
        model_picker()
    st.title("🌴 Tāḷegari")
    st.subheader("Create a new notebook")
    with st.form("new_nb", clear_on_submit=True):
        name = st.text_input("Notebook name", placeholder="e.g. Biology Class 10")
        if st.form_submit_button("➕ Create & open") and name.strip():
            r = api("POST", "/notebooks", json={"name": name.strip()})
            open_nb(r.json())
            st.rerun()

    st.subheader("Your notebooks")
    nbs = api("GET", "/notebooks").json()
    if not nbs:
        st.info("No notebooks yet. Create your first one above.")
    for nb in nbs:
        c1, c2, c3 = st.columns([6, 1.2, 1])
        c1.markdown(f"**📓 {nb['name']}**  \n<small>Created {nb['created_at'][:10]}</small>",
                    unsafe_allow_html=True)
        if c2.button("Open", key=f"open_{nb['id']}"):
            open_nb(nb)
            st.rerun()
        if c3.button("🗑️", key=f"del_{nb['id']}", help="Delete notebook"):
            api("DELETE", f"/notebooks/{nb['id']}")
            st.rerun()


# ---------------- Notebook view ----------------
def notebook():
    nb = ss["nb"]
    nid = nb["id"]
    with st.sidebar:
        st.button("← All notebooks", on_click=go_home, use_container_width=True)
        st.header(f"📓 {nb['name']}")
        sel = model_picker()
        st.divider()
        st.subheader("Sources")
        ups = st.file_uploader("Add files (select several)", type=["pdf", "txt", "md", "docx"],
                               accept_multiple_files=True, key=f"up_{ss['uploader_key']}")
        if ups and st.button(f"Upload {len(ups)} file(s)"):
            msgs = []
            for up in ups:
                r = api("POST", f"/notebooks/{nid}/sources/file", files={"file": (up.name, up.getvalue())})
                if r.status_code >= 400:
                    msgs.append(f"❌ {up.name}: {r.json().get('detail', r.text)}")
            ss["upload_msgs"] = msgs
            ss["uploader_key"] += 1
            st.rerun()
        for m in ss.pop("upload_msgs", []):
            st.error(m)
        with st.form("url_form", clear_on_submit=True):
            url = st.text_input("Or add a web URL")
            if st.form_submit_button("Add URL") and url:
                r = api("POST", f"/notebooks/{nid}/sources/url", json={"url": url})
                if r.status_code >= 400:
                    st.error("Enter a valid http(s) URL")
                else:
                    st.rerun()
        srcs = api("GET", f"/notebooks/{nid}/sources").json()
        if not srcs:
            st.caption("No sources yet. Upload a file to start asking questions.")
        for s in srcs:
            icon = {"ready": "✅", "processing": "⏳", "failed": "❌"}.get(s["status"], "")
            a, b = st.columns([5, 1])
            a.write(f"{icon} {s['name']}" + (f" — {s['error']}" if s.get("error") else ""))
            if b.button("✖", key=f"rm_{s['id']}", help="Remove source"):
                api("DELETE", f"/notebooks/{nid}/sources/{s['id']}")
                st.rerun()
        if any(s["status"] == "processing" for s in srcs):
            time.sleep(2)
            st.rerun()

    st.title(f"📓 {nb['name']}")
    chat_tab, sum_tab, quiz_tab = st.tabs(["💬 Chat", "📝 Study guide", "🧩 Quiz"])

    with chat_tab:
        if not srcs:
            st.info("Add at least one source in the sidebar to begin.")
        for m in ss["chat"]:
            with st.chat_message(m["role"]):
                st.write(m["content"])
                show_cites(m.get("citations", []))
        if q := st.chat_input("Ask about your sources"):
            ss["chat"].append({"role": "user", "content": q})
            with st.chat_message("user"):
                st.write(q)
            with st.chat_message("assistant"), st.spinner("Thinking..."):
                r = api("POST", f"/notebooks/{nid}/chat", json={"question": q, "llm_choice": sel})
                if r.status_code >= 400:
                    st.error(err(r))
                    ss["chat"].pop()
                    res = None
                else:
                    res = r.json()
                    st.write(res["answer"])
                    show_cites(res["citations"])
            if res:
                ss["chat"].append({"role": "assistant", "content": res["answer"],
                                   "citations": res["citations"]})

    with sum_tab:
        if st.button("Generate study guide"):
            with st.spinner("Writing..."):
                r = api("POST", f"/notebooks/{nid}/summary", json=sel)
                st.error(err(r)) if r.status_code >= 400 else ss.__setitem__("guide", r.json())
        if g := ss.get("guide"):
            st.markdown(g["answer"])
            show_cites(g["citations"])

    with quiz_tab:
        if st.button("Generate 5-question quiz"):
            with st.spinner("Thinking..."):
                r = api("POST", f"/notebooks/{nid}/quiz", json=sel)
                st.error(err(r)) if r.status_code >= 400 else ss.__setitem__("quiz", r.json())
        qs = ss.get("quiz", {}).get("questions", [])
        if "quiz" in ss and not qs:
            st.warning("Couldn't build a quiz. Try again, or add more content.")
        for i, q in enumerate(qs):
            pick = st.radio(f"{i+1}. {q['question']}", q["options"], index=None, key=f"q{i}")
            if pick:
                ok = q["options"].index(pick) == q["answer_index"]
                (st.success if ok else st.error)(("Correct! " if ok else "Not quite. ") + q.get("explanation", ""))


notebook() if ss["nb"] else home()
