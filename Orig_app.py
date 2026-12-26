import numpy as np
from openai import OpenAI
from pypdf import PdfReader
import streamlit as st

st.set_page_config(page_title="RAG Chatbot Pro", page_icon="🧠", layout="centered")
st.title("🧠 Chatbot RAG con OpenRouter")

# 1. Funzione per dividere il testo in blocchi (chunk) con sovrapposizione
def dividi_testo(testo, chunk_size=1000, overlap=200):
    chunks = []
    inizio = 0
    while inizio < len(testo):
        fine = inizio + chunk_size
        chunks.append(testo[inizio:fine])
        inizio += chunk_size - overlap
    return chunks

# 2. Indicizzazione PDF tramite API di embedding di OpenRouter (in cache)
@st.cache_data(show_spinner=False)
def crea_indice_rag(files_data, api_key):
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)
    documenti = []

    for nome_file, bytes_file in files_data:
        import io
        reader = PdfReader(io.BytesIO(bytes_file))
        for num_pag, pagina in enumerate(reader.pages):
            testo = pagina.extract_text()
            if testo and testo.strip():
                for pezzo in dividi_testo(testo):
                    documenti.append({
                        "testo": pezzo,
                        "fonte": nome_file,
                        "pagina": num_pag + 1,
                    })

    if not documenti:
        return None

    # Calcola gli embeddings a batch tramite OpenRouter
    testi = [d["testo"] for d in documenti]
    risposta_emb = client.embeddings.create(
        model="openai/text-embedding-3-small",
        input=testi,
    )
    vettori = np.array([item.embedding for item in risposta_emb.data], dtype=np.float32)
    # Normalizza i vettori per calcolare velocemente la Cosine Similarity
    norme = np.linalg.norm(vettori, axis=1, keepdims=True)
    vettori_norm = vettori / np.maximum(norme, 1e-10)

    return {"documenti": documenti, "vettori": vettori_norm}

# 3. Ricerca semantica (Cosine Similarity con NumPy)
def cerca_documenti(indice, query, api_key, k=4):
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)
    risposta_q = client.embeddings.create(
        model="openai/text-embedding-3-small",
        input=[query],
    )
    q_vec = np.array(risposta_q.data[0].embedding, dtype=np.float32)
    q_vec = q_vec / max(np.linalg.norm(q_vec), 1e-10)

    similarita = np.dot(indice["vettori"], q_vec)
    top_indici = np.argsort(similarita)[::-1][:k]
    return [indice["documenti"][i] for i in top_indici]

# 4. Riscrittura della domanda di follow-up
def riscrivi_domanda(client, modello, cronologia, ultima_domanda):
    if len(cronologia) <= 1:
        return ultima_domanda

    storico_recente = "\n".join(
        f"{m['role'].upper()}: {m['content']}" for m in cronologia[-5:-1]
    )
    prompt_riscrittura = (
        "Dato lo storico della conversazione e l'ultima domanda dell'utente, "
        "riformula l'ultima domanda affinché sia completamente autonoma e comprensibile "
        "anche senza leggere lo storico. Restituisci SOLO la domanda riformulata.\n\n"
        f"STORICO:\n{storico_recente}\n\n"
        f"ULTIMA DOMANDA: {ultima_domanda}"
    )
    try:
        risposta = client.chat.completions.create(
            model=modello,
            messages=[{"role": "user", "content": prompt_riscrittura}],
            temperature=0.0,
            max_tokens=150,
        )
        return risposta.choices[0].message.content.strip() or ultima_domanda
    except Exception:
        return ultima_domanda

# --- BARRA LATERALE ---
with st.sidebar:
    st.header("🔑 Configurazione")
    chiave_segreta = st.secrets.get("OPENROUTER_API_KEY", "")
    if chiave_segreta:
        api_key = chiave_segreta
        st.success("API Key caricata dai Secrets 🔒")
    else:
        api_key = st.text_input("OpenRouter API Key", type="password", placeholder="sk-or-v1-...")

    modelli_predefiniti = [
        "google/gemini-2.5-flash",
        "openai/gpt-4o-mini",
        "anthropic/claude-3.5-haiku",
        "meta-llama/llama-3.3-70b-instruct:free",
        "deepseek/deepseek-chat",
        "Altro (inserisci ID manualmente)...",
    ]
    scelta_menu = st.selectbox("Modello LLM", options=modelli_predefiniti)

    if scelta_menu == "Altro (inserisci ID manualmente)...":
        modello_scelto = st.text_input(
            "ID Modello OpenRouter",
            placeholder="es. qwen/qwen-2.5-72b-instruct",
        ).strip()
    else:
        modello_scelto = scelta_menu

    st.divider()
    st.header("📚 Base di Conoscenza (PDF)")
    uploaded_files = st.file_uploader(
        "Carica uno o più PDF", type=["pdf"], accept_multiple_files=True
    )

    indice_rag = None
    if uploaded_files:
        if not api_key:
            st.warning("Inserisci prima la API Key per indicizzare i PDF.")
        else:
            files_data = [(f.name, f.getvalue()) for f in uploaded_files]
            with st.spinner("Indicizzazione dei documenti..."):
                try:
                    indice_rag = crea_indice_rag(files_data, api_key)
                    if indice_rag:
                        st.success(f"{len(uploaded_files)} PDF indicizzati ({len(indice_rag['documenti'])} blocchi)!")
                    else:
                        st.error("Nessun testo estraibile dai PDF.")
                except Exception as e:
                    st.error(f"Errore durante l'indicizzazione: {e}")

    st.divider()
    if st.button("🗑️ Nuova conversazione", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- AREA CHAT ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("query_ricerca"):
            st.caption(f"🔍 *Ricerca effettuata:* \"{msg['query_ricerca']}\"")
        if msg.get("fonti"):
            with st.expander("📌 Fonti consultate"):
                for f in msg["fonti"]:
                    st.caption(f)

if prompt := st.chat_input("Fai una domanda sui tuoi documenti..."):
    if not api_key:
        st.warning("Configura la API Key di OpenRouter.")
        st.stop()
    if not modello_scelto:
        st.warning("Inserisci un ID modello valido.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)

    contesto_rag = ""
    fonti_trovate = []
    query_usata = None

    if indice_rag:
        with st.spinner("Ricerca nei documenti..."):
            query_usata = riscrivi_domanda(client, modello_scelto, st.session_state.messages, prompt)
            documenti_rilevanti = cerca_documenti(indice_rag, query_usata, api_key, k=4)

        blocchi = []
        for doc in documenti_rilevanti:
            blocchi.append(f"[Fonte: {doc['fonte']}, Pagina {doc['pagina']}]\n{doc['testo']}")
            fonti_trovate.append(f"**{doc['fonte']}** (Pag. {doc['pagina']}): _{doc['testo'][:150]}..._")
        contesto_rag = "\n\n---\n\n".join(blocchi)

    messaggi_api = []
    if contesto_rag:
        messaggi_api.append({
            "role": "system",
            "content": (
                "Sei un assistente preciso. Rispondi alla domanda dell'utente basandoti "
                "ESCLUSIVAMENTE sui seguenti estratti dei documenti forniti. "
                "Cita sempre il nome del file e il numero di pagina. "
                "Se l'informazione non è presente negli estratti, dichiaralo chiaramente.\n\n"
                f"ESTRATTI DOCUMENTI:\n{contesto_rag}"
            ),
        })
    else:
        messaggi_api.append({
            "role": "system",
            "content": "Sei un assistente AI utile. (Nessun PDF caricato al momento).",
        })

    for m in st.session_state.messages:
        messaggi_api.append({"role": m["role"], "content": m["content"]})

    def stream_openrouter():
        stream = client.chat.completions.create(
            model=modello_scelto,
            messages=messaggi_api,
            stream=True,
            extra_headers={
                "HTTP-Referer": "https://streamlit.io",
                "X-Title": "Streamlit RAG Chatbot",
            },
        )
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    with st.chat_message("assistant"):
        risposta_completa = st.write_stream(stream_openrouter())
        if query_usata and query_usata.lower() != prompt.lower():
            st.caption(f"🔍 *Ricerca effettuata:* \"{query_usata}\"")
        if fonti_trovate:
            with st.expander("📌 Fonti consultate"):
                for f in fonti_trovate:
                    st.caption(f)

    st.session_state.messages.append({
        "role": "assistant",
        "content": risposta_completa,
        "fonti": fonti_trovate,
        "query_ricerca": query_usata if (query_usata and query_usata.lower() != prompt.lower()) else None,
    })
