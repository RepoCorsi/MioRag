from datetime import datetime
import io
import logging
import re
import time
import docx
from fpdf import FPDF, XPos, YPos
import numpy as np
from openai import APIError, OpenAI
from pypdf import PdfReader
import streamlit as st

# Silenzia gli avvisi non bloccanti di pypdf sui puntatori interni dei PDF
logging.getLogger("pypdf").setLevel(logging.ERROR)

st.set_page_config(page_title="Fabio Rag Chatbot", page_icon="🧠", layout="centered")

st.markdown(
    """
    <style>
        /* Riduce lo spazio vuoto in cima e ai lati della barra laterale */
        section[data-testid="stSidebar"] .block-container {
            padding-top: 1.2rem;
            padding-bottom: 1rem;
        }
        /* Riduce la distanza verticale tra gli elementi nella sidebar */
        section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
            gap: 0.55rem;
        }
        /* Rende compatte le linee di divisione (st.divider) */
        section[data-testid="stSidebar"] hr {
            margin-top: 0.5rem;
            margin-bottom: 0.5rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)



st.title("Fabio Rag Chatbot 🧠📑")
#st.caption("Carica i documenti dal pannello a sinistra (o clicca su >> in alto a sinistra su mobile")
#st.subheader("Carica i documenti dal pannello a sinistra (o clicca su >> in alto a sinistra su mobile")
st.info("Carica i documenti dal pannello a sinistra (o clicca su >> in alto a sinistra su mobile)")

BASE_URL_OR = "https://openrouter.ai/api/v1"
HEADERS_OR = {
    "HTTP-Referer": "https://streamlit.io",
    "X-Title": "Streamlit RAG Chatbot",
}
SOGLIA_TESTO_COMPLETO = 120000  # Caratteri totali sotto i quali si passa il testo intero
MAX_MB = 10
MAX_BYTES = MAX_MB * 1024 * 1024

# Impostazioni predefinite per la modalità pubblica
DEFAULT_MOD_CHAT = "prime-intellect/intellect-4:free"
DEFAULT_MOD_EMB = "qwen/qwen3-embedding-8b"
DEFAULT_SOGLIA = 0.30
DEFAULT_K = 8
MAX_MESSAGGI_STORICO = 8  # Ultimi 4 scambi (utente + assistente) inviati al modello
MAX_DOMANDE_OSPITE = 5       # Numero massimo di domande per sessione (non-admin)

# Listino indicativo ($ per 1M di token) per stima costi
TARIFFE_PER_MILIONE = {
    "qwen/qwen3-embedding-8b": (0.01, 0.0),
    "openai/text-embedding-3-small": (0.02, 0.0),
    "google/gemini-2.5-flash": (0.15, 0.60),
    "openai/gpt-4o-mini": (0.15, 0.60),
    "deepseek/deepseek-chat": (0.14, 0.28),
}

# Regex che riconosce una riga dedicata esclusivamente a References / Bibliografia
PATTERN_BIBLIOGRAFIA = re.compile(
    r"(?im)^(?:\d+\.?\s*)?(?:references|bibliography|bibliografia|riferimenti\s+bibliografici)\s*$"
)


def calcola_costo(modello, token_in, token_out):
    if not modello or modello.endswith(":free") or modello == "openrouter/free":
        return 0.0
    prezzo_in, prezzo_out = TARIFFE_PER_MILIONE.get(modello, (0.20, 0.80))
    return (token_in * prezzo_in + token_out * prezzo_out) / 1_000_000


def formatta_query_embedding(query, modello):
    # Qwen3-Embedding supporta query instruction-aware per migliorare il retrieval RAG
    if "qwen3-embedding" in modello.lower():
        return (
            "Instruct: Given a user search query, retrieve relevant passages from the documents that answer the query\n"
            f"Query: {query}"
        )
    return query


# Inizializza stato di sessione e autenticazione Admin
if "messages" not in st.session_state:
    st.session_state.messages = []
if "stats" not in st.session_state:
    st.session_state.stats = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "costo_usd": 0.0,
    }
if "is_admin" not in st.session_state:
    st.session_state.is_admin = False

    
if "domande_inviate" not in st.session_state:
    st.session_state.domande_inviate = 0
    

admin_password = st.secrets.get("ADMIN_PASSWORD", "")
if admin_password and st.query_params.get("admin") == admin_password:
    st.session_state.is_admin = True


# 1. Estrazione testo multi-formato, filtro bibliografia e chunking intelligente
def dividi_testo(testo, chunk_size=2000, overlap=200):
    testo = re.sub(r"\s+", " ", testo).strip()
    if len(testo) <= chunk_size:
        return [testo] if testo else []

    chunks = []
    inizio = 0
    lunghezza = len(testo)

    while inizio < lunghezza:
        fine = min(inizio + chunk_size, lunghezza)

        if fine < lunghezza:
            punto = max(
                testo.rfind(". ", inizio + chunk_size // 2, fine),
                testo.rfind("! ", inizio + chunk_size // 2, fine),
                testo.rfind("? ", inizio + chunk_size // 2, fine),
            )
            if punto != -1:
                fine = punto + 1
            else:
                spazio = testo.rfind(" ", inizio + chunk_size // 2, fine)
                if spazio != -1:
                    fine = spazio

        pezzo = testo[inizio:fine].strip()
        if pezzo:
            chunks.append(pezzo)

        if fine >= lunghezza:
            break

        prossimo_inizio = max(inizio + 1, fine - overlap)
        spazio_overlap = testo.find(" ", prossimo_inizio, fine)
        if spazio_overlap != -1:
            prossimo_inizio = spazio_overlap + 1

        inizio = prossimo_inizio

    return chunks


def estrai_sezioni_file(nome_file, bytes_file, escludi_bibliografia=True):
    estensione = nome_file.lower().rsplit(".", 1)[-1]
    sezioni = []

    if estensione == "pdf":
        reader = PdfReader(io.BytesIO(bytes_file))
        tot_pagine = len(reader.pages)
        meta_documento = max(1, tot_pagine // 2)

        for num_pag, pagina in enumerate(reader.pages):
            testo = pagina.extract_text()
            if not testo or not testo.strip():
                continue

            if escludi_bibliografia and num_pag >= meta_documento:
                match = PATTERN_BIBLIOGRAFIA.search(testo)
                if match:
                    testo_prima = testo[: match.start()].strip()
                    if testo_prima:
                        sezioni.append((f"Pag. {num_pag + 1}", testo_prima))
                    break

            sezioni.append((f"Pag. {num_pag + 1}", testo))

    elif estensione == "docx":
        doc = docx.Document(io.BytesIO(bytes_file))
        paragrafi = [p.text for p in doc.paragraphs if p.text.strip()]
        for tabella in doc.tables:
            for riga in tabella.rows:
                celle = [c.text.strip() for c in riga.cells if c.text.strip()]
                if celle:
                    paragrafi.append(" | ".join(celle))
        testo_completo = "\n".join(paragrafi)

        if escludi_bibliografia and testo_completo:
            for match in PATTERN_BIBLIOGRAFIA.finditer(testo_completo):
                if match.start() > len(testo_completo) // 2:
                    testo_completo = testo_completo[: match.start()].strip()
                    break

        if testo_completo.strip():
            sezioni.append(("Documento Word", testo_completo))

    elif estensione in ("txt", "md"):
        testo_completo = bytes_file.decode("utf-8", errors="replace")

        if escludi_bibliografia and testo_completo:
            for match in PATTERN_BIBLIOGRAFIA.finditer(testo_completo):
                if match.start() > len(testo_completo) // 2:
                    testo_completo = testo_completo[: match.start()].strip()
                    break

        if testo_completo.strip():
            sezioni.append(("Testo", testo_completo))

    return sezioni


# 2. Chiamata Embedding con Fallback automatico su errori provider (429, 400 DEGRADED, 5xx)
def genera_embedding_con_fallback(client, testi, modello_primario):
    catena_fallback = [
        modello_primario,
        "qwen/qwen3-embedding-8b",
        "openai/text-embedding-3-small",
        "nvidia/nemotron-3.5-embed-8b:free",
        "nvidia/nemotron-3.5-embed-1b:free",
    ]
    modelli_da_provare = list(dict.fromkeys(catena_fallback))

    ultimo_errore = None
    for modello in modelli_da_provare:
        try:
            risposta = client.embeddings.create(
                model=modello,
                input=testi,
                extra_headers=HEADERS_OR,
            )
            vettori = [item.embedding for item in risposta.data]
            token_usati = (
                getattr(risposta.usage, "prompt_tokens", 0)
                if risposta.usage
                else 0
            )
            return vettori, modello, token_usati
        except APIError as e:
            if getattr(e, "status_code", None) in (401, 403):
                raise e
            ultimo_errore = e
            time.sleep(1)
            continue
    raise ultimo_errore


# 3. Indicizzazione documenti (con Modalità Testo Completo automatica sotto 120.000 caratteri)
@st.cache_data(show_spinner=False, max_entries=10)
def crea_indice_rag(files_data, _api_key, modello_embedding, escludi_bibliografia=True):
    sezioni_estratte = []
    caratteri_totali = 0

    for nome_file, bytes_file in files_data:
        for riferimento, testo in estrai_sezioni_file(
            nome_file, bytes_file, escludi_bibliografia=escludi_bibliografia
        ):
            testo_pulito = re.sub(r"\s+", " ", testo).strip()
            if testo_pulito:
                sezioni_estratte.append({
                    "testo": testo_pulito,
                    "fonte": nome_file,
                    "riferimento": riferimento,
                })
                caratteri_totali += len(testo_pulito)

    if not sezioni_estratte:
        return None

    # Modalità Testo Completo: sotto i 120.000 caratteri non serve chunking né embedding
    if caratteri_totali <= SOGLIA_TESTO_COMPLETO:
        return {
            "modalita_completa": True,
            "sezioni_complete": sezioni_estratte,
            "caratteri_totali": caratteri_totali,
            "documenti": sezioni_estratte,
            "modello_usato": None,
            "token_indicizzazione": 0,
        }

    # Altrimenti procede con chunking e indicizzazione vettoriale
    client = OpenAI(base_url=BASE_URL_OR, api_key=_api_key)
    documenti = []
    for nome_file, bytes_file in files_data:
        idx_file = 0
        for riferimento, testo in estrai_sezioni_file(
            nome_file, bytes_file, escludi_bibliografia=escludi_bibliografia
        ):
            for pezzo in dividi_testo(testo):
                documenti.append({
                    "testo": pezzo,
                    "fonte": nome_file,
                    "riferimento": riferimento,
                    "chunk_idx": idx_file,
                })
                idx_file += 1

    testi = [d["testo"] for d in documenti]
    tutti_vettori = []
    batch_size = 50
    modello_effettivo = modello_embedding
    token_indicizzazione = 0

    for i in range(0, len(testi), batch_size):
        batch = testi[i : i + batch_size]
        vettori_batch, modello_effettivo, tok = genera_embedding_con_fallback(
            client, batch, modello_effettivo
        )
        tutti_vettori.extend(vettori_batch)
        token_indicizzazione += tok

    vettori = np.array(tutti_vettori, dtype=np.float32)
    norme = np.linalg.norm(vettori, axis=1, keepdims=True)
    vettori_norm = vettori / np.maximum(norme, 1e-10)

    return {
        "modalita_completa": False,
        "caratteri_totali": caratteri_totali,
        "documenti": documenti,
        "vettori": vettori_norm,
        "modello_usato": modello_effettivo,
        "token_indicizzazione": token_indicizzazione,
    }


# 4. Ricerca semantica + inclusione automatica dei primi 2 blocchi di ogni file
def cerca_documenti(indice, query, api_key, k=8, soglia_minima=0.30):
    client = OpenAI(base_url=BASE_URL_OR, api_key=api_key)
    modello_indice = indice["modello_usato"]
    query_formattata = formatta_query_embedding(query, modello_indice)

    risposta_q = client.embeddings.create(
        model=modello_indice,
        input=[query_formattata],
        extra_headers=HEADERS_OR,
    )
    tok_q = (
        getattr(risposta_q.usage, "prompt_tokens", 0) if risposta_q.usage else 0
    )
    st.session_state.stats["prompt_tokens"] += tok_q
    st.session_state.stats["costo_usd"] += calcola_costo(
        modello_indice, tok_q, 0
    )

    q_vec = np.array(risposta_q.data[0].embedding, dtype=np.float32)
    q_vec = q_vec / max(np.linalg.norm(q_vec), 1e-10)

    similarita = np.dot(indice["vettori"], q_vec)

    risultati = []
    indici_inclusi = set()

    # 1. Include sempre i primi 2 blocchi di ogni file (titolo, autori, abstract/indice)
    for idx, doc_orig in enumerate(indice["documenti"]):
        if doc_orig.get("chunk_idx", 99) < 2:
            doc = dict(doc_orig)
            doc["score"] = max(float(similarita[idx]), 1.0)
            doc["riferimento"] = f"{doc['riferimento']} • Intestazione"
            risultati.append(doc)
            indici_inclusi.add(idx)

    # 2. Aggiunge i migliori k blocchi dalla ricerca semantica (escludendo i duplicati)
    top_indici = np.argsort(similarita)[::-1]
    aggiunti_semantici = 0
    for i in top_indici:
        if i in indici_inclusi:
            continue
        score = float(similarita[i])
        if score >= soglia_minima:
            doc = dict(indice["documenti"][i])
            doc["score"] = score
            risultati.append(doc)
            indici_inclusi.add(i)
            aggiunti_semantici += 1
            if aggiunti_semantici >= k:
                break

    # 3. Riordina i blocchi selezionati secondo l'ordine naturale del documento
    risultati.sort(key=lambda d: (d["fonte"], d.get("chunk_idx", 0)))

    return risultati


# 5. Riscrittura della domanda di follow-up con fallback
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
    modelli_prova = list(
        dict.fromkeys([
            modello,
            "prime-intellect/intellect-4:free",
            "openrouter/free",
            "google/gemini-2.5-flash",
        ])
    )
    for m in modelli_prova:
        try:
            risposta = client.chat.completions.create(
                model=m,
                messages=[{"role": "user", "content": prompt_riscrittura}],
                temperature=0.0,
                max_tokens=150,
                extra_headers=HEADERS_OR,
            )
            if risposta.usage:
                p_tok = risposta.usage.prompt_tokens or 0
                c_tok = risposta.usage.completion_tokens or 0
                st.session_state.stats["prompt_tokens"] += p_tok
                st.session_state.stats["completion_tokens"] += c_tok
                st.session_state.stats["costo_usd"] += calcola_costo(
                    m, p_tok, c_tok
                )
            return (
                risposta.choices[0].message.content.strip() or ultima_domanda
            )
        except Exception:
            continue
    return ultima_domanda


# 6. Esportazione conversazione in Markdown e PDF
def genera_markdown_chat(messaggi):
    righe = [
        f"# Esportazione Chat RAG ({datetime.now().strftime('%d/%m/%Y %H:%M')})\n"
    ]
    for m in messaggi:
        ruolo = "Utente" if m["role"] == "user" else "Assistente"
        righe.append(f"## {ruolo}\n{m['content']}\n")
        if m.get("modello_reale"):
            righe.append(f"*Modello: `{m['modello_reale']}`*\n")
        if m.get("fonti"):
            righe.append("**Fonti consultate:**")
            for f in m["fonti"]:
                righe.append(f"- {f}")
            righe.append("")
        righe.append("---\n")
    return "\n".join(righe)


def genera_pdf_chat(messaggi):
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(
        0,
        10,
        f"Esportazione Chat RAG - {datetime.now().strftime('%d/%m/%Y %H:%M')}",
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.ln(4)

    def pulisci_latin1(testo):
        sostituzioni = {
            "—": "-",
            "–": "-",
            "’": "'",
            "“": '"',
            "”": '"',
            "…": "...",
            "•": "-",
        }
        for k, v in sostituzioni.items():
            testo = testo.replace(k, v)
        return testo.encode("latin-1", "replace").decode("latin-1")

    for m in messaggi:
        ruolo = "UTENTE" if m["role"] == "user" else "ASSISTENTE"
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(
            0,
            8,
            pulisci_latin1(ruolo),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )

        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(pdf.epw, 6, pulisci_latin1(m["content"]), wrapmode="CHAR")

        if m.get("modello_reale"):
            pdf.set_x(pdf.l_margin)
            pdf.set_font("Helvetica", "I", 8)
            pdf.cell(
                0,
                6,
                pulisci_latin1(f"Modello: {m['modello_reale']}"),
                new_x=XPos.LMARGIN,
                new_y=YPos.NEXT,
            )

        if m.get("fonti"):
            pdf.set_font("Helvetica", "I", 8)
            for f in m["fonti"]:
                pdf.set_x(pdf.l_margin)
                testo_fonte = f.replace("**", "").replace("_", "")
                pdf.multi_cell(
                    pdf.epw,
                    5,
                    pulisci_latin1(f"  * {testo_fonte}"),
                    wrapmode="CHAR",
                )
        pdf.ln(4)

    return bytes(pdf.output())


# --- BARRA LATERALE ---
with st.sidebar:
    
    # placeholder_limite = st.empty()
    # #st.session_state.domande_inviate += 1
    if not st.session_state.is_admin:
        rimanenti = max(0, MAX_DOMANDE_OSPITE - st.session_state.domande_inviate)
        st.caption(f"💬 Domande rimanenti: **{rimanenti}/{MAX_DOMANDE_OSPITE}**")  
    
    
    chiave_segreta = st.secrets.get("OPENROUTER_API_KEY", "")

    # Impostazioni visibili solo in modalità Admin (o se manca la API key nei Secrets)
    if st.session_state.is_admin or not chiave_segreta:
        #st.header("🔑 Configurazione")
        st.subheader("🔑 Configurazione")
        if chiave_segreta:
            api_key = chiave_segreta
            st.success("API Key caricata dai Secrets 🔒")
        else:
            api_key = st.text_input(
                "OpenRouter API Key", type="password", placeholder="sk-or-v1-..."
            )
    else:
        api_key = chiave_segreta

    if st.session_state.is_admin:
        modelli_chat = [
            "prime-intellect/intellect-4:free",
            "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
            "openrouter/free",
            "meta-llama/llama-3.3-70b-instruct:free",
            "openai/gpt-4o-mini",
            "deepseek/deepseek-chat",
            "Altro (inserisci ID manualmente)...",
        ]
        scelta_chat = st.selectbox("Modello LLM (Chat)", options=modelli_chat)

        if scelta_chat == "Altro (inserisci ID manualmente)...":
            modello_scelto = st.text_input(
                "ID Modello Chat OpenRouter",
                placeholder="es. qwen/qwen3-32b:free",
            ).strip()
        else:
            modello_scelto = scelta_chat

        modelli_emb = [
            "qwen/qwen3-embedding-8b",
            "openai/text-embedding-3-small",
            "nvidia/nemotron-3.5-embed-8b:free",
            "nvidia/nemotron-3.5-embed-1b:free",
        ]
        modello_embedding = st.selectbox("Modello Embedding", options=modelli_emb)

        soglia_similarita = st.slider(
            "🎯 Soglia minima di pertinenza",
            min_value=0.0,
            max_value=0.90,
            value=DEFAULT_SOGLIA,
            step=0.05,
            help="Scarta i blocchi di testo con similarità inferiore a questa soglia (usata solo oltre i 120.000 caratteri).",
        )

        num_blocchi = st.slider(
            "📄 Numero blocchi semantici (k)",
            min_value=2,
            max_value=12,
            value=DEFAULT_K,
            step=1,
            help="Numero di passaggi pertinenti recuperati oltre all'intestazione (usato solo oltre i 120.000 caratteri).",
        )
        st.divider()
    else:
        # Parametri nascosti predefiniti per gli utenti pubblici
        modello_scelto = DEFAULT_MOD_CHAT
        modello_embedding = DEFAULT_MOD_EMB
        soglia_similarita = DEFAULT_SOGLIA
        num_blocchi = DEFAULT_K

    # Sezione sempre visibile a tutti
    #st.header("📚 Base di Conoscenza")
    #st.subheader("📚 Base di Conoscenza")
    uploaded_files = st.file_uploader(
        f"Carica documenti — Max {MAX_MB} MB",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
        #help="Limite massimo: 10 MB per file."
    )
    #st.caption(f"ℹ️ Limite massimo: **{MAX_MB} MB** per file. I file più grandi vengono bloccati automaticamente.")

    if uploaded_files:
        file_validi = []
        for f in uploaded_files:
            if f.size > MAX_BYTES:
                st.error(
                    f"❌ **{f.name}** supera il limite di {MAX_MB} MB ({f.size / (1024 * 1024):.1f} MB) ed è stato ignorato."
                )
            else:
                file_validi.append(f)
        uploaded_files = file_validi

    escludi_biblio = st.checkbox(
        "🚫 Escludi bibliografia (References)",
        value=True,
        help="Scarta automaticamente le pagine finali di bibliografia nei paper accademici.",
    )

    indice_rag = None
    if uploaded_files:
        if not api_key:
            st.warning("Configura prima la API Key per elaborare i file.")
        else:
            files_data = [(f.name, f.getvalue()) for f in uploaded_files]
            with st.spinner("Analisi e indicizzazione dei documenti..."):
                try:
                    indice_rag = crea_indice_rag(
                        files_data,
                        api_key,
                        modello_embedding,
                        escludi_bibliografia=escludi_biblio,
                    )
                    if indice_rag:
                        if indice_rag.get("modalita_completa"):
                            st.success(
                                f"📖 Modalità Testo Completo attiva ({indice_rag['caratteri_totali']:,} caratteri ≤ 120000): nessun frammento verrà perso!"
                            )
                        else:
                            st.success(
                                f"{len(uploaded_files)} file indicizzati ({len(indice_rag['documenti'])} blocchi — {indice_rag['caratteri_totali']:,} caratteri)."
                            )
                            if (
                                st.session_state.is_admin
                                and indice_rag["modello_usato"] != modello_embedding
                            ):
                                st.info(
                                    f"⚠️ Provider primario non disponibile: indicizzato con fallback `{indice_rag['modello_usato']}`."
                                )
                            chiave_idx = f"idx_{hash(tuple((n, len(b)) for n, b in files_data))}_{indice_rag['modello_usato']}_{escludi_biblio}"
                            if not st.session_state.get(chiave_idx):
                                tok_idx = indice_rag.get("token_indicizzazione", 0)
                                st.session_state.stats["prompt_tokens"] += tok_idx
                                st.session_state.stats["costo_usd"] += (
                                    calcola_costo(
                                        indice_rag["modello_usato"], tok_idx, 0
                                    )
                                )
                                st.session_state[chiave_idx] = True
                    else:
                        st.error(
                            "Nessun testo estraibile dai documenti caricati."
                        )
                except Exception as e:
                    st.error(f"Errore durante l'indicizzazione: {e}")

    st.divider()
    #st.header("📊 Consumo Sessione")
    st.subheader("📊 Consumo Sessione")
    tot_token = (
        st.session_state.stats["prompt_tokens"]
        + st.session_state.stats["completion_tokens"]
    )
    if st.session_state.is_admin:
        col1, col2 = st.columns(2)
        col1.metric("Token totali", f"{tot_token:,}")
        col2.metric("Costo stimato", f"${st.session_state.stats['costo_usd']:.4f}")
    else:
        st.metric("Token totali", f"{tot_token:,}")

    #st.divider()
    if st.session_state.messages:
        #st.header("💾 Esporta Chat")
        st.subheader("💾 Esporta Chat")
        col_md, col_pdf = st.columns(2)
        col_md.download_button(
            "📄 Markdown",
            data=genera_markdown_chat(st.session_state.messages),
            file_name="chat_rag.md",
            mime="text/markdown",
            use_container_width=True,
        )
        col_pdf.download_button(
            "📕 PDF",
            data=genera_pdf_chat(st.session_state.messages),
            file_name="chat_rag.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

    if st.button("🗑️ Nuova conversazione", use_container_width=True):
        st.session_state.messages = []
        st.session_state.stats = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "costo_usd": 0.0,
        }
        st.rerun()

    # Pannello discreto per autenticazione / uscita Admin
    if admin_password:
        st.divider()
        if st.session_state.is_admin:
            if st.button("🔓 Esci da modalità Admin", use_container_width=True):
                st.session_state.is_admin = False
                if "admin" in st.query_params:
                    del st.query_params["admin"]
                st.rerun()
        else:
            with st.expander("🔒 Accesso Admin"):
                pwd_input = st.text_input(
                    "Password Admin", type="password", key="admin_pwd_input"
                )
                if st.button("Sblocca impostazioni", use_container_width=True):
                    if pwd_input == admin_password:
                        st.session_state.is_admin = True
                        st.rerun()
                    else:
                        st.error("Password non valida.")

# --- AREA CHAT ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("modello_reale"):
            st.caption(f"🤖 *Modello utilizzato:* `{msg['modello_reale']}`")
        if msg.get("query_ricerca"):
            st.caption(f'🔍 *Ricerca effettuata:* "{msg["query_ricerca"]}"')
        if msg.get("fonti"):
            with st.expander("📌 Fonti consultate"):
                for f in msg["fonti"]:
                    st.caption(f)

limite_raggiunto = (
    not st.session_state.is_admin
    and st.session_state.domande_inviate >= MAX_DOMANDE_OSPITE
)

if limite_raggiunto:
    st.warning(
        f"⚠️ Hai raggiunto il limite di **{MAX_DOMANDE_OSPITE} domande** per questa sessione. "
        "Ricarica la pagina per iniziare una nuova sessione."
    )

elif prompt := st.chat_input("Carica documenti e fai domande..."):
    if not api_key:
        st.warning("Configura la API Key di OpenRouter.")
        st.stop()
    if not modello_scelto:
        st.warning("Inserisci un ID modello valido.")
        st.stop()

    st.session_state.domande_inviate += 1

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    client = OpenAI(base_url=BASE_URL_OR, api_key=api_key)

    contesto_rag = ""
    fonti_trovate = []
    query_usata = None
    nessun_match_pertinente = False

    if indice_rag:
        if indice_rag.get("modalita_completa"):
            # Passa l'intero documento senza chunking né embedding
            blocchi = []
            for sez in indice_rag["sezioni_complete"]:
                blocchi.append(
                    f"[Fonte: {sez['fonte']}, {sez['riferimento']}]\n{sez['testo']}"
                )
            contesto_rag = "\n\n---\n\n".join(blocchi)
            nomi_file = list(
                dict.fromkeys(s["fonte"] for s in indice_rag["sezioni_complete"])
            )
            fonti_trovate.append(
                f"**Testo completo letto integralmente** ({', '.join(nomi_file)} — {indice_rag['caratteri_totali']:,} caratteri)"
            )
        else:
            with st.spinner("Ricerca nei documenti..."):
                query_usata = riscrivi_domanda(
                    client, modello_scelto, st.session_state.messages, prompt
                )
                documenti_rilevanti = cerca_documenti(
                    indice_rag,
                    query_usata,
                    api_key,
                    k=num_blocchi,
                    soglia_minima=soglia_similarita,
                )

            if documenti_rilevanti:
                blocchi = []
                for doc in documenti_rilevanti:
                    blocchi.append(
                        f"[Fonte: {doc['fonte']}, {doc['riferimento']}]\n{doc['testo']}"
                    )
                    fonti_trovate.append(
                        f"**{doc['fonte']}** ({doc['riferimento']} — pertinenza {doc['score']:.0%}): *{doc['testo'][:150]}...*"
                    )
                contesto_rag = "\n\n---\n\n".join(blocchi)
            else:
                nessun_match_pertinente = True

    messaggi_api = []
    if indice_rag and nessun_match_pertinente:
        messaggi_api.append({
            "role": "system",
            "content": (
                "Sei un assistente preciso. L'utente ha caricato dei documenti, ma la ricerca semantica "
                "non ha trovato alcun passaggio abbastanza pertinente rispetto alla domanda (sotto la soglia minima). "
                "Informa chiaramente l'utente in italiano che l'informazione richiesta non sembra essere presente "
                "nei documenti caricati e invitalo a riformulare la domanda."
            ),
        })
    elif contesto_rag:
        messaggi_api.append({
            "role": "system",
            "content": (
                "Sei un assistente preciso. Rispondi in italiano alla domanda dell'utente basandoti "
                "ESCLUSIVAMENTE sui seguenti documenti forniti. "
                "Cita sempre il nome del file e il riferimento (es. numero di pagina). "
                "Se l'informazione non è presente nel testo fornito, dichiaralo chiaramente.\n\n"
                f"DOCUMENTI:\n{contesto_rag}"
            ),
        })
    else:
        messaggi_api.append({
            "role": "system",
            "content": "Sei un assistente AI utile. Rispondi in italiano. (Nessun documento caricato al momento).",
        })

    # for m in st.session_state.messages:
    #     messaggi_api.append({"role": m["role"], "content": m["content"]})
    cronologia_recente = st.session_state.messages[-MAX_MESSAGGI_STORICO:]
    if cronologia_recente and cronologia_recente[0]["role"] == "assistant":
        cronologia_recente = cronologia_recente[1:]

    for m in cronologia_recente:
        messaggi_api.append({"role": m["role"], "content": m["content"]})    

    stato_stream = {"modello_reale": None, "fallback_usato": False, "usage": None}

    def stream_openrouter_con_fallback():
        catena_chat = list(
            dict.fromkeys([
                modello_scelto,
                "prime-intellect/intellect-4:free",
                "openrouter/free",
                "meta-llama/llama-3.3-70b-instruct:free",
                "google/gemini-2.5-flash",
            ])
        )
        ultimo_err = None
        for idx, candidato in enumerate(catena_chat):
            try:
                stream = client.chat.completions.create(
                    model=candidato,
                    messages=messaggi_api,
                    stream=True,
                    stream_options={"include_usage": True},
                    extra_headers=HEADERS_OR,
                )
                for chunk in stream:
                    if getattr(chunk, "model", None):
                        stato_stream["modello_reale"] = chunk.model
                    if getattr(chunk, "usage", None):
                        stato_stream["usage"] = chunk.usage
                    if chunk.choices and chunk.choices[0].delta.content:
                        yield chunk.choices[0].delta.content
                if idx > 0:
                    stato_stream["fallback_usato"] = True
                return
            except APIError as e:
                if getattr(e, "status_code", None) in (401, 403):
                    raise e
                ultimo_err = e
                time.sleep(1)
                continue
        raise ultimo_err

    with st.chat_message("assistant"):
        try:
            risposta_completa = st.write_stream(stream_openrouter_con_fallback())
        except Exception as e:
            st.error(f"Tutti i modelli hanno restituito errore: {e}")
            st.stop()

        modello_mostrato = stato_stream["modello_reale"] or modello_scelto
        if stato_stream["usage"]:
            p_tok = stato_stream["usage"].prompt_tokens or 0
            c_tok = stato_stream["usage"].completion_tokens or 0
            st.session_state.stats["prompt_tokens"] += p_tok
            st.session_state.stats["completion_tokens"] += c_tok
            st.session_state.stats["costo_usd"] += calcola_costo(
                modello_mostrato, p_tok, c_tok
            )

        if stato_stream["fallback_usato"]:
            st.caption(
                f"⚠️ *Fallback attivato — Modello utilizzato:* `{modello_mostrato}`"
            )
        else:
            st.caption(f"🤖 *Modello utilizzato:* `{modello_mostrato}`")

        if query_usata and query_usata.lower() != prompt.lower():
            st.caption(f'🔍 *Ricerca effettuata:* "{query_usata}"')
        if fonti_trovate:
            with st.expander("📌 Fonti consultate"):
                for f in fonti_trovate:
                    st.caption(f)
        elif indice_rag and nessun_match_pertinente:
            st.caption(
                "⚠️ *Nessun estratto ha superato la soglia di pertinenza.*"
            )

    st.session_state.messages.append({
        "role": "assistant",
        "content": risposta_completa,
        "modello_reale": modello_mostrato,
        "fonti": fonti_trovate,
        "query_ricerca": (
            query_usata
            if (query_usata and query_usata.lower() != prompt.lower())
            else None
        ),
    })
    st.rerun()
