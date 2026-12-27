# 📄 Assistente Documentale RAG con Streamlit & OpenRouter

Un'applicazione web interattiva costruita in **Python** e **Streamlit** che permette di caricare documenti (`.pdf`, `.docx`, `.txt`, `.md`) e conversare con il loro contenuto tramite modelli linguistici su **OpenRouter**, con citazione puntuale delle fonti e delle pagine.

---

## ✨ Caratteristiche principali

* **Architettura Ibrida (Full-Text vs RAG):**
  * **Sotto i 120.000 caratteri (~30-40 pagine):** passa l'intero testo nel contesto per evitare qualsiasi perdita di informazioni e risparmiare chiamate API.
  * **Oltre i 120.000 caratteri:** attiva automaticamente la pipeline RAG con chunking semantico (rispettando punteggiatura e spazi), filtro automatico delle bibliografie e ricerca vettoriale in memoria tramite **NumPy** (*Cosine Similarity*), includendo sempre i blocchi iniziali di contesto di ogni file.
* **Resilienza e Catena di Fallback:** sia per la generazione degli *embeddings* che per le risposte in *streaming*, l'app passa automaticamente a modelli secondari in caso di errori di rete, rate-limit (429) o indisponibilità dei provider.
* **Supporto Multi-Formato:** estrazione testo da **PDF** (con riferimento pagina), **Word (`.docx`)** incluse le tabelle, **Text (`.txt`)** e **Markdown (`.md`)** con controllo dimensione massima (10 MB per file).
* **Riscrittura Contestuale delle Domande:** nelle conversazioni multi-turno, riformula automaticamente le domande di follow-up per renderle auto-esplicative prima della ricerca semantica.
* **Modalità Pubblica & Admin:**
  * **Utenti Ospiti:** interfaccia pulita con limite di messaggi per sessione e cooldown anti-spam configurabili.
  * **Modalità Admin:** protetta da password (via Secrets o parametro URL `?admin=...`), sblocca la selezione dei modelli, l'inserimento manuale dell'API Key e il monitoraggio dei costi stimati in USD.
* **Esportazione Conversazioni:** permette di scaricare l'intera chat, complete di fonti citate, sia in formato **Markdown (`.md`)** che **PDF (`.pdf`)**.

---

## 🛠️ Stack Tecnologico

* **Frontend & State Management:** [Streamlit](https://streamlit.io)
* **LLM & Embeddings API:** [OpenRouter](https://openrouter.ai) (tramite client ufficiale `openai`)
* **Calcolo Vettoriale:** `numpy` (indice in RAM con cache `@st.cache_data`)
* **Parsing & Export Documenti:** `pypdf`, `python-docx`, `fpdf2`

---

## 🚀 Installazione e Avvio Locale

### 1. Clona il repository
```bash
git clone https://github.com
cd TUO-REPOSITORY
```

### 2. Crea un ambiente virtuale e installa le dipendenze
```bash
python -m venv venv
source venv/bin/activate  # Su Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configura i Secrets
Crea una cartella `.streamlit` nella root del progetto e aggiungi un file `secrets.toml`:
```bash
mkdir -p .streamlit
```
Inserisci al suo interno la tua API Key di OpenRouter e una password per la modalità Admin:
```toml
OPENROUTER_API_KEY = "sk-or-v1-xxxxxxxxxxxxxxxxxxxxxxxx"
ADMIN_PASSWORD = "la-tua-password-segreta"
```
> ⚠️ **Nota:** Assicurati che `.streamlit/secrets.toml` sia inserito nel tuo file `.gitignore` per non pubblicare mai le tue chiavi su GitHub.

### 4. Avvia l'applicazione
```bash
streamlit run app.py
```

---

## 📦 Esempio di `requirements.txt`

```text
streamlit
openai
numpy
pypdf
python-docx
fpdf2
```

---

## ☁️ Deploy su Streamlit Community Cloud

1. Carica il codice su un repository GitHub (assicurandoti che il file principale sia rinominato es. `app.py`).
2. Vai su [share.streamlit.io](https://streamlit.io) e collega il tuo repository.
3. Prima di avviare il deploy, vai su **Advanced settings → Secrets** e incolla il contenuto del tuo `secrets.toml` (`OPENROUTER_API_KEY` e `ADMIN_PASSWORD`).
4. Avvia il deploy: l'app sarà online in pochi minuti.

---

## 🔒 Sicurezza e Limiti Anti-Abuso

Per proteggere il credito API quando l'app è condivisa pubblicamente:
* Gli utenti non autenticati possono inviare un numero massimo di domande per sessione (`MAX_DOMANDE_OSPITE = 15`).
* È attivo un intervallo minimo tra due richieste consecutive (`COOLDOWN_SECONDI = 3`).
* Lo storico inviato all'LLM è limitato agli ultimi `8` messaggi per contenere il consumo di token.
