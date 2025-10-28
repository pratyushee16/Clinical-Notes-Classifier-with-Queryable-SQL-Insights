#!/usr/bin/env python3
"""
Clinical Notes Classifier with Queryable SQL Insights
- Uses BioBERT (transformers) for embeddings
- Uses scispaCy (or spaCy fallback) for entity extraction
- Uses SQLAlchemy + MySQL to store notes, entities, predictions, and correlations
- Single-file script. Provide path to CSV of clinical notes.

CSV expected columns: note_id, patient_id, note_text, [label]
label: optional integer label for severity (0,1,...). If missing, training is skipped.

Example usage:
    python clinical_pipeline.py --csv clinical_notes.csv --db mysql+pymysql://user:pass@localhost:3306/clinicdb
"""

import os
import sys
import argparse
import json
import time
from collections import Counter, defaultdict
from typing import List, Dict, Tuple

# -----------------------
# Try imports; give helpful messages if missing
# -----------------------
try:
    import pandas as pd
    import numpy as np
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    from transformers import AutoTokenizer, AutoModel
    import spacy
    from sqlalchemy import (create_engine, Column, Integer, String, Text, Float,
                            ForeignKey, Table, MetaData)
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.exc import OperationalError
except Exception as e:
    print("Missing core packages or environment not configured.")
    print("Install required packages before running:")
    print("pip install pandas numpy torch transformers spacy sqlalchemy pymysql")
    print("Optional (recommended for NER): pip install scispacy https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.1/en_core_sci_sm-0.5.1.tar.gz")
    raise

# -----------------------
# Constants / Defaults
# -----------------------
BIOBERT_MODEL = "dmis-lab/biobert-base-cased-v1.1"  # Hugging Face
EMBED_SIZE = 768
BATCH_SIZE = 8
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------
# Utilities: Data I/O
# -----------------------
def load_notes(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required = {"note_id", "patient_id", "note_text"}
    if not required.issubset(set(df.columns)):
        raise ValueError(f"CSV must have columns: {required}")
    # Ensure string types
    df['note_text'] = df['note_text'].astype(str)
    return df

# -----------------------
# NER: try scispacy, else spaCy
# -----------------------
def load_ner_model():
    # prefer scispacy if installed (better biomedical NER)
    try:
        import scispacy  # type: ignore
        # Common scispaCy model
        model_name = "en_core_sci_sm"
        try:
            nlp = spacy.load(model_name)
        except Exception:
            print(f"scispaCy base model {model_name} not found. Try: pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.1/en_core_sci_sm-0.5.1.tar.gz")
            nlp = spacy.load("en_core_web_sm")
    except Exception:
        # fallback to standard spaCy small model
        try:
            nlp = spacy.load("en_core_web_sm")
        except Exception:
            print("Downloading spaCy small model 'en_core_web_sm' (this may take a moment)...")
            import subprocess
            subprocess.check_call([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])
            nlp = spacy.load("en_core_web_sm")
    return nlp

def extract_entities(nlp, text: str) -> List[Tuple[str,str]]:
    """
    Extract entities: attempt to identify diseases, drugs, symptoms heuristically.
    If scispaCy has UMLS linking or entity labels, that's best.
    Returns list of (label, text)
    """
    doc = nlp(text)
    ents = []
    # If scispaCy gives specific labels, capture them; otherwise heuristics:
    for ent in doc.ents:
        label = ent.label_.lower()
        ent_text = ent.text.strip()
        if label in ("disease", "symptom", "drug", "chem"):
            ents.append((label, ent_text))
        else:
            # heuristic: check keywords
            l = ent_text.lower()
            if any(k in l for k in ["fever","cough","pain","nausea","headache","dyspnea","shortness"]):
                ents.append(("symptom", ent_text))
            elif any(k in l for k in ["diabetes","hypertension","cancer","infection","pneumonia","asthma","tb","stroke"]):
                ents.append(("disease", ent_text))
            elif any(k in l for k in ["mg","tablet","syrup","injection","tablet","iv","oral","aspirin","paracetamol","amoxicillin","ciprofloxacin"]):
                ents.append(("drug", ent_text))
            # else ignore
    # As fallback token-based scan for typical drug/disease words
    return ents

# -----------------------
# BioBERT embedding utilities
# -----------------------
class Embedder:
    def __init__(self, model_name=BIOBERT_MODEL, device=DEVICE):
        print("Loading tokenizer and model:", model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, do_lower_case=False)
        self.model = AutoModel.from_pretrained(model_name).to(device)
        self.device = device
        self.model.eval()

    def encode(self, texts: List[str], batch_size=16) -> np.ndarray:
        """Return embeddings (CLS token) for list of texts."""
        all_emb = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i+batch_size]
                enc = self.tokenizer(batch, padding=True, truncation=True, return_tensors="pt", max_length=512)
                input_ids = enc["input_ids"].to(self.device)
                attention_mask = enc["attention_mask"].to(self.device)
                out = self.model(input_ids=input_ids, attention_mask=attention_mask)
                # CLS token embedding (first token)
                cls_emb = out.last_hidden_state[:, 0, :].cpu().numpy()
                all_emb.append(cls_emb)
        return np.vstack(all_emb)

# -----------------------
# Simple classifier (BioBERT embeddings -> severity)
# -----------------------
class SimpleDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class Classifier(nn.Module):
    def __init__(self, in_dim=EMBED_SIZE, n_classes=2, dropout=0.2):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, n_classes)
        )

    def forward(self, x):
        return self.fc(x)

def train_classifier(X_train, y_train, X_val=None, y_val=None, epochs=5, lr=2e-4):
    n_classes = int(np.max(y_train)) + 1
    model = Classifier(in_dim=X_train.shape[1], n_classes=n_classes).to(DEVICE)
    ds_train = SimpleDataset(X_train, y_train)
    loader = DataLoader(ds_train, batch_size=BATCH_SIZE, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    for ep in range(epochs):
        model.train()
        total_loss = 0.0
        for xb, yb in loader:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * xb.shape[0]
        avg = total_loss / len(ds_train)
        print(f"Epoch {ep+1}/{epochs} - train_loss: {avg:.4f}")
        if X_val is not None:
            acc = evaluate_model(model, X_val, y_val)
            print(f"  Val Acc: {acc:.4f}")
    return model

def evaluate_model(model, X, y):
    model.eval()
    X_t = torch.tensor(X, dtype=torch.float32).to(DEVICE)
    with torch.no_grad():
        logits = model(X_t)
        preds = torch.argmax(logits, dim=1).cpu().numpy()
    acc = (preds == y).mean()
    return acc

# -----------------------
# SQL: create schema and insert functions
# -----------------------
def make_engine(db_uri: str):
    engine = create_engine(db_uri, pool_pre_ping=True)
    return engine

def create_schema(engine):
    meta = MetaData()
    notes = Table('notes', meta,
                  Column('note_id', String(100), primary_key=True),
                  Column('patient_id', String(100)),
                  Column('note_text', Text),
                  Column('prediction', Integer, nullable=True),
                  Column('prediction_prob', Float, nullable=True)
                  )
    entities = Table('entities', meta,
                     Column('id', Integer, primary_key=True, autoincrement=True),
                     Column('note_id', String(100)),
                     Column('patient_id', String(100)),
                     Column('entity_label', String(50)),
                     Column('entity_text', String(255))
                     )
    correlations = Table('disease_drug_corr', meta,
                         Column('id', Integer, primary_key=True, autoincrement=True),
                         Column('disease', String(255)),
                         Column('drug', String(255)),
                         Column('cooccurrence', Integer)
                         )
    meta.create_all(engine)
    return {'meta': meta, 'notes': notes, 'entities': entities, 'correlations': correlations}

def insert_notes_and_entities(engine, schema, df, entities_map, preds_map=None):
    conn = engine.connect()
    trans = conn.begin()
    try:
        notes_tbl = schema['notes']
        entities_tbl = schema['entities']
        for idx, row in df.iterrows():
            nid = str(row['note_id'])
            pid = str(row['patient_id'])
            text = row['note_text']
            pred = None
            predp = None
            if preds_map and nid in preds_map:
                pred, predp = preds_map[nid]
            conn.execute(notes_tbl.insert().prefix_with("IGNORE"), {
                'note_id': nid, 'patient_id': pid, 'note_text': text,
                'prediction': pred, 'prediction_prob': predp
            })
        # Insert entities
        for nid, ents in entities_map.items():
            pid = str(df.loc[df['note_id']==nid, 'patient_id'].iloc[0]) if (df['note_id']==nid).any() else None
            for label, text in ents:
                conn.execute(entities_tbl.insert(), {
                    'note_id': nid, 'patient_id': pid, 'entity_label': label, 'entity_text': text
                })
        trans.commit()
    except Exception as e:
        trans.rollback()
        raise
    finally:
        conn.close()

def compute_and_store_correlations(engine, schema):
    conn = engine.connect()
    q = schema['entities'].select()
    res = conn.execute(q).fetchall()
    # Build co-occurrence counts per note
    by_note = defaultdict(list)
    for r in res:
        by_note[r.note_id].append((r.entity_label, r.entity_text))
    # for each note, find diseases and drugs and count pair occurrences
    pairs = Counter()
    for nid, entlist in by_note.items():
        diseases = {t.lower() for l,t in entlist if l=='disease'}
        drugs = {t.lower() for l,t in entlist if l=='drug'}
        for d in diseases:
            for dr in drugs:
                pairs[(d, dr)] += 1
    # insert/update into correlations table
    trans = conn.begin()
    try:
        corr_tbl = schema['disease_drug_corr']
        # clear existing for simplicity
        conn.execute(corr_tbl.delete())
        for (d, dr), count in pairs.items():
            conn.execute(corr_tbl.insert(), {'disease': d, 'drug': dr, 'cooccurrence': int(count)})
        trans.commit()
    except Exception:
        trans.rollback()
        raise
    finally:
        conn.close()

# -----------------------
# Query utilities
# -----------------------
def query_disease_drug(engine, top_n=20):
    conn = engine.connect()
    res = conn.execute("SELECT disease, drug, cooccurrence FROM disease_drug_corr ORDER BY cooccurrence DESC LIMIT %s" % top_n).fetchall()
    conn.close()
    return res

def patient_summary(engine, patient_id: str, limit=50):
    conn = engine.connect()
    notes = conn.execute("SELECT note_id, note_text, prediction FROM notes WHERE patient_id = %s LIMIT %s" % (repr(patient_id), limit)).fetchall()
    ents = conn.execute("SELECT entity_label, entity_text FROM entities WHERE patient_id = %s" % repr(patient_id)).fetchall()
    conn.close()
    return notes, ents

# -----------------------
# Main pipeline
# -----------------------
def main(args):
    print("Loading notes CSV...")
    df = load_notes(args.csv)
    nlp = load_ner_model()
    print("Extracting entities via spaCy/scispaCy...")
    entities_map = {}
    for idx, row in df.iterrows():
        nid = str(row['note_id'])
        text = row['note_text']
        ents = extract_entities(nlp, text)
        entities_map[nid] = ents

    print(f"Found entities in {sum(1 for v in entities_map.values() if v)} notes.")

    # embeddings & optional training
    embedder = Embedder(device=DEVICE)
    texts = df['note_text'].tolist()
    print("Computing BioBERT embeddings (this can be slow)...")
    embeddings = embedder.encode(texts, batch_size=8)
    print("Embeddings shape:", embeddings.shape)

    preds_map = {}
    if 'label' in df.columns and not df['label'].isnull().all():
        print("Labels found. Training classifier...")
        # simple train/val split
        labeled = df.dropna(subset=['label']).reset_index(drop=True)
        y = labeled['label'].astype(int).to_numpy()
        X = embeddings[labeled.index.values]  # align indices
        # split
        from sklearn.model_selection import train_test_split
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        model = train_classifier(X_train, y_train, X_val, y_val, epochs=args.epochs, lr=args.lr)
        # predict for all notes
        model.eval()
        with torch.no_grad():
            X_all = torch.tensor(embeddings, dtype=torch.float32).to(DEVICE)
            logits = model(X_all)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = np.argmax(probs, axis=1)
            probs_max = probs.max(axis=1)
        for nid, p, pp in zip(df['note_id'].astype(str).tolist(), preds.tolist(), probs_max.tolist()):
            preds_map[nid] = (int(p), float(pp))
        acc = evaluate_model(model, X_val, y_val)
        print(f"Validation accuracy (final): {acc:.4f}")
    else:
        print("No labels provided; skipping classifier training. Will not store predictions.")

    # Connect to MySQL and create schema
    print("Connecting to DB:", args.db)
    engine = make_engine(args.db)
    try:
        schema = create_schema(engine)
    except OperationalError as e:
        print("DB connection failed or insufficient privileges to create schema.")
        raise

    print("Inserting notes and entities into DB...")
    insert_notes_and_entities(engine, schema, df, entities_map, preds_map if preds_map else None)
    print("Computing disease-drug correlations and storing...")
    compute_and_store_correlations(engine, schema)
    print("Done. Example top disease-drug pairs:")
    top = query_disease_drug(engine, top_n=10)
    for r in top:
        print(r)

    print("You can query patient summaries. Example for patient_id='{}':".format(df['patient_id'].iloc[0]))
    notes, ents = patient_summary(engine, str(df['patient_id'].iloc[0]), limit=10)
    print("Notes:", notes[:2])
    print("Entities:", ents[:10])

# -----------------------
# CLI
# -----------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clinical Notes -> BioBERT embeddings -> NER -> MySQL")
    parser.add_argument("--csv", required=True, help="CSV file of clinical notes (note_id, patient_id, note_text, [label])")
    parser.add_argument("--db", required=True, help="SQLAlchemy DB URI for MySQL, e.g. mysql+pymysql://user:pass@localhost:3306/clinicdb")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()
    start = time.time()
    main(args)
    print("Total time:", time.time()-start)
