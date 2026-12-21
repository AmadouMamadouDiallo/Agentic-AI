<div align="center">

# 🩺 MedAssist

### Assistant IA multi-agents pour la synthèse d'informations de santé patient

*Planner · Writer · Verifier · Corrector, orchestrés par LangGraph, avec validation humaine obligatoire avant tout export*

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-multi--agents-1C3C3C)
![Ollama](https://img.shields.io/badge/Ollama-Mistral-000000)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-lecture%20seule-003B57?logo=sqlite&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-RAG-orange)

</div>

---

## 📌 En bref

**MedAssist** est une application locale, basée sur des LLM et plusieurs agents spécialisés, qui aide un professionnel de santé à relire les informations d'un patient contenues dans un dataset structuré.

L'utilisateur choisit un patient et formule une demande. MedAssist récupère alors les données utiles, les analyse et produit un **rapport descriptif structuré en 8 sections**. Ce rapport est **vérifié automatiquement**, **corrigé** si besoin, puis **soumis à un médecin** qui l'approuve, demande une révision ou le rejette. Le PDF final n'est généré qu'après une **approbation explicite**.

> ⚠️ **MedAssist est un prototype académique d'aide à la synthèse d'informations.** Il ne pose aucun diagnostic, ne prescrit rien, ne recommande aucun traitement et ne remplace pas le jugement clinique. Il n'invente jamais une information patient : ce qui manque reste explicitement signalé comme manquant.

---

## ✨ Fonctionnalités

- 🔎 **Recherche et sélection d'un patient** depuis l'interface Streamlit
- 🗄️ **Lecture seule** des dossiers patients dans SQLite : les données sources ne sont jamais modifiées
- 🤖 **Quatre agents spécialisés** :
  - **Planner** : interprète la demande et choisit les outils nécessaires
  - **Writer** : rédige la synthèse structurée à partir des données récupérées
  - **Verifier** : contrôle les sections obligatoires, l'identité du patient, la traçabilité et les règles de sécurité
  - **Corrector** : reconstruit un rapport invalide à partir des données fiables, puis le renvoie au Verifier
- 📚 **RAG avec ChromaDB**, utilisé uniquement pour le **style de rédaction**, jamais comme source de faits patient
- 🧾 **Traçabilité de chaque affirmation** jusqu'au champ source
- 👨‍⚕️ **Humain dans la boucle** : approbation, demande de révision ou rejet
- 📄 **Aperçu PDF provisoire** pendant la relecture, et **PDF final** uniquement après approbation
- 📊 **Bancs d'évaluation** (JSON/CSV), y compris des scénarios adversariaux

---

## 🏗️ Architecture

<img width="2400" height="2476" alt="Architecture agentique détaillée" src="https://github.com/user-attachments/assets/ef39d02d-3940-44c4-bcfe-328b1b7778a0" />

### Déroulé du workflow

```text
Utilisateur
  │
  ▼
Interface Streamlit : recherche du patient + demande
  │
  ▼
Orchestrateur LangGraph (StateGraph à état partagé)
  │
  ▼
Planner ─────► Outils patient ─────► SQLite (lecture seule)
  │                                     │
  │                               Données récupérées
  │                                     │
  ▼                                     ▼
Writer ◄─────────────────────── RAG / ChromaDB (style uniquement)
  │
  ▼
Verifier
  │
  ├── valide ────────────────────────────────┐
  │                                          │
  └── invalide ──► Corrector ──► Verifier ───┤
                                             ▼
                                  Relecture médicale (interruption)
                                             │
                     ┌───────────────────────┼───────────────────────┐
                     ▼                       ▼                       ▼
                 Approuver           Demander une révision        Rejeter
                     │                       │                       │
                     ▼                       ▼                       ▼
               Export PDF final      Révision + nouvelle       Arrêt, aucun
                                       vérification               export
```

### Bases de données

<img width="844" height="395" alt="Bases de données" src="https://github.com/user-attachments/assets/1a633951-cdf7-422d-8d56-3382c6064d1d" />

### Outils à disposition des agents

| Outil | Rôle |
|---|---|
| `patient_lookup` | Identifier et récupérer le patient sélectionné |
| `get_history` | Récupérer l'historique déclaré (conditions, difficultés fonctionnelles, mode de vie) |
| `get_lab_results` | Récupérer les informations de laboratoire disponibles |
| `get_medications` | Récupérer les informations sur les médicaments |
| `data_analysis` | Calculer des indicateurs descriptifs (IMC, comptages…) |
| `validate_data` | Contrôler la qualité et la cohérence des données |
| `export_report` | Générer le PDF final, **uniquement après approbation** |

### 🔒 Les quatre barrières avant l'export

1. L'export doit avoir été **explicitement demandé**
2. Le rapport doit **exister**
3. Le Verifier déterministe est **relancé juste avant l'export**
4. Seul le nœud d'export protégé transmet `physician_approved=True`

En cas de doute, le système **bloque** (principe *fail closed*).

---

## 🧰 Stack technique

| Couche | Technologie | Rôle |
|---|---|---|
| Langage | Python 3.11 | Logique applicative, agents, outils, évaluation |
| LLM local | Ollama + **Mistral** | Planification et génération |
| Orchestration | LangGraph | État, nœuds, routage conditionnel, interruption/reprise |
| Données structurées | SQLite | Accès en lecture seule aux dossiers patients |
| RAG | ChromaDB + `all-MiniLM-L6-v2` | Indexation et récupération des profils de style |
| Interface | Streamlit | Sélection du patient, relecture, décisions médicales |
| PDF | ReportLab | Génération des PDF provisoires et finaux |
| Évaluation | Scripts Python, JSON, CSV | Benchmarks et métriques |

---

## 🚀 Installation et lancement

Les commandes ci-dessous sont données pour Windows PowerShell, à lancer depuis la racine du dépôt.

### 1. Créer l'environnement virtuel

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

> Sous macOS/Linux : `python3 -m venv .venv && source .venv/bin/activate`

### 2. Installer les dépendances

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Installer Ollama et télécharger le modèle

Installez Ollama depuis [ollama.com](https://ollama.com), lancez-le, puis :

```powershell
ollama pull mistral
```

### 4. Préparer les données locales

Placez le dataset source dans `data/raw/patients.xlsx` et les documents de référence dans `data/medical_reports/`, puis lancez :

```powershell
python scripts/ingest_data.py
```

Cette étape crée la base SQLite locale (avec sauvegarde de l'ancienne base et import via une table de transit).

### 5. Lancer MedAssist

```powershell
streamlit run app/streamlit_app.py
```

Ouvrez ensuite l'adresse affichée dans le terminal (en général `http://localhost:8501`).

---

## 📊 Évaluation

Le projet évalue séparément la **validité technique**, la **robustesse du workflow** et l'**acceptation humaine**.

### Benchmark Mistral (10 patients)

| Métrique | Résultat |
|---|---:|
| Rapports générés | **10/10** |
| Validité technique dès le premier passage | **100 %** |
| Traçabilité des affirmations | **100 %** |
| Respect des 8 sections obligatoires | **100 %** |

### Évaluation adversariale du Corrector (10 patients × 5 scénarios)

| Métrique | Résultat |
|---|---:|
| Scénarios adversariaux | **50** |
| Problèmes détectés par le Verifier | **50/50 (100 %)** |
| Rapports invalides récupérés et revérifiés | **50/50 (100 %)** |
| Erreurs du Corrector | **0** |

### Tests d'intégration LangGraph

1. Rapport valide → approbation médicale → export PDF final
2. Rapport invalide → correction → nouvelle vérification → approbation → export PDF final
3. Rejet par le médecin → export bloqué

```powershell
python -m pytest tests/
python Evaluation/evaluate_agent.py --model mistral --limit 10 --revisions --adversarial
```

> Ces résultats portent sur les scénarios testés (données synthétiques). Ils ne constituent pas une validation clinique.

---

## 📁 Structure du projet

```text
Agentic-AI/
├── app/
│   └── streamlit_app.py          # Interface utilisateur
├── src/
│   ├── agents/                   # Planner, Writer, Verifier, Corrector
│   ├── orchestrator/             # Graphe LangGraph et état partagé
│   ├── tools/                    # Outils patient, analyse, validation, export PDF
│   ├── rag/                      # Chargement, embeddings, recherche ChromaDB
│   ├── synthetic/                # Données de démonstration synthétiques
│   ├── config.py
│   └── llm.py
├── scripts/                      # Ingestion des données, profils de style
├── Evaluation/                   # Bancs d'évaluation et tests adversariaux
├── tests/                        # Tests d'intégration et scénarios
├── AI_Usage_Declaration          # Prompts de développement utilisés
└── requirements.txt
```

---

## 🛡️ Principes de sécurité des données

- Utiliser uniquement des données **synthétiques ou autorisées**, jamais de données confidentielles
- Le dataset patient d'origine reste **immuable** ; les outils y accèdent en lecture seule
- Les documents de référence du RAG ne sont **jamais** une preuve qu'un fait est vrai pour un patient
- Une information manquante reste **explicitement manquante** : elle n'est ni devinée ni imputée
- Une réponse réussie du LLM ne suffit pas pour exporter : il faut **la vérification déterministe et l'approbation humaine**

---

## 🧯 Dépannage

| Problème | Solution |
|---|---|
| Erreur de connexion Ollama | Vérifiez qu'Ollama tourne et que le modèle configuré apparaît dans `ollama list` |
| Modèle introuvable | `ollama pull mistral` |
| Module Python manquant | Activez `.venv` et relancez `pip install -r requirements.txt` |
| Base de données introuvable | Placez le fichier source dans `data/raw/` et relancez `scripts/ingest_data.py` |
| Aucun patient dans la recherche | Vérifiez que la base a été créée et que les identités patients sont enregistrées |
| Export PDF bloqué | Le rapport doit être vérifié **et** explicitement approuvé |

---

## ⚠️ Limites

MedAssist est un **prototype académique**, pas un dispositif médical certifié ni un système validé cliniquement. Les contrôles automatiques ne détectent que les erreurs couvertes par leurs règles et leurs tests. La relecture humaine reste obligatoire.

---

<div align="center">

Réalisé par **Amadou Diallo**

</div>
