
from pathlib import Path
from contextlib import closing
from datetime import datetime
import sqlite3

import pandas as pd


# ============================================================
# 1. CHEMINS DU PROJET
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

EXCEL_PATH = BASE_DIR / "data" / "raw" / "patients.xlsx"
DATABASE_PATH = BASE_DIR / "data" / "patients.db"

TABLE_NAME = "patients"
STAGING_TABLE = "patients_staging"

SQLITE_TIMEOUT = 30


# ============================================================
# 2. COLONNES CLINIQUES
# ============================================================

CLINICAL_COLUMNS = [
    # Identification du patient
    "PatientID",
    "Sex",
    "AgeCategory",

    # Santé générale
    "GeneralHealth",
    "HeightInMeters",
    "WeightInKilograms",
    "BMI",

    # Antécédents médicaux
    "HadHeartAttack",
    "HadAngina",
    "HadStroke",
    "HadAsthma",
    "HadSkinCancer",
    "HadCOPD",
    "HadDepressiveDisorder",
    "HadKidneyDisease",
    "HadArthritis",
    "HadDiabetes",

    # Autonomie fonctionnelle
    "DifficultyWalking",
    "DifficultyDressingBathing",
    "DifficultyErrands",
    "DifficultyConcentrating",
    "DeafOrHardOfHearing",
    "BlindOrVisionDifficulty",

    # Lifestyle
    "SmokerStatus",
    "ECigaretteUsage",
    "AlcoholDrinkers"
]


# ============================================================
# 3. CHARGEMENT DU DATASET ORIGINAL
# ============================================================

def load_excel():
    """Charge le jeu de données Excel original."""

    print("\n[1/5] Loading original Excel dataset...")

    if not EXCEL_PATH.exists():
        raise FileNotFoundError(
            f"Excel file not found: {EXCEL_PATH}"
        )

    df = pd.read_excel(
        EXCEL_PATH,
        engine="openpyxl"
    )

    if df.empty:
        raise ValueError("The Excel dataset is empty.")

    print(
        f"Original dataset: {df.shape[0]} rows, "
        f"{df.shape[1]} columns"
    )

    return df


# ============================================================
# 4. PRÉPARATION DU DATASET CLINIQUE
# ============================================================

def prepare_clinical_dataset(df):
    """Sélectionne et valide les 26 variables cliniques."""

    print("\n[2/5] Preparing clinical dataset...")

    missing_columns = [
        col for col in CLINICAL_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    excluded_columns = [
        col for col in df.columns
        if col not in CLINICAL_COLUMNS
    ]

    df_clinical = df[CLINICAL_COLUMNS].copy()

    print(f"\nSelected columns: {len(CLINICAL_COLUMNS)}")
    for col in CLINICAL_COLUMNS:
        print(f"- {col}")

    print(f"\nExcluded columns: {len(excluded_columns)}")
    for col in excluded_columns:
        print(f"- {col}")

    # Vérification du PatientID
    if df_clinical["PatientID"].isna().any():
        raise ValueError("PatientID contains missing values.")

    duplicate_ids = df_clinical["PatientID"].duplicated().sum()

    if duplicate_ids > 0:
        raise ValueError(
            f"{duplicate_ids} duplicate PatientID values detected."
        )

    print("\nDuplicate PatientID values: 0")

    # Signale les valeurs manquantes sans supprimer de lignes
    missing = df_clinical.isnull().sum()
    missing = missing[missing > 0]

    print("\nMissing values:")

    if missing.empty:
        print("Aucune valeur manquante détectée.")
    else:
        print(missing)

    print(
        f"\nClinical dataset prepared: "
        f"{df_clinical.shape[0]} rows, "
        f"{df_clinical.shape[1]} columns"
    )

    return df_clinical


# ============================================================
# 5. SAUVEGARDE DE LA BASE EXISTANTE
# ============================================================

def backup_database():
    """Crée une sauvegarde cohérente (SQLite) de la base existante."""

    if not DATABASE_PATH.exists():
        print("\nNo previous database to back up.")
        return None

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    backup_path = DATABASE_PATH.with_name(
        f"patients_backup_{timestamp}.db"
    )

    try:
        with closing(
            sqlite3.connect(
                DATABASE_PATH,
                timeout=SQLITE_TIMEOUT
            )
        ) as source:

            with closing(
                sqlite3.connect(
                    backup_path,
                    timeout=SQLITE_TIMEOUT
                )
            ) as destination:

                source.backup(destination)

        print("\nPrevious database backed up:")
        print(backup_path)

        return backup_path

    except sqlite3.Error as error:
        if backup_path.exists():
            backup_path.unlink()

        raise RuntimeError(
            f"Database backup failed: {error}. "
            "Close any application using patients.db."
        ) from error


# ============================================================
# 6. IMPORT DANS SQLITE VIA UNE TABLE DE TRANSIT
# ============================================================

def import_to_sqlite(df_clinical):
    """
    Importe d'abord les données dans une table de transit.
    Remplace la table de production uniquement après validation.
    """

    print("\n[3/5] Importing clinical dataset into SQLite...")

    DATABASE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Sauvegarde de la base actuelle avant toute modification
    backup_database()

    try:
        with closing(
            sqlite3.connect(
                DATABASE_PATH,
                timeout=SQLITE_TIMEOUT
            )
        ) as connection:

            connection.execute(
                f"PRAGMA busy_timeout = {SQLITE_TIMEOUT * 1000}"
            )

            # Création ou remplacement de la table de transit
            df_clinical.to_sql(
                name=STAGING_TABLE,
                con=connection,
                if_exists="replace",
                index=False,
                chunksize=5000
            )

            # Vérification de la table de transit avant de remplacer patients
            staging_count = connection.execute(
                f"SELECT COUNT(*) FROM {STAGING_TABLE}"
            ).fetchone()[0]

            staging_columns = [
                row[1]
                for row in connection.execute(
                    f"PRAGMA table_info({STAGING_TABLE})"
                ).fetchall()
            ]

            if staging_count != len(df_clinical):
                raise ValueError(
                    "Staging table row count does not match source."
                )

            if staging_columns != CLINICAL_COLUMNS:
                raise ValueError(
                    "Staging table columns do not match expected schema."
                )

            print(f"Lignes de transit vérifiées : {staging_count}")
            print(f"Colonnes de transit vérifiées : {len(staging_columns)}")

            # Remplacement de la table de production en une seule transaction
            connection.execute("BEGIN IMMEDIATE")

            try:
                connection.execute(
                    f"DROP TABLE IF EXISTS {TABLE_NAME}"
                )

                connection.execute(
                    f"ALTER TABLE {STAGING_TABLE} "
                    f"RENAME TO {TABLE_NAME}"
                )

                connection.commit()

            except Exception:
                connection.rollback()
                raise

        print("\nClinical table successfully updated.")

        return True

    except Exception as error:
        raise RuntimeError(
            f"SQLite import failed: {error}. "
            "The previous database backup has been preserved."
        ) from error


# ============================================================
# 7. VÉRIFICATION DE LA BASE FINALE
# ============================================================

def verify_database(expected_rows):
    """Vérifie la base SQLite finale."""

    print("\n[4/5] Verifying final database...")

    with closing(
        sqlite3.connect(
            DATABASE_PATH,
            timeout=SQLITE_TIMEOUT
        )
    ) as connection:

        tables = pd.read_sql_query(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
            """,
            connection
        )

        print("\nAvailable tables:")
        print(tables)

        columns = [
            row[1]
            for row in connection.execute(
                f"PRAGMA table_info({TABLE_NAME})"
            ).fetchall()
        ]

        total = connection.execute(
            f"SELECT COUNT(*) FROM {TABLE_NAME}"
        ).fetchone()[0]

        if columns != CLINICAL_COLUMNS:
            raise ValueError(
                "Final database columns do not match expected schema."
            )

        if total != expected_rows:
            raise ValueError(
                f"Expected {expected_rows} rows, found {total}."
            )

        print(f"\nNumber of columns: {len(columns)}")
        print(f"Nombre de patients : {total}")

        print("\nFirst 5 records:")

        preview = pd.read_sql_query(
            f"SELECT * FROM {TABLE_NAME} LIMIT 5",
            connection
        )

        print(preview.to_string(index=False))

    print("\nDatabase verification successful.")


# ============================================================
# 8. MAIN
# ============================================================

def main():

    print("=" * 55)
    print("       MEDASSIST - CLINICAL DATA INGESTION")
    print("=" * 55)

    try:
        # Étape 1 : chargement des données originales
        df = load_excel()

        # Étape 2 : sélection des variables cliniques
        df_clinical = prepare_clinical_dataset(df)

        # Confirmation avant de remplacer la table de production
        if DATABASE_PATH.exists():

            answer = input(
                "\nThe existing patients table will be replaced. "
                "A backup will be created. Continue? (yes/no): "
            )

            if answer.strip().lower() != "yes":
                print("\nImport cancelled.")
                return

        # Étape 3 : import des données sélectionnées
        import_to_sqlite(df_clinical)

        # Étape 4 : vérification de la base finale
        verify_database(
            expected_rows=len(df_clinical)
        )

        print("\n[5/5] INGESTION SUCCESSFUL")

        print("\nOriginal Excel file remains unchanged.")
        print("SQLite now contains the 26 selected clinical columns.")

    except Exception as error:

        print(f"\nINGESTION ERROR: {error}")


if __name__ == "__main__":
    main()
