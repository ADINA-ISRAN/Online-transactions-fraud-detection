import os

BASE = os.path.abspath(os.path.dirname(__file__))
INSTANCE = os.path.join(BASE, "instance")
USERS = os.path.join(INSTANCE, "users")
DB = os.path.join(INSTANCE, "history.db")

SECRET = os.environ.get("SECRET_KEY", "change-this-secret-in-production")
MAX_UPLOAD_MB = 200
MAX_STORE_ROWS = 500_000     # datasets larger than this are randomly sampled on upload
MAX_TRAIN_ROWS = 200_000     # stratified sample used for model training
MAX_BULK_ROWS = 100_000
MAX_DB_BULK_ROWS = 5_000     # bulk predictions saved to history per upload

REQUIRED = ["type", "amount", "oldbalanceOrg", "newbalanceOrig"]
LABEL = "isFraud"
THRESHOLD = 0.5              # decision threshold for FRAUD
RISK_LOW, RISK_HIGH = 0.30, 0.70
