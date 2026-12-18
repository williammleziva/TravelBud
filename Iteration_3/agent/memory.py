
from pathlib import Path
from uuid import uuid4

from dotenv import dotenv_values
from huggingface_hub import InferenceClient
from qdrant_client import QdrantClient, models


# 1. Hugging Face API token
PROJECT_DIR = Path(__file__).resolve().parents[1]
config = dotenv_values(PROJECT_DIR.parent / ".env")

token = (
    config.get("HF_TOKEN")
    or config.get("HUGGINGFACEHUB_API_TOKEN")
    or config.get("HUGGINGFACE_API_KEY")
)

if not token:
    raise ValueError("Hugging Face token not found.")

hf = InferenceClient(token=token)


# 2. persistent Qdrant storage
qdrant = QdrantClient(
    path=str(PROJECT_DIR / "qdrant_data")
)

COLLECTION = "travel_memory"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# 3. Create collection if it does not exist
if not qdrant.collection_exists(COLLECTION):
    qdrant.create_collection(
        collection_name=COLLECTION,
        vectors_config=models.VectorParams(
            size=384,
            distance=models.Distance.COSINE
        )
    )


# 4. Convert text into an embedding
def embed(text):
    return hf.feature_extraction(
        text,
        model=EMBEDDING_MODEL
    ).tolist()


# 5. Store a past trip
def save_trip(user_id, destination, month, year):
    text = f"Traveled to {destination} in {month} {year}."

    qdrant.upsert(
        collection_name=COLLECTION,
        points=[
            models.PointStruct(
                id=str(uuid4()),
                vector=embed(text),
                payload={
                    "user_id": user_id,
                    "type": "trip",
                    "destination": destination,
                    "month": month,
                    "year": year,
                    "text": text
                }
            )
        ]
    )

    return text


# 6. Retrieve trips for a specific user and year
def get_trips(user_id, year=None, month=None, destination=None):
    conditions = [
        models.FieldCondition(
            key="user_id",
            match=models.MatchValue(value=user_id)
        ),
        models.FieldCondition(
            key="type",
            match=models.MatchValue(value="trip")
        )
    ]

    if year is not None:
        conditions.append(
            models.FieldCondition(
                key="year",
                match=models.MatchValue(value=year)
            )
        )

    trips = []
    offset = None

    while True:
        records, offset = qdrant.scroll(
            collection_name=COLLECTION,
            scroll_filter=models.Filter(must=conditions),
            limit=100,
            offset=offset,
            with_payload=True,
            with_vectors=False
        )

        trips.extend(record.payload for record in records)

        if offset is None:
            break

    if month:
        trips = [
            trip for trip in trips
            if trip["month"].lower() == month.lower()
        ]

    if destination:
        trips = [
            trip for trip in trips
            if trip["destination"].lower() == destination.lower()
        ]

    return trips


# 7. Store a user preference
def save_preference(user_id, category, value):
    text = f"My {category} preference is {value}."

    qdrant.upsert(
        collection_name=COLLECTION,
        points=[
            models.PointStruct(
                id=str(uuid4()),
                vector=embed(text),
                payload={
                    "user_id": user_id,
                    "type": "preference",
                    "category": category,
                    "value": value,
                    "text": text
                }
            )
        ]
    )

    return text


# 8. Retrieve saved user preferences
def get_preferences(user_id):
    preferences = []
    offset = None

    while True:
        records, offset = qdrant.scroll(
            collection_name=COLLECTION,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="user_id",
                        match=models.MatchValue(value=user_id)
                    ),
                    models.FieldCondition(
                        key="type",
                        match=models.MatchValue(value="preference")
                    )
                ]
            ),
            limit=100,
            offset=offset,
            with_payload=True,
            with_vectors=False
        )

        preferences.extend(
            record.payload for record in records
        )

        if offset is None:
            break

    return preferences

