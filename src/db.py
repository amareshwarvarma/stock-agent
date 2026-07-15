import os
import uuid
from datetime import datetime, timezone

from dotenv import load_dotenv
from sqlalchemy import Column, DateTime, ForeignKey, Integer, String, Text, create_engine, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import declarative_base, sessionmaker

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise RuntimeError("DATABASE_URL is missing. Add it to your .env file.")

engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True)
    username = Column(String, unique=True, nullable=False, index=True)
    name = Column(String, nullable=False)
    password_hash = Column(String, nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


class Conversation(Base):
    __tablename__ = "conversations"

    id = Column(Integer, primary_key=True)
    session_id = Column(String, nullable=False, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    question = Column(Text, nullable=False)
    answer = Column(Text, nullable=False)
    tickers = Column(String, nullable=True)
    tool_calls = Column(JSONB, nullable=True)
    model = Column(String, nullable=True)


Base.metadata.create_all(engine)

# Patches tables created before the `users`/`user_id` columns existed.
with engine.begin() as conn:
    conn.execute(text("ALTER TABLE conversations ADD COLUMN IF NOT EXISTS user_id INTEGER REFERENCES users(id)"))


def new_session_id() -> str:
    return str(uuid.uuid4())


def log_turn(
    session_id: str,
    question: str,
    answer: str,
    tickers: list[str] | None = None,
    tool_calls: list[dict] | None = None,
    model: str | None = None,
    user_id: int | None = None,
) -> None:
    with SessionLocal() as session:
        session.add(
            Conversation(
                session_id=session_id,
                user_id=user_id,
                question=question,
                answer=answer,
                tickers=", ".join(tickers) if tickers else None,
                tool_calls=tool_calls or None,
                model=model,
            )
        )
        session.commit()
