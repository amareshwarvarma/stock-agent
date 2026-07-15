import re
from dataclasses import dataclass

import bcrypt
from sqlalchemy.exc import IntegrityError

from src.db import SessionLocal, User

USERNAME_MIN_LENGTH = 8
USERNAME_MAX_LENGTH = 20
PASSWORD_MIN_LENGTH = 8
NAME_MIN_LENGTH = 2
NAME_MAX_LENGTH = 20


@dataclass
class AuthUser:
    id: int
    username: str
    name: str


def validate_username(username: str) -> None:
    if not (USERNAME_MIN_LENGTH <= len(username) <= USERNAME_MAX_LENGTH):
        raise ValueError(
            f"Username must be between {USERNAME_MIN_LENGTH} and {USERNAME_MAX_LENGTH} characters."
        )


def validate_password(password: str) -> None:
    if len(password) < PASSWORD_MIN_LENGTH:
        raise ValueError(f"Password must be at least {PASSWORD_MIN_LENGTH} characters.")
    if not re.search(r"[a-z]", password):
        raise ValueError("Password must contain at least one lowercase letter.")
    if not re.search(r"[A-Z]", password):
        raise ValueError("Password must contain at least one uppercase letter.")
    if not re.search(r"\d", password):
        raise ValueError("Password must contain at least one digit.")
    if not re.search(r"[^\w\s]", password):
        raise ValueError("Password must contain at least one symbol.")


def validate_name(name: str) -> None:
    if not (NAME_MIN_LENGTH <= len(name) <= NAME_MAX_LENGTH):
        raise ValueError(
            f"Name must be between {NAME_MIN_LENGTH} and {NAME_MAX_LENGTH} characters."
        )


def register_user(username: str, password: str, name: str) -> AuthUser:
    validate_username(username)
    validate_password(password)
    validate_name(name)
    password_hash = bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()
    with SessionLocal() as session:
        user = User(username=username, name=name, password_hash=password_hash)
        session.add(user)
        try:
            session.commit()
        except IntegrityError as e:
            session.rollback()
            raise ValueError(f"Username '{username}' is already taken.") from e
        return AuthUser(id=user.id, username=user.username, name=user.name)


def authenticate_user(username: str, password: str) -> AuthUser | None:
    with SessionLocal() as session:
        user = session.query(User).filter_by(username=username).first()
        if user is None:
            return None
        if not bcrypt.checkpw(password.encode(), user.password_hash.encode()):
            return None
        return AuthUser(id=user.id, username=user.username, name=user.name)
