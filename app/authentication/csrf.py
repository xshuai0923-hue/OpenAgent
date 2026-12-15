"""Framework-neutral same-origin validation."""

from dataclasses import dataclass
from urllib.parse import SplitResult, urlsplit

__all__: tuple[str, ...] = ()


def _canonical_origin(value: str) -> str:
    parsed = urlsplit(value)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("invalid origin")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("invalid origin") from exc
    default_port = 80 if parsed.scheme == "http" else 443
    host = parsed.hostname.lower()
    if ":" in host:
        host = f"[{host}]"
    authority = host if port in {None, default_port} else f"{host}:{port}"
    return SplitResult(parsed.scheme, authority, "", "", "").geturl()


@dataclass(frozen=True)
class _OriginPolicy:
    """Validate exact browser origin evidence."""

    canonical_origin: str

    @classmethod
    def from_value(cls, value: str) -> "_OriginPolicy":
        canonical = _canonical_origin(value)
        if canonical.startswith("http://") and canonical != "http://127.0.0.1:8000":
            raise ValueError("non-loopback HTTP origin")
        return cls(canonical_origin=canonical)

    @property
    def secure_cookie(self) -> bool:
        return self.canonical_origin.startswith("https://")

    def accepts(self, origins: list[str], fetch_sites: list[str]) -> bool:
        if len(origins) != 1 or origins[0] == "null":
            return False
        try:
            if _canonical_origin(origins[0]) != self.canonical_origin:
                return False
        except ValueError:
            return False
        return not fetch_sites or fetch_sites == ["same-origin"]
