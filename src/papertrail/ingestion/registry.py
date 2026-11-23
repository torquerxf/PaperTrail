"""A small name -> class registry used for parsers and chunkers.

New implementations register themselves with a decorator and are then
selectable by name from config, without touching the pipeline or the API.
"""

from typing import Any, Callable, Generic, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    def __init__(self, kind: str):
        self.kind = kind
        self._items: dict[str, type[T]] = {}

    def register(self, name: str) -> Callable[[type[T]], type[T]]:
        def decorator(cls: type[T]) -> type[T]:
            if name in self._items:
                raise ValueError(f"{self.kind} '{name}' is already registered")
            self._items[name] = cls
            cls.name = name  # type: ignore[attr-defined]
            return cls

        return decorator

    def create(self, name: str, **kwargs: Any) -> T:
        try:
            cls = self._items[name]
        except KeyError:
            raise ValueError(f"Unknown {self.kind} '{name}'. Available: {self.available()}") from None
        return cls(**kwargs)

    def available(self) -> list[str]:
        return sorted(self._items)
