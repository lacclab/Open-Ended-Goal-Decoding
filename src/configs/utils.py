from typing import Callable

from hydra.core.config_store import ConfigStore

from src.configs.constants import ConfigName


def register_config(group: ConfigName) -> Callable:
    """
    Decorator to register a configuration class with Hydra's ConfigStore.

    Args:
        group (ConfigName): The group name to register the configuration class under.

    Returns:
        Callable: The decorator function that registers the class.
    """

    def decorator(cls):
        cs = ConfigStore.instance()
        cs.store(
            group=group.value,
            name=cls.__name__,
            node=cls,
        )
        print(f"Registered {group.value}: {cls.__name__}")
        return cls

    return decorator
