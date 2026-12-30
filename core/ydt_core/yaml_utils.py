from typing import Any

import yaml

from ydt_core.exception import YDTException


class MultilineString(str):
    pass


def multiline_string_representer(
    dumper: yaml.SafeDumper, data: MultilineString
) -> yaml.ScalarNode:
    return dumper.represent_scalar("tag:yaml.org,2002:str", data, style="|")


yaml.SafeDumper.add_representer(MultilineString, multiline_string_representer)


class YDTDuplicateKeyError(YDTException):
    pass


class UniqueKeyLoader(yaml.SafeLoader):
    pass


def construct_mapping_no_duplicates(
    loader: yaml.SafeLoader, node: yaml.MappingNode
) -> dict[str, Any]:
    """Construct a mapping while checking for duplicate keys."""
    loader.flatten_mapping(node)
    pairs = loader.construct_pairs(node)  # type: ignore[no-untyped-call]

    keys: set[str] = set()
    for key, _ in pairs:
        if key in keys:
            raise YDTDuplicateKeyError(
                f"Duplicate key '{key}' found at line {node.start_mark.line + 1}"
            )
        keys.add(key)

    return dict(pairs)


UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, construct_mapping_no_duplicates
)


def yaml_load_strict(file_path: str) -> Any:
    """Load YAML file and raise DuplicateKeyError if duplicate keys exist."""
    with open(file_path) as f:
        return yaml.load(f, Loader=UniqueKeyLoader)
