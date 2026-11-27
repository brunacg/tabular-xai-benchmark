"""Stable output names and original-variable groups without parsing dummy names."""


def build_mapping(numeric, categorical, ordinal, encoder):
    mapping = {}
    for name in numeric:
        mapping[name] = [f'f{len(mapping):05d}']
    for name, categories in zip(categorical, encoder.categories_ if encoder is not None else []):
        mapping[name] = [f'f{len(mapping):05d}__{i}' for i in range(len(categories))]
    for name in ordinal:
        mapping[name] = [f'f{len(mapping):05d}']
    return mapping
