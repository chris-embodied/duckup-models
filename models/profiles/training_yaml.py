"""Load archived Python-tagged training settings as plain data."""
import yaml


class TrainingConfig(yaml.SafeLoader):
    """Read Python-tagged training YAML as plain data, without instantiating objects."""


def plain(loader, tag, node):
    if tag.startswith('name:'):
        return {'callable': tag[5:]}
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node, deep=True)
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node, deep=True)
    return loader.construct_scalar(node)


TrainingConfig.add_multi_constructor('tag:yaml.org,2002:python/', plain)
def read_training_config(path):
    return yaml.load(path.read_text(), Loader=TrainingConfig)
