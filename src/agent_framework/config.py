import json
class Config:
    def __init__(self, config_path: str = None):
        if config_path is None:
            config_path = "config.json"
        self.config_path = config_path

    def get_config(self):
        with open(self.config_path, 'r', encoding='utf-8') as f:
            return json.load(f)