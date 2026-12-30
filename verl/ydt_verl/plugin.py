from verl.workers.engine import EngineRegistry

from ydt_verl.engine import YDTEngine

EngineRegistry.register(model_type="language_model", backend="ydt", device="cuda")(YDTEngine)
